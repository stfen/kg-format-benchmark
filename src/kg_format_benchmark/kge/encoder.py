"""Turn a subgraph into soft-prompt vectors in an LLM's input embedding space.

Every triple becomes three vectors (subject, relation, object), plus a fourth for its time if it has
one. The vectors come from frozen TransE embeddings through small trainable projections, so the
encoder knows *which* entities and relations a triple has only through the KG embedding, never
through their names. The LLM itself stays frozen; only the projections are trained (`kge.training`).
"""

import math
import re
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional

from kg_format_benchmark.kge.transe import TrainedTransE, Vocabulary
from kg_format_benchmark.models.types import Triple

TIME_FEATURES = 16  # sinusoidal features per time point (start, end)
TIME_SCALE = 10_000.0
YEAR = re.compile(r"-?\d{1,4}")
ROLES = ("head", "relation", "tail", "time")


class SoftPromptEncoder(nn.Module):
    """Frozen KG embeddings + trainable projections into the LLM's embedding space.

    Output vectors are rescaled to `target_norm`, the average norm of the LLM's own token embeddings,
    so soft tokens are on the same scale as text tokens.
    """

    def __init__(self, transe: TrainedTransE, hidden_size: int, target_norm: float, projection_size: int = 512):
        """Copy the TransE tables (frozen) and create the projections for an LLM with `hidden_size`."""
        super().__init__()
        self.entity_names: Vocabulary = transe.entities
        self.relation_names: Vocabulary = transe.relations
        self.entity_table = nn.Embedding.from_pretrained(transe.model.entities.weight.detach().clone(), freeze=True)
        self.relation_table = nn.Embedding.from_pretrained(transe.model.relations.weight.detach().clone(), freeze=True)
        dimension = self.entity_table.embedding_dim
        self.entity_projection = _projection(dimension, projection_size, hidden_size)
        self.relation_projection = _projection(dimension, projection_size, hidden_size)
        self.time_projection = _projection(2 * TIME_FEATURES + 2, projection_size, hidden_size)
        self.roles = nn.Embedding(len(ROLES), hidden_size)
        self.register_buffer("target_norm", torch.tensor(float(target_norm)))

    def forward(self, triples: Sequence[Triple]) -> torch.Tensor:
        """Soft vectors [n, hidden] for the triples, in order: head, relation, tail (, time) per triple."""
        vectors: list[torch.Tensor] = []
        for triple in triples:
            vectors += [
                self._entity(triple.head) + self.roles.weight[0],
                self._relation(triple.relation) + self.roles.weight[1],
                self._entity(triple.tail) + self.roles.weight[2],
            ]
            if triple.is_temporal:
                features = time_features(triple).to(self.roles.weight)  # built on the CPU; match device and dtype
                vectors.append(self.time_projection(features) + self.roles.weight[3])
        if not vectors:
            return self.roles.weight[:0]
        return functional.normalize(torch.stack(vectors), dim=-1) * self.target_norm

    def _entity(self, name: str) -> torch.Tensor:
        """Projected KG embedding of an entity (the unknown vector for unseen names)."""
        return self.entity_projection(self.entity_table.weight[self.entity_names[name]])

    def _relation(self, name: str) -> torch.Tensor:
        """Projected KG embedding of a relation."""
        return self.relation_projection(self.relation_table.weight[self.relation_names[name]])


def soft_token_count(triples: Sequence[Triple]) -> int:
    """How many soft vectors the encoder produces for these triples."""
    return sum(4 if triple.is_temporal else 3 for triple in triples)


def time_features(triple: Triple) -> torch.Tensor:
    """Sinusoidal features of the start and end year, each with a flag saying whether it is known."""
    return torch.cat([_year_features(triple.start), _year_features(triple.end)])


def _year_features(value: str | None) -> torch.Tensor:
    """`TIME_FEATURES` sinusoidal features of a year plus a presence flag; zeros if missing or unparseable."""
    match = YEAR.match(value) if value else None
    if match is None:
        return torch.zeros(TIME_FEATURES + 1)
    year = float(match.group())
    frequencies = [TIME_SCALE ** (-2 * index / TIME_FEATURES) for index in range(TIME_FEATURES // 2)]
    features = [function(year * frequency) for frequency in frequencies for function in (math.sin, math.cos)]
    return torch.tensor([*features, 1.0])


def _projection(input_size: int, projection_size: int, output_size: int) -> nn.Sequential:
    """A two-layer MLP."""
    return nn.Sequential(nn.Linear(input_size, projection_size), nn.GELU(), nn.Linear(projection_size, output_size))
