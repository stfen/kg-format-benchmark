"""TransE knowledge graph embeddings (Bordes et al., 2013): head + relation ≈ tail.

Trained once over every triple of the benchmarks' slices, so every entity and relation an
experiment shows the model has a vector. Times of temporal facts are not part of TransE; the
soft-prompt encoder adds them separately.
"""

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from kg_format_benchmark.models.types import Triple

UNKNOWN = "<unknown>"  # index 0 of both vocabularies, for names never seen in training


@dataclass(frozen=True)
class TransESettings:
    """Hyperparameters of TransE training."""

    dimension: int = 64
    epochs: int = 100
    batch_size: int = 1024
    learning_rate: float = 0.01
    margin: float = 1.0
    norm: int = 1  # L1 (1) or L2 (2) distance
    seed: int = 0


class Vocabulary:
    """Names -> indices; index 0 is reserved for unknown names."""

    def __init__(self, names: Iterable[str]):
        """Index the names in sorted order, after `UNKNOWN`."""
        self.names = [UNKNOWN, *sorted(set(names) - {UNKNOWN})]
        self.index = {name: position for position, name in enumerate(self.names)}

    def __len__(self) -> int:
        """Number of names, `UNKNOWN` included."""
        return len(self.names)

    def __getitem__(self, name: str) -> int:
        """Index of a name, 0 if unknown."""
        return self.index.get(name, 0)


class TransE(nn.Module):
    """Entity and relation embeddings scored by the distance ||head + relation - tail||."""

    def __init__(self, entity_count: int, relation_count: int, dimension: int, norm: int = 1):
        """Random uniform initialisation as in the TransE paper."""
        super().__init__()
        self.norm = norm
        bound = 6 / dimension**0.5
        self.entities = nn.Embedding(entity_count, dimension)
        self.relations = nn.Embedding(relation_count, dimension)
        nn.init.uniform_(self.entities.weight, -bound, bound)
        nn.init.uniform_(self.relations.weight, -bound, bound)
        with torch.no_grad():
            self.relations.weight.copy_(functional.normalize(self.relations.weight, dim=1))

    def distance(self, heads: torch.Tensor, relations: torch.Tensor, tails: torch.Tensor) -> torch.Tensor:
        """Distance per triple; lower means more plausible."""
        difference = self.entities(heads) + self.relations(relations) - self.entities(tails)
        return torch.linalg.vector_norm(difference, ord=self.norm, dim=1)


@dataclass
class TrainedTransE:
    """A trained TransE model with the vocabularies that index it and its loss per epoch."""

    model: TransE
    entities: Vocabulary
    relations: Vocabulary
    settings: TransESettings
    losses: list[float]


def train_transe(triples: Sequence[Triple], settings: TransESettings = TransESettings()) -> TrainedTransE:
    """Train TransE with a margin ranking loss; each positive gets one negative with its head or tail replaced.

    Entity vectors are renormalised to unit length before every batch, as in the paper.
    """
    random_generator = random.Random(settings.seed)
    torch.manual_seed(settings.seed)
    facts = sorted({(triple.head, triple.relation, triple.tail) for triple in triples})
    entities = Vocabulary(entity for head, _, tail in facts for entity in (head, tail))
    relations = Vocabulary(relation for _, relation, _ in facts)
    indexed = torch.tensor([[entities[head], relations[relation], entities[tail]] for head, relation, tail in facts])
    model = TransE(len(entities), len(relations), settings.dimension, settings.norm)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    losses: list[float] = []
    for _ in range(settings.epochs):
        order = list(range(len(indexed)))
        random_generator.shuffle(order)
        epoch_loss = 0.0
        for start in range(0, len(order), settings.batch_size):
            batch = indexed[order[start : start + settings.batch_size]]
            with torch.no_grad():
                model.entities.weight.copy_(functional.normalize(model.entities.weight, dim=1))
            negatives = _corrupt(batch, len(entities))
            positive_distance = model.distance(batch[:, 0], batch[:, 1], batch[:, 2])
            negative_distance = model.distance(negatives[:, 0], negatives[:, 1], negatives[:, 2])
            loss = functional.relu(settings.margin + positive_distance - negative_distance).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss) * len(batch)
        losses.append(epoch_loss / max(1, len(indexed)))
    return TrainedTransE(model.eval(), entities, relations, settings, losses)


def _corrupt(batch: torch.Tensor, entity_count: int) -> torch.Tensor:
    """Copies of the triples with either the head or the tail replaced by a random known entity (never UNKNOWN)."""
    negatives = batch.clone()
    replace_head = torch.rand(len(batch)) < 0.5
    random_entities = torch.randint(1, entity_count, (len(batch),))
    negatives[replace_head, 0] = random_entities[replace_head]
    negatives[~replace_head, 2] = random_entities[~replace_head]
    return negatives
