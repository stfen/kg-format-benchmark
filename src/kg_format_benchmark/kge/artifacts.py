"""Save and load the trained KG embedding artifacts: the TransE model and one soft-prompt encoder per LLM.

Layout under the KGE directory (default `data/kge/`, git-ignored):

    transe.pt                  TransE tables, vocabularies, settings, losses
    encoders/<model-slug>.pt   the soft-prompt encoder trained for one LLM (self-contained)
"""

import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from kg_format_benchmark.kge.encoder import SoftPromptEncoder
from kg_format_benchmark.kge.transe import (
    TrainedTransE,
    TransE,
    TransESettings,
    Vocabulary,
)

TRANSE_FILE = "transe.pt"
ENCODERS_DIR = "encoders"


def transe_path(kge_dir: Path) -> Path:
    """Where the TransE model is saved."""
    return kge_dir / TRANSE_FILE


def encoder_path(kge_dir: Path, model_name: str) -> Path:
    """Where the soft-prompt encoder of one LLM is saved: 'Qwen/Qwen3.5-2B' -> encoders/Qwen--Qwen3.5-2B.pt."""
    return kge_dir / ENCODERS_DIR / f"{re.sub(r'[^\w.-]+', '--', model_name)}.pt"


def save_transe(path: Path, transe: TrainedTransE) -> None:
    """Save a trained TransE model with its vocabularies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": transe.entities.names,
            "relations": transe.relations.names,
            "state": transe.model.state_dict(),
            "settings": asdict(transe.settings),
            "losses": transe.losses,
        },
        path,
    )


def load_transe(path: Path) -> TrainedTransE:
    """Load a TransE model saved by `save_transe`."""
    data = torch.load(path, weights_only=True)
    settings = TransESettings(**data["settings"])
    entities, relations = Vocabulary(data["entities"]), Vocabulary(data["relations"])
    model = TransE(len(entities), len(relations), settings.dimension, settings.norm)
    model.load_state_dict(data["state"])
    return TrainedTransE(model.eval(), entities, relations, settings, list(data["losses"]))


def save_encoder(path: Path, encoder: SoftPromptEncoder, metadata: dict[str, Any]) -> None:
    """Save an encoder with everything needed to rebuild it, plus training `metadata` (model, steps, losses...)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "entities": encoder.entity_names.names,
            "relations": encoder.relation_names.names,
            "hidden_size": encoder.roles.embedding_dim,
            "projection_size": encoder.entity_projection[0].out_features,
            "state": encoder.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_encoder(path: Path) -> tuple[SoftPromptEncoder, dict[str, Any]]:
    """Load an encoder saved by `save_encoder`, with its training metadata."""
    data = torch.load(path, weights_only=True)
    state = data["state"]
    entity_table, relation_table = state["entity_table.weight"], state["relation_table.weight"]
    placeholder = TrainedTransE(
        model=_tables_as_transe(entity_table, relation_table),
        entities=Vocabulary(data["entities"]),
        relations=Vocabulary(data["relations"]),
        settings=TransESettings(dimension=entity_table.shape[1]),
        losses=[],
    )
    encoder = SoftPromptEncoder(placeholder, data["hidden_size"], float(state["target_norm"]), data["projection_size"])
    encoder.load_state_dict(state)
    return encoder.eval(), data["metadata"]


def _tables_as_transe(entity_table: torch.Tensor, relation_table: torch.Tensor) -> TransE:
    """A TransE module holding the given tables (used to rebuild an encoder from its own saved copy)."""
    model = TransE(entity_table.shape[0], relation_table.shape[0], entity_table.shape[1])
    with torch.no_grad():
        model.entities.weight.copy_(entity_table)
        model.relations.weight.copy_(relation_table)
    return model
