"""KG embeddings as a way of giving the KG to an LLM: TransE vectors projected into the LLM's input space.

Pipeline: `train_transe` over all slice triples -> `train_encoder` per LLM on training questions
(LLM frozen) -> the `kg_embedding` condition feeds each subgraph as soft-prompt vectors.
"""

from kg_format_benchmark.kge.artifacts import (
    encoder_path,
    load_encoder,
    load_transe,
    save_encoder,
    save_transe,
    transe_path,
)
from kg_format_benchmark.kge.encoder import SoftPromptEncoder, soft_token_count
from kg_format_benchmark.kge.transe import TrainedTransE, TransESettings, train_transe

__all__ = [
    "SoftPromptEncoder",
    "TrainedTransE",
    "TransESettings",
    "encoder_path",
    "load_encoder",
    "load_transe",
    "save_encoder",
    "save_transe",
    "soft_token_count",
    "train_transe",
    "transe_path",
]
