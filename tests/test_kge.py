import pytest
import torch

from kg_format_benchmark.kge import (
    SoftPromptEncoder,
    TransESettings,
    encoder_path,
    load_encoder,
    load_transe,
    save_encoder,
    save_transe,
    soft_token_count,
    train_transe,
)
from kg_format_benchmark.kge.encoder import TIME_FEATURES, time_features
from kg_format_benchmark.kge.transe import UNKNOWN, Vocabulary
from kg_format_benchmark.models.types import Triple

TRIPLES = [
    Triple("Spy Hard", "genre", "Comedy"),
    Triple("Spy Hard", "written by", "Jason Friedberg"),
    Triple("Epic Movie", "written by", "Jason Friedberg"),
    Triple("Epic Movie", "genre", "Comedy"),
    Triple("Thomas Reed", "position held", "Speaker", "1889", "1891"),
]
SETTINGS = TransESettings(dimension=8, epochs=200, batch_size=4, seed=0)


@pytest.fixture(scope="module")
def transe():
    return train_transe(TRIPLES, SETTINGS)


def test_vocabulary_reserves_index_zero_for_unknown_names():
    vocabulary = Vocabulary(["b", "a", "a"])
    assert vocabulary.names == [UNKNOWN, "a", "b"]
    assert (vocabulary["a"], vocabulary["never seen"], len(vocabulary)) == (1, 0, 3)


def test_transe_learns_to_rank_true_triples_first(transe):
    assert transe.losses[-1] < transe.losses[0]
    model, entities, relations = transe.model, transe.entities, transe.relations
    with torch.no_grad():
        true = model.distance(*(torch.tensor([index]) for index in (
            entities["Spy Hard"], relations["genre"], entities["Comedy"])))
        false = model.distance(*(torch.tensor([index]) for index in (
            entities["Spy Hard"], relations["genre"], entities["Thomas Reed"])))
    assert float(true) < float(false)


def test_transe_is_seeded():
    first, second = train_transe(TRIPLES, SETTINGS), train_transe(TRIPLES, SETTINGS)
    assert torch.equal(first.model.entities.weight, second.model.entities.weight)


def test_encoder_gives_three_vectors_per_fact_and_four_with_time(transe):
    encoder = SoftPromptEncoder(transe, hidden_size=16, target_norm=2.5, projection_size=12)
    vectors = encoder(TRIPLES)
    assert vectors.shape == (soft_token_count(TRIPLES), 16) == (3 * 4 + 4, 16)
    assert torch.allclose(torch.linalg.vector_norm(vectors, dim=-1), torch.full((16,), 2.5), atol=1e-5)
    assert encoder([]).shape == (0, 16)


def test_only_the_projections_are_trainable(transe):
    encoder = SoftPromptEncoder(transe, hidden_size=16, target_norm=1.0, projection_size=12)
    assert not encoder.entity_table.weight.requires_grad and not encoder.relation_table.weight.requires_grad
    encoder(TRIPLES).sum().backward()
    assert encoder.entity_projection[0].weight.grad is not None


def test_time_features_mark_missing_years():
    features = time_features(Triple("a", "r", "b", "1889", None))
    assert features.shape == (2 * TIME_FEATURES + 2,)
    assert features[TIME_FEATURES] == 1.0 and features[-1] == 0.0


def test_artifacts_round_trip(tmp_path, transe):
    save_transe(tmp_path / "transe.pt", transe)
    loaded = load_transe(tmp_path / "transe.pt")
    assert loaded.entities.names == transe.entities.names
    assert torch.equal(loaded.model.entities.weight, transe.model.entities.weight)

    encoder = SoftPromptEncoder(transe, hidden_size=16, target_norm=1.5, projection_size=12)
    path = encoder_path(tmp_path, "Qwen/Qwen3.5-0.8B")
    assert path.name == "Qwen--Qwen3.5-0.8B.pt"
    save_encoder(path, encoder, {"model": "Qwen/Qwen3.5-0.8B", "epoch_losses": [1.0]})
    restored, metadata = load_encoder(path)
    assert metadata["model"] == "Qwen/Qwen3.5-0.8B"
    with torch.no_grad():
        assert torch.allclose(restored(TRIPLES), encoder.eval()(TRIPLES))
