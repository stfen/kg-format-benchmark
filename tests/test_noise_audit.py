from dataclasses import replace

import pytest

from kg_format_benchmark.analysis.noise import (
    BEGIN_MARKER,
    END_MARKER,
    FORMAT_CONDITIONS,
    NativeContext,
    chronoqg_context,
    composition_table,
    hiddenpathqa_context,
    level_table,
    markdown_table,
    profile_distractors,
    profile_tokens,
    replace_generated_block,
    size_table,
    token_table,
)
from kg_format_benchmark.models.formats.verbalization import TemplateKind
from kg_format_benchmark.models.questions import OpenQuestion
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import FILL_TO_40, Variant

EVIDENCE = (
    Triple("Spy Hard", "directed by", "Rick Friedberg"),
    Triple("Rick Friedberg", "born in", "Los Angeles"),
    Triple("Los Angeles", "located in", "California"),
)
NAMING_TOPIC = tuple(Triple("Spy Hard", f"relation {number}", f"Thing {number}") for number in range(6))
NAMING_ANSWER = Triple("California", "capital", "Sacramento")
SHARED_RELATION = Triple("Somebody", "born in", "Paris")
FAR = tuple(Triple(f"Film {number}", "has genre", "Comedy") for number in range(29))
LEVELS = ("r0", "r0.5", "r1", "r2", "r4", "r8", FILL_TO_40)
QUESTION = OpenQuestion(
    id="q1",
    text="In which state was the director of Spy Hard born?",
    q_entities=("Spy Hard",),
    evidence=EVIDENCE,
    distractor_pool=(*NAMING_TOPIC, NAMING_ANSWER, SHARED_RELATION, *FAR),
    answers=("California",),
    meta={"num_hops": 3},
)
TEMPLATES = {
    triple.relation: {TemplateKind.PLAIN: f"{{head}} {triple.relation} {{tail}}."}
    for triple in (*QUESTION.evidence, *QUESTION.distractor_pool)
}


def profile(noise=FILL_TO_40, seed=0):
    """The distractor profile of the test question at a noise level."""
    return profile_distractors("Bench", QUESTION, Variant(seed, noise, "none"))


def test_fill_to_40_takes_the_whole_pool_here():
    result = profile()
    assert (result.evidence, result.requested, result.distractors) == (3, 37, 37)
    assert (result.nearby, result.naming_topic, result.naming_answer, result.shared_relation) == (7, 6, 1, 1)
    assert result.noise_share == pytest.approx(37 / 40)
    assert (result.hops, result.benchmark, result.question_id) == (3, "Bench", "q1")


def test_low_noise_levels_take_nearby_distractors_first():
    result = profile("r1")
    assert (result.requested, result.distractors, result.nearby) == (3, 3, 3)
    assert profile("r0").noise_share == 0


def test_a_short_pool_shows_fewer_distractors_than_requested():
    result = profile("r20")
    assert (result.requested, result.distractors) == (60, 37)


def test_token_profiles_compare_with_the_evidence_alone():
    profiles = profile_tokens("Bench", QUESTION, 0, lambda prompt: len(prompt.user.split()), TEMPLATES)
    assert [result.condition for result in profiles] == list(FORMAT_CONDITIONS)
    assert all(result.distractors == 37 for result in profiles)
    assert all(0 < result.evidence_only_tokens < result.prompt_tokens for result in profiles)
    assert all(result.noise_tokens == result.prompt_tokens - result.evidence_only_tokens for result in profiles)


def test_hiddenpathqa_context_counts_the_candidate_paths():
    graph = {
        "candidate_paths": [
            "Spy Hard --> (directed by) --> Rick Friedberg --> (born in) --> Los Angeles --> (located in) --> California",
            "Spy Hard --> (genre) --> comedy film",
            "California --> (topic's main category) --> Category:California",
        ]
    }
    context = hiddenpathqa_context(QUESTION, graph)
    assert (context.triples, context.needed, context.usable, context.naming_answer) == (5, 3, 4, 1)
    assert context.noise_share == pytest.approx(2 / 5)
    assert context.usable_noise_share == pytest.approx(1 / 4)


def test_chronoqg_context_needs_the_facts_of_the_filter_steps():
    facts = [
        {"fid": 1, "subject": "Whiting Williams", "relation": "occupation", "object": "director", "start": 1918, "end": 1920},
        {"fid": 2, "subject": "Peder Holst", "relation": "occupation", "object": "director", "start": 1842, "end": 1854},
        {"fid": 3, "subject": "Ray LaHood", "relation": "occupation", "object": "director", "start": 1972, "end": 1974},
        {"fid": 4, "subject": "Whiting Williams", "relation": "occupation", "object": "author", "start": 1930, "end": 1940},
    ]
    row = {
        "subgraph": facts,
        "space_search_process": [
            {"operation": "root", "support_fids": [1, 2, 3, 4]},
            {"operation": "temporal_filter", "support_fids": [1, 2]},
        ],
    }
    question = OpenQuestion(
        id="c1",
        text="Who was a director after Peder Holst?",
        q_entities=("Peder Holst",),
        evidence=(),
        answers=("Whiting Williams",),
        meta={"num_hops": 1},
    )
    context = chronoqg_context(question, row)
    assert (context.triples, context.needed, context.usable, context.naming_answer) == (4, 2, 4, 1)
    assert context.noise_share == pytest.approx(0.5)


def test_size_table_has_a_row_per_hop_count_and_one_for_all():
    other = profile_distractors("Bench", replace(QUESTION, id="q2", meta={"num_hops": 1}), Variant(0, FILL_TO_40, "none"))
    table = size_table([profile(), other, profile("r1")])
    assert list(table["hops"]) == ["1", "3", "all"]
    assert list(table["questions"]) == [1, 1, 2]
    assert table.iloc[-1]["mean \\|D\\|/\\|S\\|"] == "92.5%"


def test_composition_table_gives_shares_of_all_distractors():
    row = composition_table([profile()]).iloc[0]
    assert (row["nearby"], row["fallback"], row["name an answer"], row["variants (answer)"]) == (
        "18.9%",
        "81.1%",
        "2.7%",
        "100.0%",
    )


def test_level_table_reports_each_level_and_short_pools():
    table = level_table([profile(level) for level in LEVELS])
    row = table.iloc[0]
    assert (row["r0"], row["r1"], row["r8"], row["short at r8"]) == ("0.0%", "50.0%", "88.9%", 0)


def test_token_table_per_format():
    table = token_table(profile_tokens("Bench", QUESTION, 0, lambda prompt: len(prompt.user), TEMPLATES))
    assert list(table["format"]) == [str(condition) for condition in FORMAT_CONDITIONS]
    without_templates = token_table(profile_tokens("Bench", QUESTION, 0, lambda prompt: len(prompt.user)))
    assert "natural_language" not in list(without_templates["format"])


def test_native_context_shares():
    context = NativeContext("Bench", "q", 2, triples=100, needed=4, usable=50, naming_answer=0)
    assert (context.noise_share, context.usable_noise_share) == (pytest.approx(0.96), pytest.approx(0.92))


def test_markdown_table():
    lines = markdown_table(level_table([profile(level) for level in LEVELS])).splitlines()
    assert lines[0].startswith("| benchmark | r0 |") and lines[1].startswith("| --- |") and len(lines) == 3


def test_replace_generated_block_keeps_the_rest():
    document = f"intro\n{BEGIN_MARKER}\nold\n{END_MARKER}\noutro\n"
    updated = replace_generated_block(document, "new")
    assert updated == f"intro\n{BEGIN_MARKER}\n\nnew\n\n{END_MARKER}\noutro\n"
    assert replace_generated_block(updated, "new") == updated


def test_replace_generated_block_needs_the_markers():
    with pytest.raises(ValueError, match="noise-audit:begin"):
        replace_generated_block("no markers", "new")
