from kg_format_benchmark.benchmarks.jsonl import read_slice, write_slice
from kg_format_benchmark.models.questions import (
    MultipleChoiceQuestion,
    OpenQuestion,
    question_from_dict,
    question_to_dict,
)
from kg_format_benchmark.models.types import Triple

SUBGRAPH = (Triple("Spy Hard", "directed by", "Rick Friedberg"), Triple("Fausto Miño", "nació en", "Ecuador"))
OPEN = OpenQuestion(
    id="q1",
    text="who directed Spy Hard",
    q_entities=("Spy Hard",),
    subgraph=SUBGRAPH,
    answers=("Rick Friedberg",),
    meta={"num_hops": 1},
)
MULTIPLE_CHOICE = MultipleChoiceQuestion(
    id="q2", text="¿Quién?", q_entities=(), subgraph=SUBGRAPH, options={"A": "x", "B": "y"}, answer="B"
)


def test_dict_roundtrip_keeps_class_and_values():
    for question in (OPEN, MULTIPLE_CHOICE):
        assert question_from_dict(question_to_dict(question)) == question
        assert type(question_from_dict(question_to_dict(question))) is type(question)


def test_dict_is_tagged_with_kind():
    assert question_to_dict(OPEN)["kind"] == "open"
    assert question_to_dict(MULTIPLE_CHOICE)["kind"] == "multiple_choice"


def test_timeless_triples_stay_three_element_lists_and_times_roundtrip():
    temporal = Triple("Thomas Reed", "position held", "Speaker", "1889", "1891")
    question = OpenQuestion(id="q3", text="who", q_entities=(), subgraph=(SUBGRAPH[0], temporal), answers=("x",))
    data = question_to_dict(question)
    assert data["subgraph"] == [list(SUBGRAPH[0][:3]), ["Thomas Reed", "position held", "Speaker", "1889", "1891"]]
    assert question_from_dict(data) == question


def test_file_roundtrip(tmp_path):
    path = tmp_path / "slices" / "test.jsonl"
    write_slice(path, [OPEN, MULTIPLE_CHOICE])
    assert read_slice(path) == [OPEN, MULTIPLE_CHOICE]
    assert "Miño" in path.read_text(encoding="utf-8")
