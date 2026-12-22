import hashlib
import json
from pathlib import Path

import pytest

from kg_format_benchmark.benchmarks.jsonl import read_slice, write_slice
from kg_format_benchmark.models.questions import (
    MultipleChoiceQuestion,
    OpenQuestion,
    question_from_dict,
    question_to_dict,
)
from kg_format_benchmark.models.types import Triple

SLICES_DIR = Path(__file__).parent.parent / "data" / "slices"
PHASE_2_IDS_SHA256 = {  # sha256 of the newline-joined question ids of the slices before schema 2, in file order
    "BioStrat-QA": "1fb784621b78f5a70f4be362a4e55906ec26b8014d8296cd00fddb7b6e3dceed",
    "HiddenPathQA": "a0b22ff1a74b4a31f09672d1124fec6c75a8183da05bb1178af17c74d3fda51f",
    "ChronoQG": "34f2109df65f89fc776e2d7c59296944200c3693b6ff51b3488012c47175c167",
    "LatamQA-Cine": "43db4f966356b5dbcf0c26e510c29bc0c09088fd95f6d88e6390e7ae99e31d8b",
}

EVIDENCE = (Triple("Spy Hard", "directed by", "Rick Friedberg"), Triple("Fausto Miño", "nació en", "Ecuador"))
POOL = (Triple("Spy Hard", "release year", "1996"),)
OPEN = OpenQuestion(
    id="q1",
    text="who directed Spy Hard",
    q_entities=("Spy Hard",),
    evidence=EVIDENCE,
    distractor_pool=POOL,
    answers=("Rick Friedberg",),
    meta={"num_hops": 1},
)
MULTIPLE_CHOICE = MultipleChoiceQuestion(
    id="q2", text="¿Quién?", q_entities=(), evidence=EVIDENCE, options={"A": "x", "B": "y"}, answer="B"
)


def test_dict_roundtrip_keeps_class_and_values():
    for question in (OPEN, MULTIPLE_CHOICE):
        assert question_from_dict(question_to_dict(question)) == question
        assert type(question_from_dict(question_to_dict(question))) is type(question)


def test_dict_is_tagged_with_schema_and_kind():
    assert question_to_dict(OPEN)["kind"] == "open"
    assert question_to_dict(MULTIPLE_CHOICE)["kind"] == "multiple_choice"
    assert question_to_dict(OPEN)["schema"] == 2


def test_schema_1_slices_are_rejected_with_a_hint():
    old = {"kind": "open", "id": "q1", "text": "?", "q_entities": [], "subgraph": [], "answers": ["x"]}
    with pytest.raises(ValueError, match="kgfb slices"):
        question_from_dict(old)


def test_reading_a_schema_1_slice_file_names_the_file(tmp_path):
    path = tmp_path / "Old.jsonl"
    path.write_text(json.dumps({"kind": "open", "id": "q1", "subgraph": []}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"Old\.jsonl: slice schema 1, expected 2"):
        read_slice(path)


@pytest.mark.parametrize("name", PHASE_2_IDS_SHA256)
def test_committed_slices_keep_the_phase_2_question_ids(name):
    ids = [question.id for question in read_slice(SLICES_DIR / f"{name}.jsonl")]
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == PHASE_2_IDS_SHA256[name]


def test_timeless_triples_stay_three_element_lists_and_times_roundtrip():
    temporal = Triple("Thomas Reed", "position held", "Speaker", "1889", "1891")
    question = OpenQuestion(id="q3", text="who", q_entities=(), evidence=(EVIDENCE[0], temporal), answers=("x",))
    data = question_to_dict(question)
    assert data["evidence"] == [list(EVIDENCE[0][:3]), ["Thomas Reed", "position held", "Speaker", "1889", "1891"]]
    assert question_from_dict(data) == question


def test_answer_names():
    assert OPEN.answer_names == ("Rick Friedberg",)
    assert MULTIPLE_CHOICE.answer_names == ("y",)


def test_file_roundtrip(tmp_path):
    path = tmp_path / "slices" / "test.jsonl"
    write_slice(path, [OPEN, MULTIPLE_CHOICE])
    assert read_slice(path) == [OPEN, MULTIPLE_CHOICE]
    assert "Miño" in path.read_text(encoding="utf-8")
