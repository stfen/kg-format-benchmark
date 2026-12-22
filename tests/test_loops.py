import json
import random
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest
import torch
import yaml

from kg_format_benchmark.cli import build_parser
from kg_format_benchmark.cli.commands import loops_command
from kg_format_benchmark.llm.huggingface import HuggingFaceLLM
from kg_format_benchmark.llm.loops import CHECK_EVERY, Detection, Loop, LoopCriteria, LoopGuard, find_loop, first_detection
from kg_format_benchmark.pipeline import RunDirectory, summarize
from kg_format_benchmark.pipeline.config import RunConfig, dump_config, load_saved_config
from kg_format_benchmark.pipeline.loop_replay import loop_table, replay_rows
from kg_format_benchmark.prompts import Prompt

THINK_END, END_OF_TURN = 1000, 1001
SPECIAL_TEXT = {THINK_END: "</think>", END_OF_TURN: "<|im_end|>"}
SPECIAL_IDS = {text: token_id for token_id, text in SPECIAL_TEXT.items()}
TRIPLES = "".join(f"Drug{index} | target | Gene{index}\n" for index in range(40))
STOP_COLUMNS = ("thinking_closed", "thinking_budget", "thinking_loop")


def characters(text):
    """Character-level token ids, the two special tokens as one id each."""
    ids = []
    for part in re.split(r"(</think>|<\|im_end\|>)", text):
        ids += [SPECIAL_IDS[part]] if part in SPECIAL_IDS else [ord(character) for character in part]
    return ids


# --- find_loop ------------------------------------------------------------------------------------


def test_no_loop_in_text_that_does_not_repeat():
    generator = random.Random(0)
    assert find_loop([generator.randrange(50_000) for _ in range(2000)]) is None
    assert find_loop(list(range(1000))) is None


def test_no_loop_in_a_list_of_distinct_triples():
    assert find_loop(characters(TRIPLES)) is None
    assert first_detection(characters(TRIPLES), LoopGuard()) is None


def test_period_1_loop():
    assert find_loop([5, 6, 7] + [9] * 30) == Loop(start=3, period=1, repeats=30)


def test_period_31_loop_with_a_partial_last_copy():
    block = list(range(100, 131))
    assert find_loop(list(range(50)) + block * 3 + block[:10]) == Loop(start=50, period=31, repeats=3)


def test_shortest_period_wins():
    assert find_loop([1] + [2, 3] * 20) == Loop(start=1, period=2, repeats=20)


@pytest.mark.parametrize(("period", "repeats", "found"), [(5, 4, False), (5, 5, True), (8, 3, True), (7, 3, False)])
def test_min_span_is_respected(period, repeats, found):
    block = list(range(100, 100 + period))
    assert (find_loop([1, 2] + block * repeats) is not None) is found


def test_min_repeats_and_max_period_are_respected():
    block = list(range(100, 140))
    assert find_loop(block * 2) is None
    assert find_loop(block * 3) == Loop(start=0, period=40, repeats=3)
    assert find_loop(block * 3, max_period=32) is None
    assert find_loop(block * 2, min_repeats=2) == Loop(start=0, period=40, repeats=2)


# --- the guard during generation ------------------------------------------------------------------


def test_criteria_checks_each_row_of_a_batch_every_8_tokens():
    guard = LoopGuard(min_repeats=3, max_period=4, min_span=6)
    prompt = [[7, 7, 7, 7], [8, 8, 8, 8]]
    looping, plain = [1, 2] * 4, list(range(20, 28))
    criteria = LoopCriteria(guard, prompt_length=4)
    seven = torch.tensor([prompt[0] + looping[:7], prompt[1] + plain[:7]])
    assert criteria(cast(torch.LongTensor, seven), None).tolist() == [False, False]  # a loop already, but not a check step
    eight = torch.tensor([prompt[0] + looping, prompt[1] + plain])
    assert criteria(cast(torch.LongTensor, eight), None).tolist() == [True, False]
    assert criteria.looping == {0}


def test_first_detection_replays_the_check_steps():
    ids = list(range(30)) + [1, 2, 3, 4, 5] * 10
    assert CHECK_EVERY == 8
    # 5 copies (25 >= min_span tokens) are complete after 55 tokens; the next check is at 56
    assert first_detection(ids, LoopGuard()) == Detection(Loop(start=30, period=5, repeats=5), 56)


def test_the_window_fits_min_span_when_it_needs_more_than_min_repeats_copies():
    guard = LoopGuard(min_repeats=3, max_period=8, min_span=32)
    assert guard.window >= 32 + 7
    detection = first_detection(list(range(10)) + [1, 2, 3, 4, 5, 6, 7, 8] * 20, guard)
    assert detection is not None and detection.loop.period == 8


class CharacterTokenizer:
    """A character-level stand-in for a Qwen tokenizer: `</think>` and `<|im_end|>` are single tokens."""

    eos_token_id = END_OF_TURN
    pad_token_id = END_OF_TURN
    all_special_tokens = tuple(SPECIAL_TEXT.values())

    def encode(self, text, add_special_tokens=False):
        """Character ids."""
        return characters(text)

    def decode(self, token_ids, skip_special_tokens=False):
        """Text of character ids."""
        return "".join(SPECIAL_TEXT.get(token_id, chr(token_id)) for token_id in token_ids)

    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
        """Ids [1, n] of a text."""
        return {"input_ids": torch.tensor([characters(text)])}

    def apply_chat_template(self, messages, **options):
        """A Qwen-like prompt with the thinking block opened."""
        return f"{messages[-1]['content']}\n<think>\n"


class ScriptedModel:
    """Generates a fixed thinking script (when asked to stop at the thinking end), else a fixed answer."""

    generation_config = SimpleNamespace(eos_token_id=END_OF_TURN)

    def __init__(self, thinking, answer="Esocidae"):
        self.thinking = characters(thinking)
        self.answer = [*characters(answer), END_OF_TURN]
        self.calls = []

    def generate(self, input_ids, max_new_tokens, eos_token_id, stopping_criteria=None, **settings):
        """Append script tokens one by one until an end token, the budget or a stopping criterion."""
        script = self.thinking if THINK_END in eos_token_id else self.answer
        self.calls.append((input_ids.shape[1], max_new_tokens, stopping_criteria is not None))
        output = input_ids
        for token in script[:max_new_tokens]:
            output = torch.cat([output, torch.tensor([[token]])], dim=1)
            if token in eos_token_id or (stopping_criteria is not None and stopping_criteria(output, None).all()):
                break
        return output


def scripted_llm(model, loop_guard, thinking_budget=4096):
    """A thinking `HuggingFaceLLM` around a scripted model, without loading anything."""
    llm = object.__new__(HuggingFaceLLM)
    llm._tokenizer, llm._model = CharacterTokenizer(), model
    llm.device, llm.thinking, llm.max_new_tokens = "cpu", True, 48
    llm.thinking_budget, llm.loop_guard = thinking_budget, loop_guard
    return llm


def without_time(generation):
    """The generation with its wall-clock time zeroed, for exact comparison."""
    return replace(generation, seconds=0.0)


PROMPT = Prompt(system="Answer.", user="Which family is Esox in?")


@pytest.mark.parametrize("ending", ["</think>", "the end without closing"])
def test_a_trace_that_does_not_loop_is_identical_with_the_guard_on_or_off(ending):
    thinking = "Facts:\n" + TRIPLES + ending
    guarded = scripted_llm(ScriptedModel(thinking), LoopGuard(), thinking_budget=2000).generate(PROMPT)
    unguarded = scripted_llm(ScriptedModel(thinking), None, thinking_budget=2000).generate(PROMPT)
    assert without_time(guarded) == without_time(unguarded)
    assert guarded.thinking_stop == ("closed" if ending == "</think>" else "budget")
    assert guarded.loop_period is None and guarded.text == "Esocidae"


def test_a_looping_trace_is_cut_after_its_first_copy_and_answered():
    model = ScriptedModel("Let me list: " + "A | r | B\n" * 100)
    generation = scripted_llm(model, LoopGuard()).generate(PROMPT)
    assert (generation.thinking_stop, generation.loop_period, generation.loop_start_token) == ("loop", 10, 13)
    assert (generation.reasoning, generation.reasoning_tokens, generation.reasoning_tokens_generated) == (
        "Let me list: A | r | B",
        23,
        48,
    )
    assert generation.thinking_forced and generation.text == "Esocidae"
    assert model.calls[0][2] and not model.calls[1][2]  # the answer phase runs without the guard


def test_without_the_guard_a_looping_trace_runs_to_the_budget():
    generation = scripted_llm(ScriptedModel("A | r | B\n" * 100), None, thinking_budget=200).generate(PROMPT)
    assert (generation.thinking_stop, generation.reasoning_tokens, generation.loop_period) == ("budget", 200, None)


# --- records, summary and replay ------------------------------------------------------------------


def record(condition, question_id, **fields):
    """A finished prediction row of a thinking model."""
    return {
        "benchmark": "HiddenPathQA",
        "question_id": question_id,
        "model": "Qwen/Qwen3.5-0.8B+thinking",
        "model_name": "Qwen/Qwen3.5-0.8B",
        "condition": condition,
        "parsed": ["x"],
        "hits_at_1": 1.0,
        "f1": 1.0,
        "error": None,
        "reasoning": "fine",
        "reasoning_tokens": 4,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "seconds": 0.1,
        "hit_max_new_tokens": False,
        **fields,
    }


@pytest.fixture
def run_dir(tmp_path):
    """An empty run folder with a one-model thinking config."""
    config = RunConfig.model_validate(
        {"name": "t", "benchmarks": {"HiddenPathQA": None}, "models": [{"name": "Qwen/Qwen3.5-0.8B", "thinking": True}]}
    )
    folder = RunDirectory.create(tmp_path, "run")
    folder.write_config(config)
    return folder


def test_summary_has_loop_rate_and_thinking_stops_also_for_old_rows(run_dir):
    rows = [
        record("json", "q1", thinking_stop="loop", thinking_forced=True, loop_period=10, loop_start_token=5),
        record("json", "q2", thinking_stop="closed", thinking_forced=False),
        record("turtle", "q1", thinking_forced=True),  # from before the loop guard: no thinking_stop
        record("turtle", "q2", thinking_forced=False),
    ]
    run_dir.file(RunDirectory.PREDICTIONS).write_text("".join(json.dumps(row) + "\n" for row in rows))
    table = summarize(run_dir).set_index("condition")
    assert table.loc["json", "loop_rate"] == 0.5 and table.loc["turtle", "loop_rate"] == 0.0
    assert [table.loc["json", column] for column in STOP_COLUMNS] == [1, 0, 1]
    assert [table.loc["turtle", column] for column in STOP_COLUMNS] == [1, 1, 0]


def test_saved_config_from_before_the_guard_runs_without_it(run_dir):
    saved = yaml.safe_load(run_dir.file(RunDirectory.CONFIG).read_text())
    del saved["generation"]["loop_guard"]
    run_dir.file(RunDirectory.CONFIG).write_text(yaml.safe_dump(saved))
    config = load_saved_config(run_dir.file(RunDirectory.CONFIG))
    assert config.generation.loop_guard.enabled is False
    assert config.loop_guard_for(config.models[0]) is None
    assert "loop_guard:\n    enabled: true" in dump_config(RunConfig.model_validate({**saved, "generation": {}}))


def test_replay_counts_loops_and_tokens_saved_per_condition():
    rows = [
        record("json", "q1", reasoning="x" * 512, reasoning_tokens=512),
        record("json", "q2", reasoning=TRIPLES, reasoning_tokens=len(TRIPLES)),
        record("no_kg", "q1", reasoning=None),
    ]
    table = loop_table(replay_rows(rows, lambda model, text: characters(text), LoopGuard())).set_index("condition")
    assert [table.loc["json", column] for column in ("traces", "loops", "loop_rate")] == [2, 1, 0.5]
    assert table.loc["json", "saved_in_run"] == 512 - 24 and table.loc["json", "saved_at_4096"] == 4096 - 24
    assert table.loc["all", "traces"] == 2


def test_replay_keeps_each_variant_and_never_saves_negative_tokens():
    late = "abcdefgh" * 600  # a loop found long after token 4096 is not caught earlier
    rows = [
        record("json", "q1", variant="s0", reasoning="x" * 512, reasoning_tokens=512),
        record("json", "q1", variant="s1", reasoning="y" * 512, reasoning_tokens=512),
        record("json", "q2", variant="s0", reasoning=TRIPLES * 6 + late, reasoning_tokens=8000),
    ]
    replay = replay_rows(rows, lambda model, text: characters(text), LoopGuard())
    assert len(replay) == 3
    assert (replay["saved_at_4096"] >= 0).all()


def test_loops_command_parses_guard_settings():
    args = build_parser().parse_args(["loops", "runs/x", "--min-repeats", "4"])
    assert args.handler is loops_command
    assert (args.min_repeats, args.max_period, args.min_span) == (4, 256, 24)
