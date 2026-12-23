from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from kg_format_benchmark.llm import LLM, Generation, vllm_backend
from kg_format_benchmark.llm.backends import BACKENDS
from kg_format_benchmark.llm.batched import BatchedHuggingFaceLLM, left_pad, length_groups, row_ids
from kg_format_benchmark.llm.budget_forcing import Completion, StopReason, think_then_answer_batch
from kg_format_benchmark.llm.huggingface import HuggingFaceLLM
from kg_format_benchmark.llm.loops import LoopCriteria, LoopGuard, first_detection
from kg_format_benchmark.llm.vllm_backend import VllmLLM, answer_room, guarded_decode, output_ids
from kg_format_benchmark.pipeline.config import RunConfig
from kg_format_benchmark.pipeline.manifest import generation_settings
from kg_format_benchmark.prompts import Prompt

THINK_END, END_OF_TURN, PAD = 1000, 1001, 1002
SPECIAL_TEXT = {THINK_END: "</think>", END_OF_TURN: "<|im_end|>", PAD: "<pad>"}
SPECIAL_IDS = {text: token_id for token_id, text in SPECIAL_TEXT.items()}
TRIPLES = "".join(f"Drug{index} | target | Gene{index}\n" for index in range(40))
OPENING = "\n<think>\n"


def characters(text):
    """Character-level token ids, the special tokens as one id each."""
    ids, position = [], 0
    while position < len(text):
        special = next((token for token in SPECIAL_IDS if text.startswith(token, position)), None)
        ids.append(SPECIAL_IDS[special] if special else ord(text[position]))
        position += len(special) if special else 1
    return ids


class CharacterTokenizer:
    """A character-level stand-in for a Qwen tokenizer whose chat template opens the thinking block when asked."""

    eos_token_id = END_OF_TURN
    pad_token_id = PAD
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

    def apply_chat_template(self, messages, enable_thinking=False, **options):
        """The user text, then the thinking block opened (thinking on) or nothing."""
        return messages[-1]["content"] + (OPENING if enable_thinking else "\n")


class ScriptedBatchModel:
    """Greedy `generate` as `transformers` runs it on a left-padded batch, replaying a fixed script per question.

    Each row's script is chosen by the question in its unpadded prompt: the thinking script in the thinking phase
    (when the thinking end is a stop id), else the answer. Finished rows get padding; stopping criteria stop rows.
    """

    generation_config = SimpleNamespace(eos_token_id=END_OF_TURN)

    def __init__(self, scripts):
        """`scripts`: question -> (thinking text, answer text)."""
        self.scripts = {
            question: (characters(thinking), [*characters(answer), END_OF_TURN])
            for question, (thinking, answer) in scripts.items()
        }
        self.batches = []

    def generate(self, input_ids, attention_mask, max_new_tokens, eos_token_id, pad_token_id, stopping_criteria=None, **settings):
        """Append one script token per row and step until every row has ended, stopped or used the budget."""
        prompts = [
            [token for token, kept in zip(row, mask, strict=True) if kept]
            for row, mask in zip(input_ids.tolist(), attention_mask.tolist(), strict=True)
        ]
        scripts = [self._script(prompt, THINK_END in eos_token_id) for prompt in prompts]
        self.batches.append((len(prompts), max_new_tokens, stopping_criteria is not None))
        unfinished = [True] * len(prompts)
        output = input_ids
        for step in range(max_new_tokens):
            tokens = [
                script[step] if running and step < len(script) else pad_token_id
                for script, running in zip(scripts, unfinished, strict=True)
            ]
            output = torch.cat([output, torch.tensor(tokens).unsqueeze(1)], dim=1)
            unfinished = [
                running and step < len(script) and token not in eos_token_id
                for running, script, token in zip(unfinished, scripts, tokens, strict=True)
            ]
            if stopping_criteria is not None:
                flags = stopping_criteria(output, None).tolist()
                unfinished = [running and not flag for running, flag in zip(unfinished, flags, strict=True)]
            if not any(unfinished):
                break
        return output

    def _script(self, prompt, thinking_phase):
        """The rest of the script of the question the prompt asks; a thinking prompt may already hold its start."""
        text = "".join(chr(token) for token in prompt if token < THINK_END)
        thinking, answer = next(script for question, script in self.scripts.items() if question in text)
        if not thinking_phase:
            return answer
        return thinking[len(characters(text.split(OPENING, 1)[1])) :]


SCRIPTS = {
    "Which family is Esox in?": ("Pike are fish.</think>", "Esocidae"),
    "Which gene does Drug3 target?": ("Let me list: " + "A | r | B\n" * 60, "Gene3"),
    "Who wrote Spy Hard, the 1996 parody film?": ("Facts:\n" + TRIPLES, "Jason Friedberg"),
    "Short?": ("Hmm.<|im_end|>", "Yes"),
}
PROMPTS = [Prompt(system="Answer.", user=question) for question in SCRIPTS]


def scripted(cls, thinking, **settings):
    """A Hugging Face backend around the scripted batch model, without loading anything."""
    llm = object.__new__(cls)
    llm._tokenizer, llm._model = CharacterTokenizer(), ScriptedBatchModel(SCRIPTS)
    llm.name, llm.device, llm.thinking, llm.max_new_tokens = "fake", "cpu", thinking, 48
    llm.thinking_budget, llm.loop_guard, llm.revision = 300, LoopGuard(), None
    llm.batch_size = settings.get("batch_size", 1)
    return llm


def without_time(generations):
    """The generations with their wall-clock time zeroed, for exact comparison."""
    return [replace(generation, seconds=0.0) for generation in generations]


# --- batching helpers -----------------------------------------------------------------------------


def test_length_groups_put_similar_lengths_together_and_keep_ties_in_order():
    assert length_groups([50, 10, 30, 10, 40], 2) == [[1, 3], [2, 4], [0]]
    assert length_groups([5, 5, 5], 8) == [[0, 1, 2]]


def test_left_pad_pads_on_the_left_and_masks_the_padding():
    ids, mask = left_pad([[1, 2, 3], [4]], pad_id=0)
    assert ids.tolist() == [[1, 2, 3], [0, 0, 4]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


@pytest.mark.parametrize(
    ("generated", "stopped_at", "expected"),
    [
        ([5, 6, 9, 0, 0], None, ([5, 6, 9], False)),  # ended at stop id 9, padding dropped
        ([5, 6, 7, 8], None, ([5, 6, 7, 8], False)),  # ran to the budget
        ([5, 6, 7, 8, 9, 0], 2, ([5, 6], True)),  # the guard stopped it before it ended
        ([5, 6, 9, 0, 0, 0], 4, ([5, 6, 9], False)),  # flagged while padded after its end
        ([5, 6, 9, 0], 3, ([5, 6, 9], False)),  # ended at the very step it was flagged
        ([5, 6, 7, 8], 4, ([5, 6, 7, 8], True)),  # stopped by the guard at the batch's last step
    ],
)
def test_row_ids(generated, stopped_at, expected):
    assert row_ids(generated, {9}, stopped_at) == expected


def test_loop_criteria_records_where_each_row_was_stopped():
    guard = LoopGuard(min_repeats=3, max_period=4, min_span=6)
    criteria = LoopCriteria(guard, prompt_length=1)
    loop, plain = [1, 2] * 8, list(range(20, 36))
    for length in range(1, 17):
        criteria(torch.tensor([[7, *loop[:length]], [7, *plain[:length]]]), None)  # pyright: ignore[reportArgumentType]
    assert criteria.looping == {0} and criteria.stopped_at == {0: 8}


def test_first_detection_after_a_prefix_skips_only_the_checks_already_done():
    ids = list(range(30)) + [1, 2, 3, 4, 5] * 10
    whole = first_detection(ids, LoopGuard())
    assert whole is not None and whole.at_token == 56
    assert first_detection(ids, LoopGuard(), after=48) == whole
    assert first_detection(ids, LoopGuard(), after=56) == replace(whole, loop=replace(whole.loop, repeats=6), at_token=64)


# --- batched replies equal single replies ---------------------------------------------------------


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_batched_replies_are_the_single_replies(thinking, batch_size):
    single = scripted(HuggingFaceLLM, thinking)
    batched = scripted(BatchedHuggingFaceLLM, thinking, batch_size=batch_size)
    expected = [single.generate(prompt) for prompt in PROMPTS]
    assert without_time(batched.generate_batch(PROMPTS)) == without_time(expected)
    assert max(rows for rows, _budget, _guarded in batched._model.batches) == batch_size


def test_each_row_of_a_thinking_batch_stops_on_its_own():
    llm = scripted(BatchedHuggingFaceLLM, True, batch_size=4)
    closed, looped, budget, empty = llm.generate_batch(PROMPTS)
    assert (closed.thinking_stop, closed.text) == ("closed", "Esocidae")
    assert (looped.thinking_stop, looped.loop_period, looped.loop_start_token, looped.text) == ("loop", 10, 13, "Gene3")
    assert (budget.thinking_stop, budget.reasoning_tokens, budget.text) == ("budget", 300, "Jason Friedberg")
    assert empty.thinking_stop == "budget" and empty.text == "Yes"  # ended its turn without closing the thinking: forced
    thinking_phase, answer_phase = llm._model.batches
    assert thinking_phase == (4, 300, True) and answer_phase == (4, 48, False)


def test_a_batch_reply_takes_an_equal_share_of_the_batch_time():
    generations = scripted(BatchedHuggingFaceLLM, False, batch_size=4).generate_batch(PROMPTS)
    assert len({generation.seconds for generation in generations}) == 1


def test_think_then_answer_batch_asks_only_the_rows_that_need_an_answer_phase():
    calls = []

    def complete(texts, budget, thinking_phase):
        """No thinking block for 'plain' (short), a closed one for 'think'."""
        calls.append((list(texts), budget, thinking_phase))
        if thinking_phase:
            return [
                Completion("ok", 1, StopReason.END_OF_TURN)
                if "plain" in text
                else Completion("hm</think>", 2, StopReason.THINKING_END)
                for text in texts
            ]
        return [Completion("answer", 1, StopReason.END_OF_TURN) for _text in texts]

    plain, thought = think_then_answer_batch(["plain\n", "think\n<think>\n"], complete, 100, 10)
    assert (plain.answer, plain.thinking_stop) == ("ok", None)
    assert (thought.answer, thought.reasoning, thought.thinking_stop) == ("answer", "hm", "closed")
    assert [len(texts) for texts, _budget, _phase in calls] == [2, 1]


# --- vLLM -----------------------------------------------------------------------------------------


def scripted_decode(scripts, calls):
    """A `Decode` that continues each token prompt with its script (looked up by the prompt's first id)."""

    def decode(prompts, max_tokens, stop_ids):
        """New ids per prompt: the script from where the prompt left it, up to a stop id or `max_tokens`."""
        calls.append((len(prompts), max_tokens))
        replies = []
        for prompt in prompts:
            script = scripts[prompt[0]]
            done = len(prompt) - 1
            new = []
            for token in script[done : done + max_tokens]:
                new.append(token)
                if token in stop_ids:
                    break
            replies.append(new)
        return replies

    return decode


def test_guarded_decode_cuts_a_loop_where_a_guarded_generate_stops_it():
    guard = LoopGuard()
    looping = characters("Let me list: " + "A | r | B\n" * 300)
    closing = [*range(2000, 2600), THINK_END]
    plain = list(range(3000, 3100))
    calls = []
    decode = scripted_decode({1: looping, 2: closing, 3: plain}, calls)
    decoded = guarded_decode([[1], [2], [3]], 1000, {THINK_END}, guard, decode)
    detection = first_detection(looping, guard)
    assert detection is not None
    assert decoded[0] == (looping[: detection.at_token], detection.loop)
    assert decoded[1] == (closing, None)
    assert decoded[2][1] is None and len(decoded[2][0]) == 100
    assert calls[0] == (3, 256) and all(max_tokens == 256 for _rows, max_tokens in calls)


def test_guarded_decode_without_a_guard_is_one_call_and_stops_at_the_budget():
    calls = []
    decoded = guarded_decode([[1]], 50, {THINK_END}, None, scripted_decode({1: characters("z" * 80)}, calls))
    assert len(decoded[0][0]) == 50 and calls == [(1, 50)]


@pytest.mark.parametrize(
    ("token_ids", "finish_reason", "stop_reason", "expected"),
    [((5, 9), "stop", 9, [5, 9]), ((5,), "stop", 9, [5, 9]), ((5, 6), "length", None, [5, 6]), ((5, 2), "stop", None, [5, 2])],
)
def test_output_ids_keep_the_stop_id(token_ids, finish_reason, stop_reason, expected):
    assert output_ids(token_ids, finish_reason, stop_reason) == expected


def test_the_vllm_backend_says_how_to_install_vllm_when_it_is_missing(monkeypatch):
    def missing(name):
        """vllm is not installed."""
        raise ModuleNotFoundError(f"No module named {name!r}")

    monkeypatch.setattr(vllm_backend.importlib, "import_module", missing)
    with pytest.raises(ImportError, match="Linux"):
        VllmLLM("Qwen/Qwen3.5-0.8B")


def test_the_vllm_backend_answers_like_the_batched_backend_with_the_same_tokens(monkeypatch):
    def decode(prompts, max_tokens, stop_ids):
        """Replay the scripted batch model through the vLLM interface."""
        model = ScriptedBatchModel(SCRIPTS)
        ids, mask = left_pad(prompts, PAD)
        output = model.generate(ids, mask, max_tokens, sorted(stop_ids), PAD)[:, ids.shape[1] :].tolist()
        return [row_ids(row, stop_ids, None)[0] for row in output]

    llm = scripted(VllmLLM, True, batch_size=4)
    llm._end_ids = {END_OF_TURN}
    llm._answer_room = answer_room(llm._tokenizer, llm.max_new_tokens)
    llm._context_length = 4096
    monkeypatch.setattr(llm, "_decode", decode, raising=False)
    expected = scripted(BatchedHuggingFaceLLM, True, batch_size=4).generate_batch(PROMPTS)
    assert without_time(llm.generate_batch(PROMPTS)) == without_time(expected)


@pytest.mark.parametrize("thinking", [False, True])
def test_the_vllm_backend_refuses_a_prompt_whose_reply_would_not_fit_its_context(monkeypatch, thinking):
    llm = scripted(VllmLLM, thinking)
    llm._end_ids = {END_OF_TURN}
    llm._answer_room = answer_room(llm._tokenizer, llm.max_new_tokens)
    prompt = len(characters(llm.render(PROMPTS[0])))
    needed = prompt + (llm.thinking_budget + llm._answer_room if thinking else llm.max_new_tokens)
    monkeypatch.setattr(llm, "_decode", lambda prompts, max_tokens, stop_ids: [[END_OF_TURN]] * len(prompts), raising=False)
    llm._context_length = needed
    llm.generate_batch(PROMPTS[:1])
    llm._context_length = needed - 1
    with pytest.raises(ValueError, match="vLLM context"):
        llm.generate_batch(PROMPTS[:1])


# --- config and backends --------------------------------------------------------------------------

BASE = {"name": "t", "benchmarks": {"HiddenPathQA": None}, "models": ["Qwen/Qwen3.5-0.8B"]}


def test_backend_defaults_to_hf_one_prompt_at_a_time_and_is_in_the_manifest():
    config = RunConfig.model_validate(BASE)
    assert (config.generation.backend, config.generation.batch_size) == ("hf", 1)
    settings = generation_settings(RunConfig.model_validate(BASE | {"generation": {"backend": "hf_batched", "batch_size": 8}}))
    assert (settings["backend"], settings["batch_size"]) == ("hf_batched", 8)


@pytest.mark.parametrize(
    "generation",
    [{"backend": "hf", "batch_size": 4}, {"backend": "tgi"}, {"batch_size": 0}],
)
def test_invalid_backend_settings_are_rejected(generation):
    with pytest.raises(ValidationError):
        RunConfig.model_validate(BASE | {"generation": generation})


def test_the_vllm_backend_rejects_offloaded_models():
    models = [{"name": "google/gemma-4-E4B-it", "offload": "per_layer_embeddings"}]
    with pytest.raises(ValidationError, match="cannot offload"):
        RunConfig.model_validate(BASE | {"models": models, "generation": {"backend": "vllm", "batch_size": 8}})


def test_every_backend_is_registered():
    assert {"hf": HuggingFaceLLM, "hf_batched": BatchedHuggingFaceLLM, "vllm": VllmLLM} == BACKENDS


class EchoLLM(LLM):
    """Answers with the question; records the prompts of each call."""

    name, device, max_new_tokens = "fake", "cpu", 48

    def __init__(self):
        """No calls yet."""
        self.calls = []

    def generate(self, prompt):
        """The question as the reply."""
        self.calls.append([prompt.user])
        return Generation(prompt.user, 1, 1, 0.0)


def test_generate_batch_defaults_to_one_generate_per_prompt():
    llm = EchoLLM()
    assert [generation.text for generation in llm.generate_batch(PROMPTS[:2])] == [prompt.user for prompt in PROMPTS[:2]]
    assert llm.calls == [[PROMPTS[0].user], [PROMPTS[1].user]]
