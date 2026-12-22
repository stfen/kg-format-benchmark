from kg_format_benchmark.llm.budget_forcing import (
    FORCED_END_NOTE,
    Completion,
    StopReason,
    ThinkingStop,
    think_then_answer,
)
from kg_format_benchmark.llm.loops import Loop

QWEN_PROMPT = "<|im_start|>assistant\n<think>\n"
GEMMA_PROMPT = "<start_of_turn>model\n"


def fake_complete(first: Completion, answer: str = "Esocidae"):
    """A `Complete` returning `first` in the thinking phase and `answer` in the answer phase; records its calls."""
    calls = []

    def complete(prompt, budget, stop_at_thinking_end):
        calls.append((prompt, budget, stop_at_thinking_end))
        return first if stop_at_thinking_end else Completion(answer, 3, StopReason.END_OF_TURN)

    return complete, calls


def test_closed_thinking_is_kept_and_the_answer_generated_after_it():
    complete, calls = fake_complete(Completion("Esox is in Esocidae.\n</think>", 7, StopReason.THINKING_END))
    reply = think_then_answer(QWEN_PROMPT, complete, thinking_budget=512, answer_budget=48)
    assert (reply.reasoning, reply.answer, reply.thinking_forced) == ("Esox is in Esocidae.", "Esocidae", False)
    assert (reply.completion_tokens, reply.reasoning_tokens, reply.answer_truncated) == (10, 7, False)
    assert (reply.thinking_stop, reply.reasoning_tokens_generated, reply.loop) == (ThinkingStop.CLOSED, 7, None)
    assert calls == [(QWEN_PROMPT, 512, True), (QWEN_PROMPT + "Esox is in Esocidae.\n</think>\n\n", 48, False)]


def test_thinking_at_the_budget_is_closed_by_force():
    complete, calls = fake_complete(Completion("the facts, the facts, the facts", 512, StopReason.LENGTH))
    reply = think_then_answer(QWEN_PROMPT, complete, thinking_budget=512, answer_budget=48)
    assert reply.thinking_forced and reply.answer == "Esocidae"
    assert reply.thinking_stop is ThinkingStop.BUDGET
    assert reply.reasoning == "the facts, the facts, the facts"
    assert calls[1][0] == QWEN_PROMPT + "the facts, the facts, the facts" + FORCED_END_NOTE + "</think>\n\n"


def test_thinking_cut_at_a_loop_is_closed_like_at_the_budget():
    loop = Loop(start=5, period=4, repeats=3)
    complete, calls = fake_complete(Completion("Look: the facts,", 20, StopReason.LOOP, loop))
    reply = think_then_answer(QWEN_PROMPT, complete, thinking_budget=4096, answer_budget=48)
    assert (reply.thinking_stop, reply.thinking_forced, reply.loop) == (ThinkingStop.LOOP, True, loop)
    assert (reply.reasoning_tokens, reply.reasoning_tokens_generated, reply.completion_tokens) == (9, 20, 23)
    assert (reply.reasoning, reply.answer) == ("Look: the facts,", "Esocidae")
    assert calls[1] == (QWEN_PROMPT + "Look: the facts," + FORCED_END_NOTE + "</think>\n\n", 48, False)


def test_reply_without_thinking_is_never_cut_by_the_loop_guard():
    loop = Loop(start=0, period=1, repeats=30)
    complete, calls = fake_complete(Completion("x", 32, StopReason.LOOP, loop), answer="x" * 48)
    reply = think_then_answer(GEMMA_PROMPT, complete, thinking_budget=4096, answer_budget=48)
    assert (reply.answer, reply.thinking_stop, reply.loop) == ("x" * 48, None, None)
    assert calls == [(GEMMA_PROMPT, 4096, True), (GEMMA_PROMPT, 48, False)]


def test_thinking_opened_by_the_model_uses_its_family_delimiters():
    complete, calls = fake_complete(Completion("<|channel>thought\nlooking at facts", 512, StopReason.LENGTH))
    reply = think_then_answer(GEMMA_PROMPT, complete, thinking_budget=512, answer_budget=48)
    assert (reply.reasoning, reply.answer, reply.thinking_forced) == ("looking at facts", "Esocidae", True)
    assert calls[1][0].endswith("looking at facts" + FORCED_END_NOTE + "<channel|>\n\n")


def test_reply_without_thinking_needs_no_answer_phase():
    complete, calls = fake_complete(Completion("Esocidae", 4, StopReason.END_OF_TURN))
    reply = think_then_answer(GEMMA_PROMPT, complete, thinking_budget=512, answer_budget=48)
    assert (reply.reasoning, reply.answer, reply.thinking_forced) == (None, "Esocidae", False)
    assert len(calls) == 1


def test_long_reply_without_thinking_is_cut_at_the_answer_budget():
    complete, calls = fake_complete(Completion("Esocidae " * 50, 100, StopReason.END_OF_TURN))
    reply = think_then_answer(GEMMA_PROMPT, complete, thinking_budget=512, answer_budget=48)
    assert (reply.answer, reply.reasoning_tokens, reply.thinking_forced) == ("Esocidae", None, False)
    assert calls == [(GEMMA_PROMPT, 512, True), (GEMMA_PROMPT, 48, False)]
