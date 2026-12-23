"""LLM backend on vLLM (Linux with an NVIDIA GPU only), with prefix caching and the loop guard run between chunks.

vLLM is not a dependency of the project: its wheels pin another torch than the project's, so it lives in its own
environment (see `scripts/bench_throughput.py`) and is imported only when this backend is loaded.

Prompts are rendered, budget-forced and scored exactly as with `HuggingFaceLLM`; only decoding differs. vLLM has no
stopping criteria that see token ids, so a guarded thinking phase is generated in chunks of `LOOP_CHECK_CHUNK`
tokens. After each chunk the guard's checks (every `CHECK_EVERY` tokens, as `LoopCriteria` does them) are replayed
on the new ids, and a loop cuts the row at the check step that found it, so the extra tokens of the chunk are
dropped. Prefix caching makes sending the grown prompt again cheap.
"""

import gc
import importlib
from collections.abc import Callable, Collection, Sequence
from types import ModuleType
from typing import Any

from transformers import AutoTokenizer, GenerationConfig, PreTrainedTokenizerBase

from kg_format_benchmark.llm.batched import BatchedHuggingFaceLLM
from kg_format_benchmark.llm.budget_forcing import (
    ANSWER_GAP,
    DEFAULT_THINKING_BUDGET,
    FORCED_END_NOTE,
    Completion,
    thinking_stop_ids,
    to_completion,
)
from kg_format_benchmark.llm.device import Offload, effective_dtype, empty_cache
from kg_format_benchmark.llm.huggingface import DEFAULT_MAX_NEW_TOKENS, end_of_turn_ids, hub_revision, tokenize_text
from kg_format_benchmark.llm.loops import DEFAULT_LOOP_GUARD, Loop, LoopGuard, first_detection
from kg_format_benchmark.llm.reasoning_split import THINKING_DELIMITERS

LOOP_CHECK_CHUNK = 256  # tokens generated between two replays of the loop guard
MAX_PROMPT_TOKENS = 16384  # room for the prompt; the longest one is ~12k tokens (ChronoQG in JSON at noise r8)
GPU_MEMORY_UTILIZATION = 0.9  # vLLM's default share of the GPU for weights and KV cache
INSTALL_HINT = "the vllm backend needs vLLM in this environment (Linux + CUDA only); see scripts/bench_throughput.py"

# (token id prompts, max new tokens, stop ids; none: ignore end-of-sequence) -> new ids per prompt, a final stop id kept
type Decode = Callable[[list[list[int]], int, Collection[int]], list[list[int]]]


def import_vllm() -> ModuleType:
    """The `vllm` package; raises `ImportError` with how to install it if it is missing."""
    try:
        return importlib.import_module("vllm")
    except ImportError as error:
        raise ImportError(INSTALL_HINT) from error


def output_ids(token_ids: Sequence[int], finish_reason: str | None, stop_reason: int | str | None) -> list[int]:
    """A vLLM completion's ids with the stop id it ended on, also if vLLM left that id out of `token_ids`."""
    ids = list(token_ids)
    if finish_reason == "stop" and isinstance(stop_reason, int) and (not ids or ids[-1] != stop_reason):
        ids.append(stop_reason)
    return ids


def answer_room(tokenizer: PreTrainedTokenizerBase, max_new_tokens: int) -> int:
    """Tokens the answer phase may add after the thinking budget: the longest forced end of the thinking, then the answer."""
    ends = [FORCED_END_NOTE + delimiters.closing + ANSWER_GAP for delimiters in THINKING_DELIMITERS]
    return max(len(tokenizer.encode(end, add_special_tokens=False)) for end in ends) + max_new_tokens


def guarded_decode(
    prompts: Sequence[Sequence[int]], budget: int, stop_ids: Collection[int], guard: LoopGuard | None, decode: Decode
) -> list[tuple[list[int], Loop | None]]:
    """Each prompt's generated ids (at most `budget`, ending at a stop id) and the loop the guard cut it at, if any.

    Without a guard this is one `decode` call. With one, rows are decoded in chunks of `LOOP_CHECK_CHUNK` tokens and
    a looping row is cut where a guarded `generate` would have stopped it.
    """
    generated: list[list[int]] = [[] for _ in prompts]
    loops: dict[int, Loop] = {}
    active = list(range(len(prompts)))
    chunk = LOOP_CHECK_CHUNK if guard else budget
    while active:
        max_tokens = min(chunk, budget - len(generated[active[0]]))  # rows still active have generated alike
        new_ids = decode([[*prompts[row], *generated[row]] for row in active], max_tokens, stop_ids)
        still_active: list[int] = []
        for row, ids in zip(active, new_ids, strict=True):
            checked = len(generated[row])
            generated[row] += ids
            ended = bool(ids) and ids[-1] in stop_ids
            detection = first_detection(generated[row], guard, after=checked) if guard else None
            if detection is not None and (not ended or detection.at_token < len(generated[row])):
                generated[row] = generated[row][: detection.at_token]
                loops[row] = detection.loop
            elif not ended and len(ids) == max_tokens and len(generated[row]) < budget:
                still_active.append(row)  # fewer ids than asked for: vLLM ended the row (e.g. at its context limit)
        active = still_active
    return [(ids, loops.get(row)) for row, ids in enumerate(generated)]


class VllmLLM(BatchedHuggingFaceLLM):
    """A Hugging Face Hub model served by an in-process vLLM engine with prefix caching (greedy, seed 0).

    Rendering, budget forcing, length grouping and `Generation` fields are those of `BatchedHuggingFaceLLM`;
    `batch_size` is how many prompts go to the engine at once. `offload` is not supported. The engine's context holds
    a prompt of `MAX_PROMPT_TOKENS` plus both budgets; a longer prompt is an error, never a shortened reply.
    """

    def __init__(
        self,
        name: str,
        device: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        thinking: bool = False,
        dtype: str = "auto",
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        offload: Offload | None = None,
        loop_guard: LoopGuard | None = DEFAULT_LOOP_GUARD,
        batch_size: int = 1,
    ):
        """Start a vLLM engine for `name` on the GPU; fails with an install hint if vLLM is missing."""
        vllm = import_vllm()
        if offload is not None:
            raise ValueError(f"the vllm backend cannot offload ({offload!r}); use the hf or hf_batched backend")
        self.name = name
        self.device = device or "cuda"
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        self.thinking_budget = thinking_budget
        self.loop_guard = loop_guard
        self.batch_size = batch_size
        self.dtype = effective_dtype(dtype, self.device)
        self._tokenizer = AutoTokenizer.from_pretrained(name)
        self._end_ids = end_of_turn_ids(self._tokenizer, GenerationConfig.from_pretrained(name).eos_token_id)
        self._answer_room = answer_room(self._tokenizer, max_new_tokens)
        self._context_length = MAX_PROMPT_TOKENS + thinking_budget + self._answer_room
        self._vllm = vllm
        self._engine: Any = vllm.LLM(
            model=name,
            dtype=str(self.dtype).removeprefix("torch."),
            seed=0,
            enable_prefix_caching=True,
            max_model_len=self._context_length,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        )
        self.revision = hub_revision(name)

    def close(self) -> None:
        """Shut the engine down and release the GPU memory it used."""
        if self._engine is None:
            return
        self._engine = None
        gc.collect()
        empty_cache(self.device)

    def _complete(self, rendered: str, budget: int, thinking_phase: bool) -> Completion:
        """`_complete_batch` for one text."""
        return self._complete_batch([rendered], budget, thinking_phase)[0]

    def _complete_batch(self, texts: Sequence[str], budget: int, thinking_phase: bool) -> list[Completion]:
        """Greedy completions of the texts; in the thinking phase also stop at the thinking end and cut at a loop."""
        end_ids = self._stop_ids()
        thinking_ids = thinking_stop_ids(self._tokenizer) if thinking_phase else set()
        prompts = [tokenize_text(self._tokenizer, text)[0].tolist() for text in texts]
        needed = max(map(len, prompts), default=0) + budget + (self._answer_room if thinking_phase else 0)
        if needed > self._context_length:  # vLLM would shorten the reply without an error
            raise ValueError(f"a prompt and its budgets need {needed} tokens, the vLLM context has {self._context_length}")
        guard = self.loop_guard if thinking_phase else None
        decoded = guarded_decode(prompts, budget, end_ids | thinking_ids, guard, self._decode)
        return [to_completion(self._tokenizer, ids, end_ids, thinking_ids, budget, loop) for ids, loop in decoded]

    def _stop_ids(self) -> set[int]:
        """Token ids that end a reply: the tokenizer's and the generation config's end-of-sequence ids."""
        return self._end_ids

    def _decode(self, prompts: list[list[int]], max_tokens: int, stop_ids: Collection[int]) -> list[list[int]]:
        """One greedy vLLM call over token id prompts; without `stop_ids` every row runs to `max_tokens`."""
        params = self._vllm.SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            stop_token_ids=sorted(stop_ids),
            ignore_eos=not stop_ids,
            skip_special_tokens=False,
        )
        outputs = self._engine.generate([{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False)
        return [
            output_ids(result.outputs[0].token_ids, result.outputs[0].finish_reason, result.outputs[0].stop_reason)
            for result in outputs
        ]
