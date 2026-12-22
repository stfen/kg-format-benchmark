"""Base class of the LLM backends and the result of one generation."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from kg_format_benchmark.prompts import Prompt


@dataclass(frozen=True)
class Generation:
    """A model's reply with its cost: token counts in that model's tokenizer and wall-clock time.

    `text` is the final answer only; a reasoning model's thinking is kept apart in `reasoning`
    (None when the model did not think).
    """

    text: str
    prompt_tokens: int  # chat template included
    completion_tokens: int  # newly generated tokens (thinking included), end-of-sequence token included
    seconds: float  # encoding + generation + decoding
    reasoning: str | None = None
    reasoning_tokens: int | None = None  # thinking tokens kept (a loop cut after its first copy)
    thinking_forced: bool | None = None  # thinking hit its budget or a loop and was closed for the model (thinking only)
    truncated: bool | None = None  # the answer hit its token budget; None: the backend did not say
    thinking_stop: str | None = None  # "closed", "budget" or "loop" (`llm.budget_forcing.ThinkingStop`)
    loop_period: int | None = None  # tokens per copy of the loop the thinking was cut at
    loop_start_token: int | None = None  # where that loop began, in the generated thinking tokens
    reasoning_tokens_generated: int | None = None  # thinking tokens generated, a cut-off loop included


class LLM(ABC):
    """A loaded language model that answers prompts with greedy (deterministic) decoding.

    Use it as a context manager so its memory is freed even when generation fails:
    `with HuggingFaceLLM(name) as llm: llm.generate(prompt)`.
    """

    name: str
    device: str
    max_new_tokens: int
    thinking: bool = False  # reasoning mode switched on in the chat template
    revision: str | None = None  # exact model version (e.g. a Hub commit hash), if the backend knows it
    batch_size: int = 1  # prompts the backend decodes together

    @abstractmethod
    def generate(self, prompt: Prompt) -> Generation:
        """Answer one prompt."""
        raise NotImplementedError

    def generate_batch(self, prompts: Sequence[Prompt]) -> list[Generation]:
        """Answer several prompts, in their order; backends that decode in batches override this loop."""
        return [self.generate(prompt) for prompt in prompts]

    def close(self) -> None:  # noqa: B027 - an optional hook, not an abstract method
        """Free the model's memory; backends that hold no resources can keep this no-op."""

    def __enter__(self) -> Self:
        """Return the model itself for use in a `with` block."""
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the model when the `with` block ends, also on errors."""
        self.close()
