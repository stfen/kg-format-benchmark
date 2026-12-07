"""Base class of the LLM backends and the result of one generation."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import TracebackType
from typing import Self

from kg_format_benchmark.prompts import Prompt


@dataclass(frozen=True)
class Generation:
    """A model's reply with its cost: token counts in that model's tokenizer and wall-clock time.

    `text` is the final answer only; a reasoning model's thinking is kept apart in `reasoning`
    (None when the model did not think). `prompt_tokens` includes the `soft_tokens` vectors of the
    KG embedding condition, so costs stay comparable with the text formats.
    """

    text: str
    prompt_tokens: int  # chat template included
    completion_tokens: int  # newly generated tokens (thinking included), end-of-sequence token included
    seconds: float  # encoding + generation + decoding
    reasoning: str | None = None
    reasoning_tokens: int | None = None
    soft_tokens: int = 0
    thinking_forced: bool | None = None  # thinking hit its budget and was closed for the model (thinking only)
    truncated: bool | None = None  # the answer hit its token budget; None: the backend did not say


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

    @abstractmethod
    def generate(self, prompt: Prompt) -> Generation:
        """Answer one prompt."""
        raise NotImplementedError

    def close(self) -> None:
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
