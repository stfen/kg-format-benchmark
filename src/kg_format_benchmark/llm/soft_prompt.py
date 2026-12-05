"""Feed a prompt whose facts block is a sequence of vectors (soft prompt) to a Hugging Face causal LM.

The chat template is rendered as text as usual; the text before and after the KG embedding placeholder
is embedded with the model's own embedding table, and the soft vectors go in between. Models with
per-layer token embeddings (Gemma 3n / 4) also need token ids for every position: soft positions get
the padding id, as `transformers` does for image tokens.
"""

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from kg_format_benchmark.prompts.templates import KG_EMBEDDING_PLACEHOLDER

IGNORED_LABEL = -100  # positions the loss skips


@dataclass(frozen=True)
class SoftPromptInputs:
    """Embedded prompt (and optional target): vectors for the model, ids for per-layer embeddings and labels."""

    embeddings: torch.Tensor  # [1, sequence, hidden]
    token_ids: torch.Tensor  # [1, sequence]; padding id at soft positions
    labels: torch.Tensor  # [1, sequence]; target ids on target positions, IGNORED_LABEL elsewhere
    soft_tokens: int


def tokenize_text(tokenizer: PreTrainedTokenizerBase, text: str) -> torch.Tensor:
    """Token ids [1, n] of already-templated text (the template wrote every special token itself)."""
    return tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]


def build_soft_inputs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    rendered_prompt: str,
    soft_vectors: torch.Tensor,
    padding_id: int,
    target_ids: torch.Tensor | None = None,
) -> SoftPromptInputs:
    """Embed `rendered_prompt` with `soft_vectors` [n, hidden] in place of the placeholder, then `target_ids` [1, m]."""
    if rendered_prompt.count(KG_EMBEDDING_PLACEHOLDER) != 1:
        raise ValueError("the rendered prompt must contain the KG embedding placeholder exactly once")
    before, after = rendered_prompt.split(KG_EMBEDDING_PLACEHOLDER)
    device = model.device
    ids_before = tokenize_text(tokenizer, before).to(device)
    ids_after = tokenize_text(tokenizer, after).to(device)
    target = target_ids.to(device) if target_ids is not None else ids_after[:, :0]
    soft_count = soft_vectors.shape[0]
    soft_ids = torch.full((1, soft_count), padding_id, dtype=ids_before.dtype, device=device)
    embed = model.get_input_embeddings()
    embeddings = torch.cat(
        [embed(ids_before), soft_vectors.to(device=device, dtype=model.dtype)[None], embed(ids_after), embed(target)], dim=1
    )
    token_ids = torch.cat([ids_before, soft_ids, ids_after, target], dim=1)
    labels = torch.cat([torch.full_like(token_ids[:, : token_ids.shape[1] - target.shape[1]], IGNORED_LABEL), target], dim=1)
    return SoftPromptInputs(embeddings, token_ids, labels, soft_count)


def forward_kwargs(model: PreTrainedModel, inputs: SoftPromptInputs) -> dict[str, Any]:
    """Keyword arguments for the model's forward pass on embedded inputs (per-layer inputs where the model has them)."""
    kwargs: dict[str, Any] = {"inputs_embeds": inputs.embeddings}
    for module in model.modules():
        if getattr(module, "hidden_size_per_layer_input", 0) and hasattr(module, "get_per_layer_inputs"):
            kwargs["per_layer_inputs"] = module.get_per_layer_inputs(inputs.token_ids)
            break
    return kwargs


def greedy_decode(
    model: PreTrainedModel, inputs: SoftPromptInputs, max_new_tokens: int, stop_ids: Collection[int]
) -> list[int]:
    """Greedy decoding from embedded inputs with a key-value cache; returns the new token ids, stop token included.

    Same decision rule as `generate(do_sample=False)` (argmax at every step), written out because
    `generate` cannot pass per-layer inputs for soft positions.
    """
    generated: list[int] = []
    with torch.no_grad():
        output = model(**forward_kwargs(model, inputs), use_cache=True, logits_to_keep=1)
        for _ in range(max_new_tokens):
            next_id = int(output.logits[0, -1].argmax())
            generated.append(next_id)
            if next_id in stop_ids:
                break
            next_input = torch.tensor([[next_id]], device=model.device)
            output = model(input_ids=next_input, past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
    return generated


def soft_prompt_loss(model: PreTrainedModel, inputs: SoftPromptInputs) -> torch.Tensor:
    """Mean cross-entropy of the target tokens given the embedded prompt; gradients reach the soft vectors."""
    return model(**forward_kwargs(model, inputs), labels=inputs.labels).loss
