"""Train the soft-prompt encoder of one LLM: the LLM is frozen, only the projections learn.

Each training question is shown with the same prompt as in experiments (KG embedding condition) and
the loss is the cross-entropy of its gold answers, written the way a reply should be
(`answer 1 | answer 2` and the end-of-turn token). Training questions never overlap the evaluation
slice (see `benchmarks.build.build_training_slices`).
"""

import logging
import random
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch

from kg_format_benchmark.kge.encoder import SoftPromptEncoder
from kg_format_benchmark.kge.transe import TrainedTransE
from kg_format_benchmark.llm.huggingface import HuggingFaceLLM
from kg_format_benchmark.llm.soft_prompt import soft_prompt_loss, tokenize_text
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.questions import OpenQuestion
from kg_format_benchmark.prompts import build_prompt
from kg_format_benchmark.prompts.templates import ANSWER_SEPARATOR

logger = logging.getLogger("kg_format_benchmark.kge")
EMBEDDING_NORM_SAMPLE = 4096  # token embeddings averaged to set the soft vectors' norm


@dataclass(frozen=True)
class EncoderTrainingSettings:
    """Hyperparameters of soft-prompt encoder training."""

    epochs: int = 3
    learning_rate: float = 1e-4
    accumulation_steps: int = 8  # questions per optimizer step
    projection_size: int = 512
    max_target_answers: int = 5  # longer gold lists are cut, most of the signal is in the first answers
    seed: int = 0


def target_text(question: OpenQuestion, max_answers: int) -> str:
    """The reply the model should learn to give: the gold answers joined by the answer separator."""
    return f" {ANSWER_SEPARATOR} ".join(question.answers[:max_answers])


def embedding_norm(llm: HuggingFaceLLM) -> float:
    """Average norm of the LLM's input embeddings (as the model computes them, scaling included)."""
    embed = llm.model.get_input_embeddings()
    token_ids = torch.arange(min(EMBEDDING_NORM_SAMPLE, embed.num_embeddings), device=llm.model.device)
    with torch.no_grad():
        return float(torch.linalg.vector_norm(embed(token_ids).float(), dim=-1).mean())


def train_encoder(
    llm: HuggingFaceLLM,
    transe: TrainedTransE,
    questions: Sequence[OpenQuestion],
    settings: EncoderTrainingSettings = EncoderTrainingSettings(),
    order: TripleOrder = TripleOrder.AS_BUILT,
) -> tuple[SoftPromptEncoder, dict]:
    """Train a new encoder for `llm` on `questions`; returns it with metadata (settings, losses, time).

    The prompt is rendered without thinking, so the encoder learns to answer directly; it is reused as
    is when the same model runs with thinking on.
    """
    torch.manual_seed(settings.seed)
    random_generator = random.Random(settings.seed)
    llm.model.requires_grad_(False)
    hidden_size = llm.model.get_input_embeddings().embedding_dim
    encoder = SoftPromptEncoder(transe, hidden_size, embedding_norm(llm), settings.projection_size).to(llm.model.device)
    trainable = [parameter for parameter in encoder.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=settings.learning_rate)
    stop_id = llm.tokenizer.eos_token_id if llm.tokenizer.eos_token_id is not None else min(llm.stop_ids())
    started = time.perf_counter()
    epoch_losses: list[float] = []
    for epoch in range(settings.epochs):
        order_of_questions = list(questions)
        random_generator.shuffle(order_of_questions)
        total = 0.0
        optimizer.zero_grad()
        for index, question in enumerate(order_of_questions, start=1):
            loss = _question_loss(llm, encoder, question, settings, order, stop_id)
            (loss / settings.accumulation_steps).backward()
            total += float(loss)
            if index % settings.accumulation_steps == 0 or index == len(order_of_questions):
                optimizer.step()
                optimizer.zero_grad()
        epoch_losses.append(total / max(1, len(order_of_questions)))
        logger.info("%s: encoder epoch %d/%d, loss %.3f", llm.name, epoch + 1, settings.epochs, epoch_losses[-1])
    metadata = {
        "model": llm.name,
        "model_revision": llm.revision,
        "training_questions": [question.id for question in questions],
        "settings": asdict(settings),
        "triple_order": str(order),
        "epoch_losses": epoch_losses,
        "seconds": round(time.perf_counter() - started, 1),
        "transe_settings": asdict(transe.settings),
    }
    return encoder.eval(), metadata


def _question_loss(
    llm: HuggingFaceLLM,
    encoder: SoftPromptEncoder,
    question: OpenQuestion,
    settings: EncoderTrainingSettings,
    order: TripleOrder,
    stop_id: int,
) -> torch.Tensor:
    """Loss of the gold reply for one question under the KG embedding prompt."""
    prompt = build_prompt(question, Condition.KG_EMBEDDING, order)
    rendered = llm.render(prompt, thinking=False)
    answer_ids = tokenize_text(llm.tokenizer, target_text(question, settings.max_target_answers))
    target_ids = torch.cat([answer_ids, torch.tensor([[stop_id]], dtype=answer_ids.dtype)], dim=1)
    inputs = llm.soft_inputs(rendered, encoder(prompt.soft_facts), target_ids)
    return soft_prompt_loss(llm.model, inputs)
