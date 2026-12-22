"""Noise audit: how much of each subgraph and prompt the distractors make up, and how noisy the benchmarks' own contexts are.

Everything is computed from the committed slices and the raw benchmark files with fixed seeds, so
`kgfb noise-audit` writes the same tables every time.
"""

import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

from kg_format_benchmark.benchmarks import DEFAULT_BENCHMARKS, BenchmarkName
from kg_format_benchmark.benchmarks.build import slice_path
from kg_format_benchmark.benchmarks.jsonl import read_jsonl, read_slice
from kg_format_benchmark.benchmarks.sources.chronoqg import SPLITS, slice_question_id, support_facts
from kg_format_benchmark.benchmarks.sources.hiddenpathqa import is_clean_triple, parse_path, read_graphs
from kg_format_benchmark.llm.huggingface import CHAT_TEMPLATE_DATE, chat_messages
from kg_format_benchmark.models.conditions import Condition
from kg_format_benchmark.models.formats.verbalization import RelationTemplates, read_templates, verbalization_path
from kg_format_benchmark.models.ordering import TripleOrder
from kg_format_benchmark.models.questions import Question
from kg_format_benchmark.models.types import Triple
from kg_format_benchmark.models.variants import (
    FILL_TO_40,
    Ablation,
    Variant,
    distractor_count,
    entities_of,
    materialize,
    name_forms,
    names_any,
    touches,
)
from kg_format_benchmark.prompts import Prompt, build_prompt

SEEDS = (0, 1, 2)  # the subgraph seeds of D4
RATIO_LEVELS = ("r0", "r0.5", "r1", "r2", "r4", "r8")  # the noise experiment of D5
EVIDENCE_ONLY = "r0"
ORDER = TripleOrder.GROUPED_BY_SUBJECT  # the order of the noise and ablation configs (D16)
FORMAT_CONDITIONS = tuple(condition for condition in Condition if condition is not Condition.NO_KG)
REFERENCE_TOKENIZER = "Qwen/Qwen3.5-0.8B"
ALL_HOPS = "all"
BEGIN_MARKER = "<!-- noise-audit:begin -->"
END_MARKER = "<!-- noise-audit:end -->"
GENERATED_BLOCK = re.compile(f"{re.escape(BEGIN_MARKER)}.*?{re.escape(END_MARKER)}", re.DOTALL)
HPQA_PREFIX = "hpqa-"
ROOT_STEP = "root"  # ChronoQG's first search step: every candidate fact, before any constraint filters them

type CountTokens = Callable[[Prompt], int]


@dataclass(frozen=True)
class DistractorProfile:
    """The distractors of one question variant: how many, and how they relate to the evidence and the question."""

    benchmark: str
    question_id: str
    hops: int
    seed: int
    noise: str
    evidence: int
    requested: int  # distractors the noise level asks for
    distractors: int  # distractors shown: fewer than requested when the pool is too small (D15)
    nearby: int  # touch an evidence entity
    naming_answer: int  # head or tail is a gold answer
    naming_topic: int  # head or tail is a topic entity
    shared_relation: int  # relation also used by an evidence triple

    @property
    def noise_share(self) -> float:
        """Distractors as a share of the shown triples, |D| / |S|."""
        return self.distractors / (self.evidence + self.distractors)


@dataclass(frozen=True)
class TokenProfile:
    """Prompt tokens of one question variant in one format, with all its triples and with its evidence only."""

    benchmark: str
    question_id: str
    seed: int
    condition: str
    distractors: int
    prompt_tokens: int
    evidence_only_tokens: int

    @property
    def noise_tokens(self) -> int:
        """Tokens the distractors add to the prompt."""
        return self.prompt_tokens - self.evidence_only_tokens


@dataclass(frozen=True)
class NativeContext:
    """The context a benchmark ships for a question, measured against the triples needed to answer it."""

    benchmark: str
    question_id: str
    hops: int
    triples: int  # unique triples in the shipped context
    needed: int  # of them, the ones needed to answer
    usable: int  # left after the slice builder's cleaning filter (HiddenPathQA); otherwise all of them
    naming_answer: int  # triples that are not needed but name a gold answer

    @property
    def noise_share(self) -> float:
        """Triples not needed as a share of the context."""
        return 1 - self.needed / self.triples

    @property
    def usable_noise_share(self) -> float:
        """Triples not needed as a share of the context left after cleaning."""
        return 1 - self.needed / self.usable


def profile_distractors(benchmark: str, question: Question, variant: Variant) -> DistractorProfile:
    """Count the distractors of a variant, and those that are nearby, name an answer or topic entity, or reuse a relation."""
    evidence = set(question.evidence)
    distractors = [triple for triple in materialize(question, variant) if triple not in evidence]
    entities = entities_of(question.evidence)
    relations = {triple.relation for triple in question.evidence}
    answers = name_forms(question.answer_names)
    topics = name_forms(question.q_entities)
    return DistractorProfile(
        benchmark=benchmark,
        question_id=question.id,
        hops=hop_count(question),
        seed=variant.seed,
        noise=variant.noise,
        evidence=len(question.evidence),
        requested=distractor_count(variant.noise, len(question.evidence)),
        distractors=len(distractors),
        nearby=sum(touches(triple, entities) for triple in distractors),
        naming_answer=sum(names_any(triple, answers) for triple in distractors),
        naming_topic=sum(names_any(triple, topics) for triple in distractors),
        shared_relation=sum(triple.relation in relations for triple in distractors),
    )


def profile_tokens(
    benchmark: str, question: Question, seed: int, count_tokens: CountTokens, templates: RelationTemplates | None = None
) -> list[TokenProfile]:
    """Prompt tokens of the `fill_to_40` variant and of its evidence alone (`r0`), per format.

    Without the benchmark's relation `templates`, `natural_language` is left out.
    """
    shown = materialize(question, Variant(seed, FILL_TO_40, Ablation.NONE))
    evidence_only = materialize(question, Variant(seed, EVIDENCE_ONLY, Ablation.NONE))
    conditions = [condition for condition in FORMAT_CONDITIONS if templates or condition is not Condition.NATURAL_LANGUAGE]
    return [
        TokenProfile(
            benchmark=benchmark,
            question_id=question.id,
            seed=seed,
            condition=condition,
            distractors=len(shown) - len(evidence_only),
            prompt_tokens=count_tokens(build_prompt(question, condition, ORDER, shown, seed, templates)),
            evidence_only_tokens=count_tokens(build_prompt(question, condition, ORDER, evidence_only, seed, templates)),
        )
        for condition in conditions
    ]


def hop_count(question: Question) -> int:
    """The question's hop count as its benchmark gives it (`num_hops`)."""
    return int(question.meta["num_hops"])


def hiddenpathqa_context(question: Question, graph: Mapping[str, Any]) -> NativeContext:
    """HiddenPathQA ships every candidate path of a question; the gold path (the evidence) is the part needed."""
    evidence = set(question.evidence)
    shipped = {triple for path in graph["candidate_paths"] for triple in parse_path(path)} | evidence
    return NativeContext(
        benchmark=BenchmarkName.HIDDEN_PATH_QA,
        question_id=question.id,
        hops=hop_count(question),
        triples=len(shipped),
        needed=len(evidence),
        usable=len({triple for triple in shipped if is_clean_triple(triple)} | evidence),
        naming_answer=_count_naming(shipped - evidence, question.answer_names),
    )


def chronoqg_context(question: Question, row: Mapping[str, Any]) -> NativeContext:
    """ChronoQG ships a support subgraph (the evidence); the facts its filter and expansion steps use are the part needed.

    The other facts are candidates the temporal constraints rule out, so they are noise inside the evidence.
    Counting every fact a non-root step uses may include a few candidates a later step drops, so the
    needed count is an upper bound and the noise share a lower bound.
    """
    step_fact_ids = {
        fact_id for step in row["space_search_process"] if step["operation"] != ROOT_STEP for fact_id in step["support_fids"]
    }
    needed = set(support_facts({**row, "subgraph": [fact for fact in row["subgraph"] if fact["fid"] in step_fact_ids]}))
    shipped = set(support_facts(row))
    return NativeContext(
        benchmark=BenchmarkName.CHRONOQG,
        question_id=question.id,
        hops=hop_count(question),
        triples=len(shipped),
        needed=len(needed),
        usable=len(shipped),
        naming_answer=_count_naming(shipped - needed, question.answer_names),
    )


def _count_naming(triples: Iterable[Triple], names: Iterable[str]) -> int:
    """How many triples have one of the names as head or tail (compared as the scorer normalizes them)."""
    forms = name_forms(names)
    return sum(names_any(triple, forms) for triple in triples)


def load_slices(data_dir: Path) -> dict[str, list[Question]]:
    """The committed slices of the open-answer benchmarks, by benchmark name."""
    return {name: list(read_slice(slice_path(data_dir, name))) for name in DEFAULT_BENCHMARKS}


def native_contexts(raw_dir: Path, slices: Mapping[str, Sequence[Question]]) -> list[NativeContext]:
    """The shipped context of every HiddenPathQA and ChronoQG question of the slices (BioStrat-QA ships none)."""
    contexts: list[NativeContext] = []
    if questions := slices.get(BenchmarkName.HIDDEN_PATH_QA):
        graph_ids = {int(question.id.removeprefix(HPQA_PREFIX)): question for question in questions}
        graphs = read_graphs(raw_dir / "hiddenpathqa/question_graphs.jsonl", graph_ids)
        contexts += [hiddenpathqa_context(question, graphs[graph_id]) for graph_id, question in graph_ids.items()]
    if questions := slices.get(BenchmarkName.CHRONOQG):
        rows = _chronoqg_rows(raw_dir)
        contexts += [chronoqg_context(question, rows[question.id]) for question in questions]
    return contexts


def _chronoqg_rows(raw_dir: Path) -> dict[str, dict[str, Any]]:
    """Every ChronoQG record of every split, by its slice question id."""
    return {
        slice_question_id(split, row): row
        for split, file_name in SPLITS.items()
        for row in read_jsonl(raw_dir / f"chronoqg/{file_name}.jsonl")
    }


def distractor_profiles(slices: Mapping[str, Sequence[Question]]) -> list[DistractorProfile]:
    """Profiles of every question at every D5 noise level and subgraph seed."""
    return [
        profile_distractors(benchmark, question, Variant(seed, noise, Ablation.NONE))
        for benchmark, questions in slices.items()
        for question in questions
        for seed in SEEDS
        for noise in (FILL_TO_40, *RATIO_LEVELS)
    ]


def token_profiles(
    slices: Mapping[str, Sequence[Question]],
    count_tokens: CountTokens,
    templates: Mapping[str, RelationTemplates] | None = None,
) -> list[TokenProfile]:
    """Token profiles of every question's `fill_to_40` variant, per subgraph seed and format (`templates` by benchmark)."""
    return [
        profile
        for benchmark, questions in slices.items()
        for question in questions
        for seed in SEEDS
        for profile in profile_tokens(benchmark, question, seed, count_tokens, (templates or {}).get(benchmark))
    ]


def size_table(profiles: Iterable[DistractorProfile]) -> pd.DataFrame:
    """Per benchmark and hop count at `fill_to_40`: evidence, distractors and the noise share."""
    rows = []
    for benchmark, hops, group in _by_hops(_frame(profiles, noise=FILL_TO_40)):
        rows.append(
            {
                "benchmark": benchmark,
                "hops": hops,
                "questions": group["question_id"].nunique(),
                "mean \\|E\\|": _number(group["evidence"].mean()),
                "\\|E\\| range": f"{group['evidence'].min()}-{group['evidence'].max()}",
                "mean \\|D\\|": _number(group["distractors"].mean()),
                "mean \\|D\\|/\\|S\\|": _percent(group["noise_share"].mean()),
                "median \\|D\\|/\\|E\\|": _number(group["ratio"].median()),
            }
        )
    return pd.DataFrame(rows)


def composition_table(profiles: Iterable[DistractorProfile]) -> pd.DataFrame:
    """Per benchmark and hop count at `fill_to_40`: what the distractors are, as shares of all distractors or variants."""
    rows = []
    for benchmark, hops, group in _by_hops(_frame(profiles, noise=FILL_TO_40)):
        distractors = group["distractors"].sum()
        rows.append(
            {
                "benchmark": benchmark,
                "hops": hops,
                "nearby": _percent(group["nearby"].sum() / distractors),
                "fallback": _percent(1 - group["nearby"].sum() / distractors),
                "name an answer": _percent(group["naming_answer"].sum() / distractors),
                "variants (answer)": _percent((group["naming_answer"] > 0).mean()),
                "name a topic entity": _percent(group["naming_topic"].sum() / distractors),
                "variants (topic)": _percent((group["naming_topic"] > 0).mean()),
                "relation in evidence": _percent(group["shared_relation"].sum() / distractors),
            }
        )
    return pd.DataFrame(rows)


def level_table(profiles: Iterable[DistractorProfile]) -> pd.DataFrame:
    """Per benchmark: the mean noise share |D|/|S| at every D5 level, and the questions whose pool falls short of r8."""
    frame = _frame(profiles)
    rows = []
    for benchmark, group in frame.groupby("benchmark", sort=False):
        shares = group.groupby("noise")["noise_share"].mean()
        short = group[(group["noise"] == RATIO_LEVELS[-1]) & (group["distractors"] < group["requested"])]
        rows.append(
            {
                "benchmark": benchmark,
                **{level: _percent(shares[level]) for level in (*RATIO_LEVELS, FILL_TO_40)},
                f"short at {RATIO_LEVELS[-1]}": short["question_id"].nunique(),
            }
        )
    return pd.DataFrame(rows)


def token_table(profiles: Iterable[TokenProfile]) -> pd.DataFrame:
    """Per benchmark and format at `fill_to_40`: prompt tokens with and without distractors, and the noise token share."""
    frame = pd.DataFrame([{**asdict(profile), "noise_tokens": profile.noise_tokens} for profile in profiles])
    frame["noise_token_share"] = frame["noise_tokens"] / frame["prompt_tokens"]
    rows = []
    for (benchmark, condition), group in frame.groupby(["benchmark", "condition"], sort=False):
        rows.append(
            {
                "benchmark": benchmark,
                "format": condition,
                "mean prompt tokens": _number(group["prompt_tokens"].mean()),
                "evidence only": _number(group["evidence_only_tokens"].mean()),
                "noise tokens": _number(group["noise_tokens"].mean()),
                "noise token share": _percent(group["noise_token_share"].mean()),
                "tokens per distractor": _number(group["noise_tokens"].sum() / group["distractors"].sum()),
            }
        )
    return pd.DataFrame(rows)


def hiddenpathqa_table(contexts: Iterable[NativeContext]) -> pd.DataFrame:
    """Per hop count: size of the shipped candidate-path context and how much of it is noise, before and after cleaning."""
    frame = _native_frame(contexts, BenchmarkName.HIDDEN_PATH_QA)
    rows = []
    for _, hops, group in _by_hops(frame):
        rows.append(
            {
                "hops": hops,
                "questions": len(group),
                "median triples": _number(group["triples"].median()),
                "triples range": f"{group['triples'].min()}-{group['triples'].max()}",
                "mean needed": _number(group["needed"].mean()),
                "mean noise share": _percent(group["noise_share"].mean()),
                "after cleaning": _percent(group["usable_noise_share"].mean()),
                "median naming an answer": _number(group["naming_answer"].median()),
            }
        )
    return pd.DataFrame(rows)


def chronoqg_table(contexts: Iterable[NativeContext], profiles: Iterable[DistractorProfile]) -> pd.DataFrame:
    """Per hop count: the ruled-out candidates inside ChronoQG's evidence, and the noise share counting them at `fill_to_40`."""
    frame = _native_frame(contexts, BenchmarkName.CHRONOQG)
    shown = _frame(profiles, noise=FILL_TO_40).groupby("question_id")["distractors"].mean()
    frame["effective_share"] = (frame["triples"] - frame["needed"] + frame["question_id"].map(shown)) / (
        frame["triples"] + frame["question_id"].map(shown)
    )
    rows = []
    for _, hops, group in _by_hops(frame):
        rows.append(
            {
                "hops": hops,
                "questions": len(group),
                "mean \\|E\\|": _number(group["triples"].mean()),
                "mean needed": _number(group["needed"].mean()),
                "noise inside E": _percent(group["noise_share"].mean()),
                "candidates naming the answer": _number(group["naming_answer"].mean()),
                "noise share at fill_to_40, counting it": _percent(group["effective_share"].mean()),
            }
        )
    return pd.DataFrame(rows)


def _frame(profiles: Iterable[DistractorProfile], noise: str | None = None) -> pd.DataFrame:
    """Distractor profiles as a table with the noise share and |D|/|E|, optionally of one noise level only."""
    frame = pd.DataFrame(
        [{**asdict(profile), "noise_share": profile.noise_share} for profile in profiles if noise in (None, profile.noise)]
    )
    frame["ratio"] = frame["distractors"] / frame["evidence"]
    return frame


def _native_frame(contexts: Iterable[NativeContext], benchmark: str) -> pd.DataFrame:
    """One benchmark's native contexts as a table, with their noise shares."""
    return pd.DataFrame(
        [
            {**asdict(context), "noise_share": context.noise_share, "usable_noise_share": context.usable_noise_share}
            for context in contexts
            if context.benchmark == benchmark
        ]
    )


def _by_hops(frame: pd.DataFrame) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """The rows of each benchmark (in order of appearance) per hop count, then all of them together."""
    for benchmark, rows in frame.groupby("benchmark", sort=False):
        for hops, hop_rows in rows.groupby("hops"):
            yield str(benchmark), str(hops), hop_rows
        yield str(benchmark), ALL_HOPS, rows


def _number(value: float) -> str:
    """A count or mean with one decimal."""
    return f"{value:.1f}"


def _percent(share: float) -> str:
    """A share as a percentage with one decimal."""
    return f"{100 * share:.1f}%"


def markdown_table(frame: pd.DataFrame) -> str:
    """A table as Markdown, every cell as text."""
    header = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
        *("| " + " | ".join(str(cell) for cell in row) + " |" for row in frame.itertuples(index=False)),
    ]
    return "\n".join(lines)


def audit_markdown(
    profiles: Sequence[DistractorProfile], tokens: Sequence[TokenProfile], contexts: Sequence[NativeContext], tokenizer: str
) -> str:
    """The generated part of `docs/noise-audit.md`: every table, each under a heading."""
    sections = [
        ("Size and noise share at `fill_to_40`", size_table(profiles)),
        ("What the distractors are at `fill_to_40`", composition_table(profiles)),
        ("Noise share at the D5 levels", level_table(profiles)),
        (f"Noise in the prompt at `fill_to_40` (tokenizer `{tokenizer}`)", token_table(tokens)),
        ("HiddenPathQA: the shipped candidate paths", hiddenpathqa_table(contexts)),
        ("ChronoQG: ruled-out candidates inside the evidence", chronoqg_table(contexts, profiles)),
    ]
    return "\n\n".join(f"### {title}\n\n{markdown_table(table)}" for title, table in sections)


def has_generated_block(document: str) -> bool:
    """Whether the document has a begin marker followed by an end marker."""
    return GENERATED_BLOCK.search(document) is not None


def replace_generated_block(document: str, block: str) -> str:
    """The document with the text between the begin and end markers replaced by `block`."""
    if not has_generated_block(document):
        raise ValueError(f"the document has no {BEGIN_MARKER} … {END_MARKER} block")
    return GENERATED_BLOCK.sub(lambda _: f"{BEGIN_MARKER}\n\n{block}\n\n{END_MARKER}", document, count=1)


def reference_token_counter(model_name: str = REFERENCE_TOKENIZER) -> CountTokens:
    """Count a prompt's tokens the way a run does with this model, thinking off: chat template applied, then tokenized."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def count_tokens(prompt: Prompt) -> int:
        """Tokens of the templated prompt."""
        text = tokenizer.apply_chat_template(
            chat_messages(prompt, system_role=True),
            add_generation_prompt=True,
            tokenize=False,
            date_string=CHAT_TEMPLATE_DATE,
            enable_thinking=False,
        )
        return len(tokenizer(str(text), add_special_tokens=False)["input_ids"])

    return count_tokens


def run_audit(data_dir: Path, count_tokens: CountTokens, tokenizer: str) -> str:
    """Measure the committed slices, templates and raw benchmark files under `data_dir`; return the generated Markdown."""
    slices = load_slices(data_dir)
    templates = {name: read_templates(verbalization_path(data_dir / "verbalization", name)) for name in slices}
    return audit_markdown(
        distractor_profiles(slices),
        token_profiles(slices, count_tokens, templates),
        native_contexts(data_dir / "raw", slices),
        tokenizer,
    )
