"""LatamQA-Cine: Spanish multiple-choice questions on Latin American cinema over a KGGen graph (arXiv 2609.18317)."""

import json
import random
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from kg_format_benchmark.benchmarks.sources.base import Benchmark, BenchmarkName
from kg_format_benchmark.models.questions import MultipleChoiceQuestion, QuestionKind
from kg_format_benchmark.models.types import Triple

GITHUB_URL = "https://raw.githubusercontent.com/Payblito/KG_RAG-vs-Textual_RAG_LATAM_MCQ/main/DATA/SUBSETS_ES"
MAX_ARTICLE_TRIPLES = 60
OPTION_LETTERS = "ABCD"
CUE_WORD = re.compile(r"\w{4,}")


class LatamQACine(Benchmark):
    """Questions from the `cine` category, 4-option multiple choice with shuffled options.

    The subgraph is every triple extracted from the question's source article (no distractors),
    capped by word overlap with the question and all four options so the cap does not favour the answer.
    """

    name = BenchmarkName.LATAMQA_CINE
    files = {
        "latamqa/cine_articles.csv": f"{GITHUB_URL}/ARTICLES_SUBSETS_ES/cine_articles_es_disjoint.csv",
        "latamqa/cine_provenance.json": f"{GITHUB_URL}/GRAPHS/cine/provenance/cine_clustered_provenance.json",
    }
    released = date(2026, 9, 1)  # arXiv 2609.18317
    question_kind = QuestionKind.MULTIPLE_CHOICE

    def build_slice(self, raw_dir: Path, num_questions: int, seed: int) -> list[MultipleChoiceQuestion]:
        """Take shuffled articles in order and keep the first `num_questions` that have extracted triples."""
        articles = pd.read_csv(raw_dir / "latamqa/cine_articles.csv").sample(frac=1, random_state=seed)
        triples_by_article = _triples_by_article(raw_dir / "latamqa/cine_provenance.json")
        rng = random.Random(seed)
        questions: list[MultipleChoiceQuestion] = []
        for article in articles.itertuples():
            triples = list(dict.fromkeys(triples_by_article.get(article.article_id, [])))
            if not triples:
                continue
            questions.append(_question(article, triples, rng))
            if len(questions) == num_questions:
                break
        return questions


def clean_text(value: Any) -> str:
    """Remove double quotes and collapse whitespace in an extracted subject/predicate/object."""
    return re.sub(r"\s+", " ", str(value).replace('"', "")).strip()


def cue_words(text: str) -> set[str]:
    """Lowercased words of at least 4 characters, used to rank triples by overlap with the question."""
    return set(CUE_WORD.findall(text.lower()))


def _triples_by_article(path: Path) -> dict[Any, list[Triple]]:
    """Map each article id to the cleaned triples extracted from it; triples with an empty part are dropped."""
    triples_by_article: defaultdict[Any, list[Triple]] = defaultdict(list)
    for item in json.loads(path.read_text(encoding="utf-8")):
        triple = Triple(clean_text(item["subject"]), clean_text(item["predicate"]), clean_text(item["object"]))
        if all(triple):
            for article_id in item["articles"]:
                triples_by_article[article_id].append(triple)
    return triples_by_article


def _question(article: Any, triples: list[Triple], rng: random.Random) -> MultipleChoiceQuestion:
    """Turn one article row into a question: cap and shuffle its triples, then shuffle the options."""
    choices = [article.answer, article.distractor1, article.distractor2, article.distractor3]  # correct one first
    if len(triples) > MAX_ARTICLE_TRIPLES:
        cue = cue_words(" ".join(map(str, [article.question, *choices])))
        triples = sorted(triples, key=lambda triple: -len(cue_words(" ".join(triple[:3])) & cue))[:MAX_ARTICLE_TRIPLES]
    rng.shuffle(triples)
    order = rng.sample(range(len(choices)), len(choices))  # order[position] = index into `choices`
    return MultipleChoiceQuestion(
        id=f"latamqa-cine-{article.article_id}",
        text=article.question,
        q_entities=(article.title.replace("_", " "),),
        subgraph=tuple(triples),
        options={OPTION_LETTERS[position]: str(choices[source]) for position, source in enumerate(order)},
        answer=OPTION_LETTERS[order.index(0)],
    )
