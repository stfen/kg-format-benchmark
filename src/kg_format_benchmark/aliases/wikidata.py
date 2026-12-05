"""Look up other names (labels and aliases) of answer entities on Wikidata."""

import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import requests

API_URL = "https://www.wikidata.org/w/api.php"
USER_AGENT = "kg-format-benchmark/0.1 (academic research script)"  # generic client name, no personal details
LANGUAGE = "en"
SEARCH_LIMIT = 7
ENTITIES_PER_REQUEST = 50  # wbgetentities maximum
PAUSE_SECONDS = 0.2  # between requests, to stay well below Wikidata's rate limits
TIMEOUT_SECONDS = 30


@dataclass(frozen=True)
class AliasEntry:
    """The Wikidata item matched to one answer name and that item's other English names."""

    qid: str | None
    aliases: tuple[str, ...]


class WikidataClient:
    """A small, polite Wikidata API client: one session, a pause between requests."""

    def __init__(self, session: requests.Session | None = None, pause_seconds: float = PAUSE_SECONDS):
        """Use `session` (a new one with a generic User-Agent by default)."""
        self.session = session or requests.Session()
        self.session.headers.setdefault("User-Agent", USER_AGENT)
        self.pause_seconds = pause_seconds

    def get(self, **parameters: str | int) -> dict[str, Any]:
        """One API call; raises on HTTP errors."""
        response = self.session.get(API_URL, params={"format": "json", **parameters}, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        time.sleep(self.pause_seconds)
        return response.json()

    def exact_label_match(self, name: str) -> str | None:
        """The id of the best-ranked item whose English label is exactly `name` (case-insensitive), if any.

        Matches through an alias are skipped: an answer named by an alias of a different item would
        borrow that item's names. Ambiguous labels take Wikidata's top-ranked item.
        """
        results = self.get(action="wbsearchentities", search=name, language=LANGUAGE, type="item", limit=SEARCH_LIMIT)
        for result in results.get("search", []):
            match = result.get("match", {})
            if match.get("type") == "label" and match.get("text", "").casefold() == name.casefold():
                return result["id"]
        return None

    def names(self, qids: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """Every item's English label and aliases, label first."""
        names: dict[str, tuple[str, ...]] = {}
        for batch in _batches(qids, ENTITIES_PER_REQUEST):
            data = self.get(action="wbgetentities", ids="|".join(batch), props="labels|aliases", languages=LANGUAGE)
            for qid, entity in data.get("entities", {}).items():
                label = entity.get("labels", {}).get(LANGUAGE, {}).get("value")
                aliases = [alias["value"] for alias in entity.get("aliases", {}).get(LANGUAGE, [])]
                names[qid] = tuple(dict.fromkeys([*([label] if label else []), *aliases]))
        return names


def fetch_aliases(answers: Iterable[str], client: WikidataClient | None = None) -> dict[str, AliasEntry]:
    """Match every answer name to a Wikidata item and collect that item's other English names.

    The answer's own name is not repeated among its aliases. Answers without an exact label match get
    `AliasEntry(None, ())`.
    """
    client = client or WikidataClient()
    unique_answers = sorted(set(answers))
    qids = {answer: client.exact_label_match(answer) for answer in unique_answers}
    names = client.names(sorted({qid for qid in qids.values() if qid}))
    return {
        answer: AliasEntry(qid, tuple(name for name in names.get(qid, ()) if name != answer) if qid else ())
        for answer, qid in qids.items()
    }


def _batches(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    """Consecutive chunks of at most `size` items."""
    for start in range(0, len(items), size):
        yield items[start : start + size]
