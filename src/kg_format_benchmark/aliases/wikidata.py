"""Look up other names (labels and aliases) of answer entities on Wikidata."""

import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import requests

API_URL = "https://www.wikidata.org/w/api.php"
USER_AGENT = "kg-format-benchmark/0.1 (academic research script)"  # generic client name, no personal details
LANGUAGE = "en"
SEARCH_LIMIT = 7
ENTITIES_PER_REQUEST = 50  # wbgetentities maximum
PAUSE_SECONDS = 0.5  # between requests, to stay well below Wikidata's rate limits
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 8  # per request, for rate limiting (429) and server errors (5xx)
BACKOFF_SECONDS = 5.0  # first wait when the server gives no Retry-After; doubled on every retry
MAX_BACKOFF_SECONDS = 120.0
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
PROGRESS_EVERY = 25  # answers looked up between two progress lines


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
        # requests.Session always carries "python-requests/x.y", which Wikimedia answers with 403, so a
        # setdefault() would never apply; only a caller-provided session keeps its own User-Agent.
        if session is None:
            self.session.headers["User-Agent"] = USER_AGENT
        self.pause_seconds = pause_seconds

    def get(self, **parameters: str | int) -> dict[str, Any]:
        """One API call, retried on rate limiting and server errors; raises on other HTTP errors."""
        response = self._request(parameters)
        for attempt in range(MAX_ATTEMPTS - 1):
            if response.status_code not in RETRY_STATUSES:
                break
            wait = _retry_after(response) or min(BACKOFF_SECONDS * 2**attempt, MAX_BACKOFF_SECONDS)
            print(f"Wikidata answered {response.status_code}; waiting {wait:.0f} s before retrying")
            time.sleep(wait)
            response = self._request(parameters)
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

    def _request(self, parameters: Mapping[str, str | int]) -> requests.Response:
        """Send one API request, without retries or pause."""
        return self.session.get(API_URL, params={"format": "json", **parameters}, timeout=TIMEOUT_SECONDS)


def fetch_aliases(
    answers: Iterable[str],
    client: WikidataClient | None = None,
    known_qids: Mapping[str, str | None] | None = None,
    on_lookup: Callable[[str, str | None], None] | None = None,
    label: str = "answers",
) -> dict[str, AliasEntry]:
    """Match every answer name to a Wikidata item and collect that item's other English names.

    The answer's own name is not repeated among its aliases. Answers without an exact label match get
    `AliasEntry(None, ())`. `known_qids` holds matches from an earlier, interrupted call, which are not
    looked up again; `on_lookup` is called after every new match so the caller can save it. Progress is
    printed every `PROGRESS_EVERY` lookups, prefixed with `label`.
    """
    client = client or WikidataClient()
    unique_answers = sorted(set(answers))
    qids = {answer: known_qids[answer] for answer in unique_answers if known_qids and answer in known_qids}
    todo = [answer for answer in unique_answers if answer not in qids]
    print(f"{label}: {len(unique_answers)} answers, {len(qids)} already looked up, {len(todo)} to look up on Wikidata")
    for position, answer in enumerate(todo, start=1):
        qids[answer] = client.exact_label_match(answer)
        if on_lookup:
            on_lookup(answer, qids[answer])
        if position % PROGRESS_EVERY == 0 or position == len(todo):
            matched = sum(qid is not None for qid in qids.values())
            print(f"{label}: {len(qids)}/{len(unique_answers)} answers looked up ({matched} matched)")
    found = sorted({qid for qid in qids.values() if qid})
    print(f"{label}: fetching names of {len(found)} Wikidata items")
    names = client.names(found)
    return {
        answer: AliasEntry(qid, tuple(name for name in names.get(qid, ()) if name != answer) if qid else ())
        for answer, qid in qids.items()
    }


def _retry_after(response: requests.Response) -> float | None:
    """The wait in seconds the server asks for in its Retry-After header, if it gives a number."""
    value = response.headers.get("Retry-After", "")
    try:
        return min(float(value), MAX_BACKOFF_SECONDS)
    except ValueError:
        return None


def _batches(items: Sequence[str], size: int) -> Iterator[Sequence[str]]:
    """Consecutive chunks of at most `size` items."""
    for start in range(0, len(items), size):
        yield items[start : start + size]
