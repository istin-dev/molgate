"""Literature evidence from a LOCAL corpus only.

Corpus schema (JSONL, one object per line, or CSV with these columns):

  passage_id  : str, unique identifier for the passage. REQUIRED.
  title       : str, the source's title. REQUIRED.
  doi_or_url  : str, a resolvable identifier. REQUIRED (may be "" but the
                field must exist, and a passage with no identifier is reported).
  year        : int or "", publication year.
  text        : str, the passage text to index. REQUIRED.

Hard rule 5: nothing is downloaded and nothing is invented. If the corpus file
is absent, empty, or no passage clears the minimum score, the channel returns
"no suitable source found".

The query is built from the assay description, task keywords, and compound
synonyms from an optional local synonyms file. The raw SMILES string is never
the sole query term (docs/paper.tex IV.D).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..config import Config

NO_SOURCE = "no suitable source found"
REQUIRED_FIELDS = ("passage_id", "title", "doi_or_url", "year", "text")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")


@dataclass(frozen=True)
class Passage:
    """One corpus record. Provenance fields are never dropped."""

    passage_id: str
    title: str
    doi_or_url: str
    year: Any
    text: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "passage_id": self.passage_id,
            "title": self.title,
            "doi_or_url": self.doi_or_url or "no identifier in corpus",
            "year": self.year if self.year not in (None, "") else "unknown",
        }


@dataclass(frozen=True)
class RetrievedPassage:
    """A passage plus its score and the cutoff it had to clear."""

    passage: Passage
    score: float
    min_score: float

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.passage.as_dict(),
            "score": round(float(self.score), 6),
            "min_score_cutoff": float(self.min_score),
        }


@dataclass
class LiteratureResult:
    """The literature channel's output. Always separate from structural."""

    passages: list[RetrievedPassage]
    query_terms: list[str]
    retriever: str
    corpus_size: int
    min_score: float
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "channel": "literature",
            "retriever": self.retriever,
            "corpus_size": self.corpus_size,
            "query_terms": list(self.query_terms),
            "min_score_cutoff": self.min_score,
            "n_passages": len(self.passages),
            "passages": [p.as_dict() for p in self.passages],
            "message": self.message or ("" if self.passages else NO_SOURCE),
        }


# --- corpus ingestion -----------------------------------------------------

def _coerce_record(raw: dict[str, Any], where: str) -> Passage:
    missing = [f for f in REQUIRED_FIELDS if f not in raw]
    if missing:
        raise ValueError(
            f"Corpus record at {where} is missing field(s) {missing}. "
            f"Required schema: {REQUIRED_FIELDS}. See README."
        )
    pid = str(raw["passage_id"]).strip()
    if not pid:
        raise ValueError(f"Corpus record at {where} has an empty passage_id.")
    text = str(raw["text"] or "").strip()
    if not text:
        raise ValueError(
            f"Corpus record {pid!r} at {where} has empty text; it cannot be indexed."
        )
    return Passage(
        passage_id=pid,
        title=str(raw["title"] or "").strip(),
        doi_or_url=str(raw["doi_or_url"] or "").strip(),
        year=raw["year"],
        text=text,
    )


def load_corpus(path: str | Path) -> tuple[list[Passage], dict[str, Any]]:
    """Read a local JSONL or CSV corpus. A missing file is not an error here.

    Returns (passages, report). The report counts what was read and what was
    skipped, and names passages with no identifier, so coverage gaps are
    visible rather than silent.
    """
    p = Path(path)
    report: dict[str, Any] = {
        "path": str(p),
        "exists": p.is_file(),
        "n_records": 0,
        "n_duplicate_ids_skipped": 0,
        "passages_without_identifier": [],
        "errors": [],
    }
    if not p.is_file():
        report["errors"].append(
            f"corpus file not found at {p}; the literature channel will return "
            f"'{NO_SOURCE}'. Put your own corpus there (it is gitignored)."
        )
        return [], report

    records: list[dict[str, Any]] = []
    if p.suffix.lower() in (".jsonl", ".ndjson"):
        with p.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    report["errors"].append(f"line {lineno}: invalid JSON ({exc.msg})")
                    continue
                records.append(obj)
    elif p.suffix.lower() == ".csv":
        with p.open("r", encoding="utf-8", newline="") as fh:
            records = list(csv.DictReader(fh))
    else:
        raise ValueError(
            f"Corpus must be .jsonl or .csv, got {p.suffix!r} for {p}."
        )

    seen: set[str] = set()
    passages: list[Passage] = []
    for i, raw in enumerate(records):
        try:
            passage = _coerce_record(raw, f"{p.name}:{i + 1}")
        except ValueError as exc:
            report["errors"].append(str(exc))
            continue
        if passage.passage_id in seen:
            report["n_duplicate_ids_skipped"] += 1
            continue
        seen.add(passage.passage_id)
        if not passage.doi_or_url:
            report["passages_without_identifier"].append(passage.passage_id)
        passages.append(passage)

    report["n_records"] = len(passages)
    return passages, report


def load_synonyms(path: str | Path | None) -> dict[str, list[str]]:
    """Optional local synonyms file: {inchikey: [name, ...]}. Absent is fine."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    with p.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError(
            f"Synonyms file {p} must be a JSON object mapping InChIKey -> list of names."
        )
    return {
        str(k): [str(v) for v in (vals if isinstance(vals, list) else [vals])]
        for k, vals in raw.items()
    }


# --- query construction ---------------------------------------------------

def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def build_query(
    *,
    assay_description: str,
    task_keywords: Iterable[str] = (),
    synonyms: Iterable[str] = (),
) -> list[str]:
    """Query terms from assay description + keywords + compound synonyms.

    The SMILES string is deliberately not an input: a SMILES is not a word that
    appears in literature text, and querying by it alone retrieves noise
    (docs/paper.tex IV.D).
    """
    terms: list[str] = []
    for source in (assay_description, " ".join(task_keywords), " ".join(synonyms)):
        terms.extend(tokenize(source))
    if not terms:
        raise ValueError(
            "The literature query is empty. Set an assay description for this "
            "endpoint under retrieval.literature.assay_descriptions."
        )
    # De-duplicate, preserving order, so the recorded query is readable.
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# --- retrievers -----------------------------------------------------------

class LiteratureRetriever:
    """BM25 if `rank_bm25` is installed, otherwise a TF-IDF fallback."""

    def __init__(self, passages: list[Passage], *, retriever: str = "bm25") -> None:
        self.passages = passages
        self.requested = retriever
        self.backend = "none"
        self._bm25 = None
        self._tfidf = None
        self._matrix = None
        self.note = ""

        if not passages:
            self.note = "corpus is empty"
            return

        if retriever == "bm25":
            try:
                from rank_bm25 import BM25Okapi

                self._bm25 = BM25Okapi([tokenize(p.text) for p in passages])
                self.backend = "bm25"
                return
            except ImportError:
                self.note = (
                    "rank_bm25 is not installed; fell back to the scikit-learn "
                    "TF-IDF retriever"
                )
                retriever = "tfidf"
            except Exception as exc:  # noqa: BLE001
                self.note = (
                    f"BM25 index could not be built ({type(exc).__name__}); fell "
                    f"back to TF-IDF"
                )
                retriever = "tfidf"

        if retriever == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer

            self._tfidf = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9][a-z0-9\-]*")
            self._matrix = self._tfidf.fit_transform([p.text for p in passages])
            self.backend = "tfidf"
            return

        raise ValueError(
            f"retrieval.literature.retriever must be 'bm25' or 'tfidf', got "
            f"{self.requested!r}."
        )

    def scores(self, query_terms: list[str]) -> list[float]:
        if self.backend == "bm25" and self._bm25 is not None:
            return [float(s) for s in self._bm25.get_scores(query_terms)]
        if self.backend == "tfidf" and self._tfidf is not None:
            vec = self._tfidf.transform([" ".join(query_terms)])
            sims = (self._matrix @ vec.T).toarray().ravel()  # type: ignore[operator]
            return [float(s) for s in sims]
        return [0.0] * len(self.passages)

    def search(
        self, query_terms: list[str], *, top_k: int, min_score: float
    ) -> LiteratureResult:
        """Top-k passages above `min_score`, or "no suitable source found"."""
        if top_k < 1:
            raise ValueError(
                f"retrieval.literature.top_k must be >= 1, got {top_k}."
            )
        if not self.passages:
            return LiteratureResult(
                passages=[],
                query_terms=query_terms,
                retriever=self.backend,
                corpus_size=0,
                min_score=min_score,
                message=NO_SOURCE,
            )

        scored = self.scores(query_terms)
        ranked = sorted(
            range(len(scored)),
            key=lambda i: (-scored[i], self.passages[i].passage_id),
        )
        hits = [
            RetrievedPassage(self.passages[i], scored[i], min_score)
            for i in ranked[:top_k]
            if scored[i] >= min_score
        ]
        message = ""
        if not hits:
            best = max(scored) if scored else 0.0
            message = (
                f"{NO_SOURCE} (best score {best:.4f} is below the cutoff "
                f"{min_score})"
            )
        return LiteratureResult(
            passages=hits,
            query_terms=query_terms,
            retriever=self.backend,
            corpus_size=len(self.passages),
            min_score=min_score,
            message=message or self.note,
        )


def retrieve_literature(
    cfg: Config,
    endpoint: str,
    *,
    inchikey: str = "",
    retriever: LiteratureRetriever | None = None,
    synonyms: dict[str, list[str]] | None = None,
) -> LiteratureResult:
    """Convenience wrapper: build the query from config and search the corpus."""
    node = "retrieval.literature"
    if not bool(cfg.get(f"{node}.enabled", True)):
        return LiteratureResult(
            passages=[],
            query_terms=[],
            retriever="disabled",
            corpus_size=0,
            min_score=float(cfg.get(f"{node}.min_score", 0.0)),
            message="literature channel disabled in config",
        )

    descriptions = cfg.get(f"{node}.assay_descriptions", {}) or {}
    description = str(descriptions.get(endpoint, "")).strip()
    if not description:
        return LiteratureResult(
            passages=[],
            query_terms=[],
            retriever="none",
            corpus_size=0,
            min_score=float(cfg.get(f"{node}.min_score", 0.0)),
            message=(
                f"{NO_SOURCE} (no assay description configured for endpoint "
                f"{endpoint!r} under {node}.assay_descriptions)"
            ),
        )

    if synonyms is None:
        synonyms = load_synonyms(cfg.get(f"{node}.synonyms_path", None))
    terms = build_query(
        assay_description=description,
        task_keywords=cfg.get(f"{node}.task_keywords", []) or [],
        synonyms=synonyms.get(inchikey, []) if inchikey else [],
    )

    if retriever is None:
        passages, _ = load_corpus(cfg.get(f"{node}.corpus_path"))
        retriever = LiteratureRetriever(
            passages, retriever=str(cfg.get(f"{node}.retriever", "bm25"))
        )

    return retriever.search(
        terms,
        top_k=int(cfg.get(f"{node}.top_k", 3)),
        min_score=float(cfg.get(f"{node}.min_score", 0.0)),
    )
