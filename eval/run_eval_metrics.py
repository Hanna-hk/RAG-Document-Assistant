"""End-to-end RAG evaluation harness for retrieval, generation, and refusal metrics.

Runs the labeled questions in `eval/dataset.json` against the configured
`RagService`, prints a summary, and writes detailed results to `eval/results.json`.

Run from the project root:
    python -m eval.run_eval_metrics
"""

import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from embedders import SentenceTransformerEmbedder
from llm import create_llm_client
from rag import RagService
from stores import SupabaseVectorStore

load_dotenv()

BASE_DIR = Path(__file__).parent
DATASET_PATH = BASE_DIR / "dataset.json"
RESULTS_PATH = BASE_DIR / "results.json"
SOURCE_FILTER = "library_guide.pdf"

REFUSAL_MARKERS = (
    "no information",
    "does not mention",
    "doesn't mention",
    "not mentioned",
    "not provided",
    "not in the context",
    "cannot answer",
)


def mean(values: list[float]) -> float:
    """Compute the rounded arithmetic mean of `values`, or `0.0` if empty.

    Args:
        values: Numeric scores to average.

    Returns:
        Mean rounded to 3 decimal places.
    """
    return round(sum(values) / len(values), 3) if values else 0.0


def contains_term(text: str, term: str) -> bool:
    """Check whether `term` appears as a standalone term in `text` (case-insensitive).

    Prevents partial numeric or word collisions (for example, `"10"` will not
    match `"10:00"` or `"0.10"`).

    Args:
        text: Text to search within.
        term: Expected word, phrase, or number.

    Returns:
        `True` if a standalone match is found, otherwise `False`.
    """
    pattern = rf"(?<![\w.:]){re.escape(term)}(?!\w|[.:]\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def compute_fact_recall(answer: str, expected_facts: list) -> float:
    """Compute the fraction of expected facts present in `answer`.

    Each entry in `expected_facts` may be a string or a list of acceptable
    variants; a fact counts as matched if any variant appears.

    Args:
        answer: Model-generated answer text.
        expected_facts: Expected facts or lists of equivalent variants.

    Returns:
        Recall score in `[0.0, 1.0]`. Returns `1.0` when `expected_facts` is empty.
    """
    if not expected_facts:
        return 1.0
    matched = sum(
        any(contains_term(answer, v) for v in (fact if isinstance(fact, list) else [fact]))
        for fact in expected_facts
    )
    return matched / len(expected_facts)


def page_of(source: dict):
    """Extract a page number from a flat or nested source dictionary.

    Supports both `{"page": N}` and `{"metadata": {"page": N}}`.

    Args:
        source: Source record returned by `RagService.answer()`.

    Returns:
        The page number if present, otherwise `None`.
    """
    return source.get("page") if source.get("page") is not None else (source.get("metadata") or {}).get("page")


def is_refusal(answer: str, sources: list) -> bool:
    """Determine whether the pipeline refused to answer an unanswerable query.

    Args:
        answer: Model-generated answer text.
        sources: Retrieved source records for the query.

    Returns:
        `True` if no sources were returned or a refusal marker appears in `answer`.
    """
    lower = answer.lower()
    return not sources or any(marker in lower for marker in REFUSAL_MARKERS)


def main() -> None:
    """Run evaluation over `dataset.json` and write `results.json`.

    Measures `retrieval_hit_at_5` and `avg_fact_recall` on answerable cases,
    and `negative_refusal_rate` on unanswerable cases. Reads `TOP_K` and
    `SIMILARITY_THRESHOLD` from the environment.
    """
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder()
    store = SupabaseVectorStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    llm = create_llm_client()

    config = {
        "top_k": int(os.getenv("TOP_K", "5")),
        "threshold": float(os.getenv("SIMILARITY_THRESHOLD", "0.3")),
    }
    rag = RagService(embedder=embedder, store=store, llm=llm, **config)

    hits, fact_recalls, refusals, details = [], [], [], []

    for item in dataset:
        answer, sources = rag.answer(item["question"], source=SOURCE_FILTER)

        if not item["answerable"]:
            refused = is_refusal(answer, sources)
            refusals.append(float(refused))
            details.append({"id": item["id"], "refused": refused, "answer": answer})
            continue

        pages = [page_of(s) for s in sources]
        expected_page = item["expected_page"]
        hits.append(float(expected_page in pages))

        f_rec = compute_fact_recall(answer, item["expected_facts"])
        fact_recalls.append(f_rec)

        details.append({
            "id": item["id"],
            "fact_recall": round(f_rec, 3),
            "retrieved_pages": pages,
            "answer": answer,
        })

    summary = {
        "retrieval_hit_at_5": mean(hits),
        "avg_fact_recall": mean(fact_recalls),
        "negative_refusal_rate": mean(refusals),
    }

    RESULTS_PATH.write_text(
        json.dumps({"config": config, "summary": summary, "details": details}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== Eval summary {config} ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()