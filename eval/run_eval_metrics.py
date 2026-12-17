"""End-to-end RAG evaluation harness for retrieval, generation, and refusal metrics.

Runs the labeled questions in `eval/dataset.json` against the configured
`RagService` (requiring Supabase with the sample PDF indexed and an active LLM
provider), prints a summary, and writes detailed results to `eval/results.json`.

Run from the project root:
    python -m eval.run_eval_metrics
"""

import json
import os
import re
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from embedders import SentenceTransformerEmbedder
from llm import create_llm_client
from rag import RagService
from stores import SupabaseVectorStore

load_dotenv()
DATASET_PATH = Path(__file__).parent / "dataset.json"
RESULTS_PATH = Path(__file__).parent / "results.json"
SOURCE_FILTER = "library_guide.pdf"

def contains_term(text: str, term: str) -> bool:
    """Check whether `term` appears as a whole term in `text` (case-insensitive).

    Prevents partial numeric/word collisions (for example, `"10"` will not match
    `"10:00"` or `"0.10"`).

    Args:
        text: Text to search within (typically the generated answer).
        term: Expected word, phrase, or number to match.

    Returns:
        `True` if `term` matches as a standalone term, otherwise `False`.
    """
    pattern = rf"(?<![\w.:]){re.escape(term)}(?!\w|[.:]\d)"
    return re.search(pattern, text, re.IGNORECASE) is not None


def compute_fact_recall(answer: str, expected_facts: list) -> float:
    """Compute the fraction of expected facts present in `answer`.

    Each item in `expected_facts` may be a single string or a list of
    acceptable variants (a fact counts as matched if any variant appears).

    Args:
        answer: Model-generated answer text.
        expected_facts: Expected fact strings or lists of equivalent variants.

    Returns:
        Recall score in `[0.0, 1.0]`. Returns `1.0` when `expected_facts` is empty.
    """
    if not expected_facts:
        return 1.0
    matched = 0
    for fact in expected_facts:
        variants = fact if isinstance(fact, list) else [fact]
        if any(contains_term(answer, v) for v in variants):
            matched += 1
    return matched / len(expected_facts)


def compute_semantic_sim(embedder, text_a: str, text_b: str) -> float:
    """Compute cosine similarity between two texts using normalized embeddings.

    Because `embedder.embed()` returns unit-normalized vectors, the dot product
    equals cosine similarity.

    Args:
        embedder: Embedding client exposing `embed(text: str) -> list[float]`.
        text_a: First text (typically the generated answer).
        text_b: Second text (typically the reference answer).

    Returns:
        Dot-product similarity score as a Python float.
    """
    va = np.array(embedder.embed(text_a))
    vb = np.array(embedder.embed(text_b))
    return float(np.dot(va, vb))


def check_citation_page(answer: str, expected_page: int) -> bool:
    """Check whether `answer` cites `expected_page` inline.

    Looks for inline citations matching `(<source>, p. <N>)`.

    Args:
        answer: Model-generated answer text.
        expected_page: Gold 1-indexed page number expected to be cited.

    Returns:
        `True` if `expected_page` appears in the extracted citation page numbers.
    """
    cited_pages = [
        int(p) for p in re.findall(r"(?:,\s*|\s)(?:p\.|page)\s*(\d+)", answer, re.IGNORECASE)
    ]
    return expected_page in cited_pages

def page_of(s: dict):
    """Extract the page number from either a flat or nested source record.

    Supports both API-shaped dicts (`{"page": N}`) and raw vector store match
    dicts (`{"metadata": {"page": N}}`).

    Args:
        s: Source dictionary returned by `RagService.answer()`.

    Returns:
        The page number if present, otherwise `None`.
    """
    return s["page"] if "page" in s else (s.get("metadata") or {}).get("page")


def main() -> None:
    """Run full-pipeline evaluation over `dataset.json` and save `results.json`.

    Measures Hit@5 and MRR for retrieval, fact recall, semantic similarity,
    and citation page accuracy on answerable cases, and refusal rate on
    unanswerable cases. Uses `TOP_K` and `SIMILARITY_THRESHOLD` from the
    environment (defaulting to `5` and `0.3`).
    """
    print("Loading dataset and models...", flush=True)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder()
    store = SupabaseVectorStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    llm = create_llm_client()
    config = {
        "top_k": int(os.getenv("TOP_K", "5")),
        "threshold": float(os.getenv("SIMILARITY_THRESHOLD", "0.3")),
    }
    rag = RagService(embedder=embedder, store=store, llm=llm, **config)

    pos_cases = [x for x in dataset if x["answerable"]]
    neg_cases = [x for x in dataset if not x["answerable"]]

    hit_at_5, rr_sum, citation_ok = 0, 0.0, 0
    fact_recalls, sem_sims = [], []
    neg_correct_refusals = 0
    details = []
    print(f"Running eval on {len(dataset)} cases...", flush=True)
    for item in dataset:
        res = rag.answer(item["question"], source=SOURCE_FILTER)
        if isinstance(res, tuple):
            answer, sources = res
        else:
            answer = res["answer"]
            sources = res["sources"]

        if item["answerable"]:
            pages = [page_of(s) for s in sources]
            if item["expected_page"] in pages:
                hit_at_5 += 1
                rr_sum += 1.0 / (pages.index(item["expected_page"]) + 1)

            f_rec = compute_fact_recall(answer, item["expected_facts"])
            s_sim = compute_semantic_sim(embedder, answer, item["expected_answer"])
            c_ok = check_citation_page(answer, item["expected_page"])

            fact_recalls.append(f_rec)
            sem_sims.append(s_sim)
            if c_ok:
                citation_ok += 1

            details.append({
                "id": item["id"],
                "fact_recall": round(f_rec, 3),
                "semantic_sim": round(s_sim, 3),
                "citation_page_ok": c_ok,
                "retrieved_pages": pages,
                "answer": answer,
            })
        else:
            REFUSAL_MARKERS = (
                "no information",
                "does not mention",
                "doesn't mention",
                "not mentioned",
                "not provided",
                "not in the context",
                "cannot answer",
            )
            lower = answer.lower()
            refused = not sources or any(marker in lower for marker in REFUSAL_MARKERS)
            if refused:
                neg_correct_refusals += 1
            details.append({"id": item["id"], "refused": refused, "answer": answer})

    summary = {
        "retrieval_hit_at_5": round(hit_at_5 / len(pos_cases), 3),
        "retrieval_mrr": round(rr_sum / len(pos_cases), 3),
        "avg_fact_recall": round(sum(fact_recalls) / len(fact_recalls), 3),
        "avg_semantic_similarity": round(sum(sem_sims) / len(sem_sims), 3),
        "citation_page_accuracy": round(citation_ok / len(pos_cases), 3),
        "negative_refusal_rate": round(neg_correct_refusals / len(neg_cases), 3),
    }

    RESULTS_PATH.write_text(
        json.dumps({"config": config, "summary": summary, "details": details}, indent=2),
        encoding="utf-8",
    )
    print(f"\n=== Eval summary {config} ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()