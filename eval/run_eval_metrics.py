import json
import os
import re
from pathlib import Path
import numpy as np
from dotenv import load_dotenv
from embedders import SentenceTransformerEmbedder
from llm import GroqLLMClient
from rag import RagService
from stores import SupabaseVectorStore
load_dotenv()
DATASET_PATH = Path(__file__).parent / "dataset.json"
RESULTS_PATH = Path(__file__).parent / "results.json"
SOURCE_FILTER = None
def compute_fact_recall(answer, expected_facts) -> float:
    if not expected_facts:
        return 1.0
    ans_lower = answer.lower()
    matched = 0
    for fact in expected_facts:
        variants = fact if isinstance(fact, list) else [fact]
        if any(v.lower() in ans_lower for v in variants):
            matched += 1
    return matched / len(expected_facts)

def compute_semantic_sim(embedder, text_a, text_b) -> float:
    va = np.array(embedder.embed(text_a))
    vb = np.array(embedder.embed(text_b))
    return float(np.dot(va, vb))
def check_citation_page(answer, expected_page) -> bool:
    cited_pages = [int(p) for p in re.findall(r"[^)]+,\s*p\.\s*(\d+)", answer)]
    return expected_page in cited_pages
def page_of(s):
    return s["page"] if "page" in s else (s.get("metadata") or {}).get("page")
def main():
    print("Loading dataset and models...", flush=True)
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder()
    store = SupabaseVectorStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_KEY"])
    llm = GroqLLMClient(os.environ["GROQ_API_KEY"], os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    rag = RagService(embedder=embedder, store=store, llm=llm)

    pos_cases = [x for x in dataset if x["answerable"]]
    neg_cases = [x for x in dataset if not x["answerable"]]

    hit_at_5, rr_sum, citation_ok = 0, 0.0, 0
    fact_recalls, sem_sims = [], []
    neg_correct_refusals = 0
    details = []
    print(f"Running eval on {len(dataset)} cases...", flush=True)
    for item in dataset:
        res = rag.answer(item["question"], source=SOURCE_FILTER)
        if isinstance(res,tuple):
            answer,sources = res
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
            refused = "no information" in answer.lower() or not sources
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

    RESULTS_PATH.write_text(json.dumps({"summary": summary, "details": details}, indent=2), encoding="utf-8")
    print("\n=== Deterministic Eval Summary (threshold=0.80) ===")
    print(json.dumps(summary, indent=2))
if __name__ == "__main__":
    main()