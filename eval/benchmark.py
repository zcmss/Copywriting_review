"""Automated benchmark for Copywriting_review (Retrieval Ablation + Optional E2E Audit).

Usage:
    python -m eval.benchmark                # Offline RAG ablation (Vector vs BM25 vs Hybrid RRF)
    python -m eval.benchmark --top-k 3      # Custom Top-K
    python -m eval.benchmark --e2e          # Also run live LLM end-to-end audit benchmark
"""
import argparse
import gc
import json
import os
import tempfile
import time
from typing import Dict, List

from agent.knowledge_base import KnowledgeBase
from agent.seed_knowledge import RULES
from agent.utils import safe_read_file


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.json")


def load_dataset(path: str = DATASET_PATH) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_entity(hit_text: str) -> str:
    if hit_text.startswith("[") and "]" in hit_text:
        return hit_text[1:hit_text.index("]")]
    return ""


def evaluate_retrieval(dataset: List[Dict], top_k: int = 3) -> Dict[str, Dict[str, float]]:
    """Compare Vector-only, BM25-only, and Hybrid RRF on labeled violation documents."""
    violation_cases = [item for item in dataset if item["is_violation"] and item["expected_rules"]]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        kb = KnowledgeBase(persist_dir=os.path.join(tmp_dir, "chroma_eval"))
        kb.ingest_rules(RULES)

        results: Dict[str, Dict[str, float]] = {}
        for mode in ("vector", "bm25", "hybrid"):
            recalls = []
            mrrs = []
            hit_any = []
            latencies_ms = []

            for case in violation_cases:
                content = safe_read_file(case["file"]) or ""
                expected = set(case["expected_rules"])

                t0 = time.perf_counter()
                hits = kb.search(content, top_k=top_k, mode=mode)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)

                retrieved_entities = [_extract_entity(h) for h in hits]
                matched = expected & set(retrieved_entities)
                recalls.append(len(matched) / len(expected))
                hit_any.append(1.0 if matched else 0.0)

                rr = 0.0
                for rank, ent in enumerate(retrieved_entities, start=1):
                    if ent in expected:
                        rr = 1.0 / rank
                        break
                mrrs.append(rr)

            n = len(violation_cases)
            results[mode] = {
                f"recall@{top_k}": round(sum(recalls) / n, 4),
                f"mrr@{top_k}": round(sum(mrrs) / n, 4),
                f"hit_rate@{top_k}": round(sum(hit_any) / n, 4),
                "avg_latency_ms": round(sum(latencies_ms) / n, 2),
                "samples": n,
            }

        del kb
        gc.collect()

    return results


def evaluate_e2e(dataset: List[Dict]) -> Dict[str, float]:
    """Run live LLM audit on each file in dataset and compute classification metrics."""
    from agent.agent_core import MODEL_NAME
    from agent.api_client import client
    from agent.knowledge_base import kb

    if not os.getenv("LLM_API_KEY"):
        raise RuntimeError("LLM_API_KEY is not configured; cannot run --e2e benchmark.")

    if kb.count() == 0:
        kb.ingest_rules(RULES)

    tp = fp = tn = fn = 0
    latencies = []

    for case in dataset:
        content = safe_read_file(case["file"]) or ""
        rules = kb.search(content, top_k=3, mode="hybrid")
        prompt = (
            "请根据以下合规规则审计文档，仅输出 JSON："
            '{"is_violation": true/false, "matched_rules": ["规则名"], "reason": "简短说明"}\n\n'
            f"【参考规则】:\n" + "\n".join(rules) + f"\n\n【待审计文档 ({case['file']})】:\n{content}"
        )
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        latencies.append(time.perf_counter() - t0)

        raw = (resp.choices[0].message.content or "").strip()
        pred_violation = False
        try:
            start = raw.find("{")
            end = raw.rfind("}") + 1
            parsed = json.loads(raw[start:end]) if start != -1 and end > start else {}
            pred_violation = bool(parsed.get("is_violation", False))
        except Exception:
            pred_violation = any(k in raw for k in ("违规", "violation", "true"))

        gold = bool(case["is_violation"])
        if gold and pred_violation:
            tp += 1
        elif not gold and pred_violation:
            fp += 1
        elif not gold and not pred_violation:
            tn += 1
        else:
            fn += 1

    total = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "avg_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Copywriting_review Evaluation Benchmark")
    parser.add_argument("--top-k", type=int, default=3, help="Top-K cutoff for retrieval metrics")
    parser.add_argument("--e2e", action="store_true", help="Run live LLM end-to-end audit evaluation")
    args = parser.parse_args()

    dataset = load_dataset()
    retrieval_report = evaluate_retrieval(dataset, top_k=args.top_k)

    print("\n=== Offline RAG Retrieval Benchmark ===")
    print(f"Dataset: {len(dataset)} docs ({sum(1 for d in dataset if d['is_violation'])} violation / {sum(1 for d in dataset if not d['is_violation'])} clean)")
    print(f"{'Mode':<10} | {'Recall@'+str(args.top_k):<10} | {'MRR@'+str(args.top_k):<8} | {'HitRate@'+str(args.top_k):<10} | {'Latency(ms)':<12}")
    print("-" * 62)
    for mode, m in retrieval_report.items():
        print(
            f"{mode:<10} | {m[f'recall@{args.top_k}']:<10.4f} | {m[f'mrr@{args.top_k}']:<8.4f} | "
            f"{m[f'hit_rate@{args.top_k}']:<10.4f} | {m['avg_latency_ms']:<12.2f}"
        )

    if args.e2e:
        e2e_report = evaluate_e2e(dataset)
        print("\n=== Live E2E LLM Audit Benchmark ===")
        print(json.dumps(e2e_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
