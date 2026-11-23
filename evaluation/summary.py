
"""
汇总已完成的检索实验结果。
不连接、不修改 ChromaDB。
"""

import json
from pathlib import Path


RESULTS = {
    "experiment": "Day 09 - Retrieval Optimization",
    "dataset": {
        "questions": 5,
        "gold_evidence": 10,
        "question_ids": ["ME01", "ME02", "ME03", "ME04", "ME05"],
    },
    "baseline": {
        "name": "Hybrid Search + Greedy Evidence Coverage",
        "Recall@1": 0.50,
        "Recall@3": 1.00,
        "Recall@5": 1.00,
        "Complete Evidence@3": 1.00,
        "Complete Evidence@5": 1.00,
        "Mean Gold Evidence Rank": 1.50,
    },
    "evidence_aware": {
        "name": "Evidence-aware Retrieval",
        "Recall@1": 0.40,
        "Recall@3": 0.90,
        "Recall@5": 0.90,
        "Complete Evidence@3": 0.80,
        "Complete Evidence@5": 0.80,
        "Mean Gold Evidence Rank": 2.00,
    },
    "conclusion": {
        "best_current_method": "Hybrid Search + Greedy Evidence Coverage",
        "evidence_aware_status": "Experimental; not selected as final method",
        "main_limitation": (
            "Document-level query decomposition may fail to distinguish "
            "different chunks within the same document."
        ),
    },
}


def print_summary():
    print("=" * 72)
    print("DAY 09 - RETRIEVAL OPTIMIZATION SUMMARY")
    print("=" * 72)

    print("\nDataset")
    print("-" * 72)
    print(f"Questions: {RESULTS['dataset']['questions']}")
    print(f"Gold Evidence: {RESULTS['dataset']['gold_evidence']}")

    print("\nMethod Comparison")
    print("-" * 72)

    metrics = [
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "Complete Evidence@3",
        "Complete Evidence@5",
        "Mean Gold Evidence Rank",
    ]

    print(f"{'Metric':<32}{'Greedy Baseline':>18}{'Evidence-aware':>18}")

    baseline = RESULTS["baseline"]
    evidence_aware = RESULTS["evidence_aware"]

    for metric in metrics:
        print(
            f"{metric:<32}"
            f"{baseline[metric]:>18.2f}"
            f"{evidence_aware[metric]:>18.2f}"
        )

    print("\nConclusion")
    print("-" * 72)
    print("Best Method:", RESULTS["conclusion"]["best_current_method"])
    print("Evidence-aware:", RESULTS["conclusion"]["evidence_aware_status"])
    print("Main Limitation:", RESULTS["conclusion"]["main_limitation"])


def save_json():
    output_path = Path(__file__).with_name("day09_summary.json")

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=4)

    print(f"\nSummary saved to: {output_path}")


if __name__ == "__main__":
    print_summary()
    save_json()
