
"""
Day 09 - Evidence-aware Retrieval Evaluation

在 ME01-ME05 上评估 Evidence-aware Retrieval，
并与 Day 09-19 的 Hybrid + Greedy Evidence Coverage 对比。

注意：
1. 不修改 ChromaDB 数据。
2. 复用原有 evaluate_metrics()，保持指标口径一致。
3. 每道题检索 Top 5，候选池 Top 10。
"""

from rag.qa import RAGService
from evaluation.multi_evidence_dataset import MULTI_EVIDENCE_DATASET
from evaluation.metrics import evaluate_metrics


TOP_K = 5
CANDIDATE_K = 10


# Day 09-19：Hybrid + Greedy Evidence Coverage
# 来自此前五题评估结果
BASELINE_METRICS = {
    "Recall@1": 0.5,
    "Recall@3": 1.0,
    "Recall@5": 1.0,
    "Complete Evidence@3": 1.0,
    "Complete Evidence@5": 1.0,
    "Mean Gold Evidence Rank": 1.5,
}


def extract_ids(results):
    """提取检索结果中的 Chunk IDs。"""

    return [
        item.get("id")
        for item in results
        if item.get("id") is not None
    ]


def print_question_result(question, results, gold_ids):
    """打印单题检索结果及 Gold 排名。"""

    retrieved_ids = extract_ids(results)

    rank_map = {
        chunk_id: rank
        for rank, chunk_id in enumerate(
            retrieved_ids,
            start=1
        )
    }

    gold_ranks = [
        rank_map.get(gold_id)
        for gold_id in gold_ids
    ]

    print("\n" + "-" * 70)
    print(f"Question ID: {question['id']}")
    print(f"Question: {question['question']}")
    print("-" * 70)

    print(f"Gold Ranks: {gold_ranks}")

    for rank, item in enumerate(results[:TOP_K], start=1):

        metadata = item.get("metadata", {})
        source = metadata.get(
            "source",
            item.get("source", "Unknown")
        )

        marker = (
            " [GOLD]"
            if item.get("id") in gold_ids
            else ""
        )

        print(f"{rank}. {source}{marker}")

    metrics = evaluate_metrics(
        [retrieved_ids],
        [gold_ids]
    )

    print("\nSingle Question Metrics:")

    for key in [
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "Complete Evidence@3",
        "Complete Evidence@5",
        "Mean Gold Evidence Rank",
    ]:
        print(f"{key}: {metrics[key]:.4f}")

    return retrieved_ids


def print_comparison(metrics):
    """对比 Evidence-aware 与原 Greedy Baseline。"""

    print("\n" + "=" * 75)
    print("BASELINE COMPARISON")
    print("=" * 75)

    print(
        f"{'Metric':<30}"
        f"{'Baseline':<15}"
        f"{'Evidence-aware':<20}"
        f"{'Delta':<12}"
    )

    print("-" * 75)

    for key, baseline_value in BASELINE_METRICS.items():

        new_value = metrics[key]
        delta = new_value - baseline_value

        print(
            f"{key:<30}"
            f"{baseline_value:<15.4f}"
            f"{new_value:<20.4f}"
            f"{delta:+.4f}"
        )


def main():

    print("=" * 75)
    print("Day 09 - Evidence-aware Retrieval Evaluation")
    print("=" * 75)

    rag = RAGService()

    all_retrieved_ids = []
    all_relevant_ids = []

    print(f"\nDataset Size: {len(MULTI_EVIDENCE_DATASET)}")
    print(f"Top K: {TOP_K}")
    print(f"Candidate K: {CANDIDATE_K}")

    # =====================================================
    # 1. Evaluate ME01-ME05
    # =====================================================

    for question_data in MULTI_EVIDENCE_DATASET:

        question = question_data["question"]
        gold_ids = question_data["relevant_chunk_ids"]

        print("\n" + "=" * 75)
        print(f"Running {question_data['id']}...")
        print("=" * 75)

        results = rag.retrieve_evidence_aware(
            question=question,
            top_k=TOP_K,
            candidate_k=CANDIDATE_K
        )

        if not isinstance(results, list):
            raise TypeError(
                f"{question_data['id']} 返回结果不是 list："
                f"{type(results)}"
            )

        retrieved_ids = print_question_result(
            question_data,
            results,
            gold_ids
        )

        all_retrieved_ids.append(retrieved_ids)
        all_relevant_ids.append(gold_ids)

    # =====================================================
    # 2. Aggregate Metrics
    # =====================================================

    print("\n" + "=" * 75)
    print("EVIDENCE-AWARE AGGREGATE METRICS")
    print("=" * 75)

    metrics = evaluate_metrics(
        all_retrieved_ids,
        all_relevant_ids
    )

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")

    # =====================================================
    # 3. Compare with Baseline
    # =====================================================

    print_comparison(metrics)

    # =====================================================
    # 4. Final Summary
    # =====================================================

    print("\n" + "=" * 75)
    print("EVALUATION SUMMARY")
    print("=" * 75)

    print(f"Evaluated Questions: {len(all_retrieved_ids)}")
    print(
        "Complete Evidence@3: "
        f"{metrics['Complete Evidence@3']:.4f}"
    )
    print(
        "Mean Gold Evidence Rank: "
        f"{metrics['Mean Gold Evidence Rank']:.4f}"
    )

    print("\nChromaDB data was not modified.")
    print("Evidence-aware Evaluation Completed.")
    print("=" * 75)


if __name__ == "__main__":
    main()
