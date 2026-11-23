
"""
Day 09-22
Top-K Sensitivity Analysis

比较：
1. Original Greedy Evidence Coverage
2. Source-aware Greedy, Penalty=0.25

Top-K:
3, 5, 7, 9

额外检查：
Penalty=0.0 的 Source-aware Greedy
是否与 Original Greedy 返回完全相同的候选顺序。

每道题只执行一次：
- Embedding
- Hybrid Search
- Query Decomposition
- Subquery Reranking

不同 Top-K 和策略复用相同候选及排序结果。

不会修改 ChromaDB 数据。
"""

from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore
from rag.reranker import BGEReranker

from evaluation.multi_evidence_dataset import (
    MULTI_EVIDENCE_DATASET
)

from evaluation.metrics import evaluate_metrics

from evaluation.evaluate_source_aware_coverage import (
    SUB_QUESTIONS,
    CANDIDATE_K,
    RRF_K,
    get_item_ids,
    get_gold_ranks,
    greedy_evidence_coverage,
)

from evaluation.evaluate_source_diversity_ablation import (
    source_aware_greedy,
    calculate_source_metrics,
)


# ============================================================
# 1. Configuration
# ============================================================

TOP_K_VALUES = [3, 5, 7, 9]

SOURCE_DIVERSITY_PENALTY = 0.25


# ============================================================
# 2. Metric Helpers
# ============================================================

def calculate_macro_source_metrics(
    results_lists,
    k
):
    """
    逐题计算来源多样性指标，再对问题等权平均。

    Unique Sources@K:
        每道题 Top-K 的不同来源数。

    Duplicate Source Rate@K:
        每道题 Top-K 的重复来源比例。
    """

    source_metrics = [
        calculate_source_metrics(results, k)
        for results in results_lists
    ]

    if not source_metrics:
        return {
            "Unique Sources": 0.0,
            "Duplicate Source Rate": 0.0,
        }

    average_unique_sources = sum(
        item["unique_sources"]
        for item in source_metrics
    ) / len(source_metrics)

    average_duplicate_rate = sum(
        item["duplicate_source_rate"]
        for item in source_metrics
    ) / len(source_metrics)

    return {
        "Unique Sources": average_unique_sources,
        "Duplicate Source Rate": average_duplicate_rate,
    }


def print_method_metrics(
    method_name,
    retrieved_lists,
    relevant_lists,
    result_lists,
    k
):
    """
    打印某种方法在指定 Top-K 下的聚合指标。
    """

    metrics = evaluate_metrics(
        retrieved_lists,
        relevant_lists
    )

    source_metrics = calculate_macro_source_metrics(
        result_lists,
        k
    )

    print("\n" + "-" * 80)
    print(f"{method_name} | TOP_K={k}")
    print("-" * 80)

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    print(
        f"Unique Sources@{k}: "
        f"{source_metrics['Unique Sources']:.4f}"
    )

    print(
        f"Duplicate Source Rate@{k}: "
        f"{source_metrics['Duplicate Source Rate']:.4f}"
    )

    return {
        **metrics,
        f"Unique Sources@{k}": (
            source_metrics["Unique Sources"]
        ),
        f"Duplicate Source Rate@{k}": (
            source_metrics["Duplicate Source Rate"]
        ),
    }


# ============================================================
# 3. Main
# ============================================================

def main():

    print("=" * 90)
    print("Day 09-22 Top-K Sensitivity Analysis")
    print("=" * 90)

    print("\nConfiguration:")
    print(f"TOP_K_VALUES: {TOP_K_VALUES}")
    print(f"CANDIDATE_K: {CANDIDATE_K}")
    print(f"RRF_K: {RRF_K}")

    print(
        "SOURCE_DIVERSITY_PENALTY: "
        f"{SOURCE_DIVERSITY_PENALTY}"
    )

    # --------------------------------------------------------
    # Initialize Models
    # --------------------------------------------------------

    embedding = LocalEmbedding()
    vector_store = ChromaVectorStore()
    reranker = BGEReranker()

    all_relevant_ids = []

    # 每种 Top-K 单独保存结果
    experiment_results = {
        k: {
            "baseline_results": [],
            "source_aware_results": [],
            "baseline_ids": [],
            "source_aware_ids": [],
            "relevant_ids": [],
        }
        for k in TOP_K_VALUES
    }

    candidate_recall_count = 0

    # Penalty=0 consistency check
    penalty_zero_identical_count = 0

    # --------------------------------------------------------
    # A. Process Each Question Once
    # --------------------------------------------------------

    for item in MULTI_EVIDENCE_DATASET:

        question_id = item["id"]
        question = item["question"]
        gold_ids = item["relevant_chunk_ids"]

        all_relevant_ids.append(set(gold_ids))

        print("\n\n" + "#" * 90)
        print(f"{question_id}: {question}")
        print("#" * 90)

        # ----------------------------------------------------
        # 1. Embedding
        # ----------------------------------------------------

        query_embedding = embedding.embed_query(
            question
        )

        # ----------------------------------------------------
        # 2. Hybrid Search
        # ----------------------------------------------------

        candidates = vector_store.hybrid_search(
            query=question,
            query_embedding=query_embedding,
            top_k=CANDIDATE_K,
            candidate_k=CANDIDATE_K
        )

        candidate_ids = set(
            get_item_ids(candidates)
        )

        missing_gold = (
            set(gold_ids) - candidate_ids
        )

        print(
            f"\nHybrid Candidate Count: "
            f"{len(candidates)}"
        )

        if missing_gold:

            print("Candidate Recall: FAILED")

            for doc_id in missing_gold:
                print(f"Missing Gold: {doc_id}")

        else:

            print("Candidate Recall: PASS")
            candidate_recall_count += 1

        # ----------------------------------------------------
        # 3. Query Decomposition + Reranking
        # ----------------------------------------------------

        subquery_rankings = {}

        for sub_question in SUB_QUESTIONS[question_id]:

            name = sub_question["name"]
            query = sub_question["question"]

            results = reranker.rerank(
                query=query,
                documents=candidates,
                top_k=None
            )

            subquery_rankings[name] = results

        # ----------------------------------------------------
        # 4. Original Greedy
        # ----------------------------------------------------

        baseline_full = greedy_evidence_coverage(
            candidates,
            subquery_rankings
        )

        baseline_full_ids = get_item_ids(
            baseline_full
        )

        # ----------------------------------------------------
        # 5. Source-aware Penalty=0
        # ----------------------------------------------------

        penalty_zero_full = source_aware_greedy(
            candidates=candidates,
            subquery_rankings=subquery_rankings,
            source_penalty=0.0
        )

        penalty_zero_ids = get_item_ids(
            penalty_zero_full
        )

        same_order = (
            baseline_full_ids == penalty_zero_ids
        )

        if same_order:
            penalty_zero_identical_count += 1

        print(
            "\nPenalty=0.0 consistency check: "
            f"{'PASS' if same_order else 'FAILED'}"
        )

        if not same_order:

            print("Original Greedy IDs:")
            print(baseline_full_ids)

            print("Source-aware Penalty=0 IDs:")
            print(penalty_zero_ids)

        # ----------------------------------------------------
        # 6. Source-aware Penalty=0.25
        # ----------------------------------------------------

        source_aware_full = source_aware_greedy(
            candidates=candidates,
            subquery_rankings=subquery_rankings,
            source_penalty=SOURCE_DIVERSITY_PENALTY
        )

        # ----------------------------------------------------
        # 7. Evaluate Different Top-K Values
        # ----------------------------------------------------

        for k in TOP_K_VALUES:

            baseline_results = baseline_full[:k]

            source_aware_results = (
                source_aware_full[:k]
            )

            baseline_ids = get_item_ids(
                baseline_results
            )

            source_aware_ids = get_item_ids(
                source_aware_results
            )

            data = experiment_results[k]

            data["baseline_results"].append(
                baseline_results
            )

            data["source_aware_results"].append(
                source_aware_results
            )

            data["baseline_ids"].append(
                baseline_ids
            )

            data["source_aware_ids"].append(
                source_aware_ids
            )

            data["relevant_ids"].append(
                set(gold_ids)
            )

            # Per-question diagnostics
            baseline_ranks = get_gold_ranks(
                baseline_results,
                gold_ids
            )

            source_aware_ranks = get_gold_ranks(
                source_aware_results,
                gold_ids
            )

            baseline_source = calculate_source_metrics(
                baseline_results,
                k
            )

            source_aware_source = calculate_source_metrics(
                source_aware_results,
                k
            )

            print("\n" + "-" * 75)
            print(f"{question_id} | TOP_K={k}")
            print("-" * 75)

            print(
                f"Baseline Gold Ranks: "
                f"{baseline_ranks}"
            )

            print(
                f"Source-aware Gold Ranks: "
                f"{source_aware_ranks}"
            )

            print(
                f"Baseline Unique Sources: "
                f"{baseline_source['unique_sources']}"
            )

            print(
                f"Source-aware Unique Sources: "
                f"{source_aware_source['unique_sources']}"
            )

            print(
                f"Baseline Duplicate Rate: "
                f"{baseline_source['duplicate_source_rate']:.4f}"
            )

            print(
                f"Source-aware Duplicate Rate: "
                f"{source_aware_source['duplicate_source_rate']:.4f}"
            )

    # ========================================================
    # B. Aggregate Evaluation
    # ========================================================

    print("\n\n" + "#" * 90)
    print("DAY 09-22 AGGREGATE RESULTS")
    print("#" * 90)

    print(
        f"\nCandidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(
        f"Penalty=0.0 identical order: "
        f"{penalty_zero_identical_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    aggregate_results = {}

    for k in TOP_K_VALUES:

        data = experiment_results[k]

        print("\n\n" + "=" * 90)
        print(f"TOP_K = {k}")
        print("=" * 90)

        baseline_metrics = print_method_metrics(
            method_name="BASELINE: ORIGINAL GREEDY",
            retrieved_lists=data["baseline_ids"],
            relevant_lists=data["relevant_ids"],
            result_lists=data["baseline_results"],
            k=k
        )

        source_aware_metrics = print_method_metrics(
            method_name="SOURCE-AWARE GREEDY: PENALTY=0.25",
            retrieved_lists=data["source_aware_ids"],
            relevant_lists=data["relevant_ids"],
            result_lists=data["source_aware_results"],
            k=k
        )

        aggregate_results[k] = {
            "baseline": baseline_metrics,
            "source_aware": source_aware_metrics,
        }

    # ========================================================
    # C. Final Comparison Table
    # ========================================================

    print("\n\n" + "=" * 150)
    print("DAY 09-22 TOP-K SENSITIVITY COMPARISON")
    print("=" * 150)

    print(
        f"{'Top-K':<10}"
        f"{'Method':<24}"
        f"{'Complete@3':<16}"
        f"{'Mean Gold Rank':<18}"
        f"{'Unique Sources':<18}"
        f"{'Duplicate Rate':<18}"
    )

    print("-" * 150)

    for k in TOP_K_VALUES:

        for method_key, method_name in [
            ("baseline", "Original Greedy"),
            ("source_aware", "Source-aware 0.25"),
        ]:

            metrics = aggregate_results[k][method_key]

            print(
                f"{k:<10}"
                f"{method_name:<24}"
                f"{metrics['Complete Evidence@3']:<16.4f}"
                f"{metrics['Mean Gold Evidence Rank']:<18.4f}"
                f"{metrics[f'Unique Sources@{k}']:<18.4f}"
                f"{metrics[f'Duplicate Source Rate@{k}']:<18.4f}"
            )

    # ========================================================
    # D. Final Checks
    # ========================================================

    print("\n" + "=" * 90)
    print("FINAL CHECKS")
    print("=" * 90)

    print(
        "Candidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(
        "Penalty=0.0 consistency: "
        f"{penalty_zero_identical_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print("\nChromaDB data was not modified.")
    print("=" * 90)
    print("Day 09-22 Evaluation Completed.")
    print("=" * 90)


if __name__ == "__main__":
    main()
