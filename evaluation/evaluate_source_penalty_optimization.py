
"""
Source Penalty Optimization

目标：
1. 比较不同 Source Diversity Penalty。
2. 同时评估 Top-3、Top-5、Top-7。
3. 检查 Gold Evidence 是否受到来源惩罚影响。
4. 分析 Non-Gold Source Diversity。
5. 检查 Penalty=0 是否与 Original Greedy 一致。

每道题只执行一次：
- Embedding
- Hybrid Search
- Query Decomposition
- Subquery Reranking

不同 penalty 和 Top-K 复用相同候选及排序。

不会修改 ChromaDB 数据。
"""

from collections import Counter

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
    get_item_ids,
    get_gold_ranks,
    greedy_evidence_coverage,
)

from evaluation.evaluate_source_diversity_ablation import (
    source_aware_greedy,
    get_source_key,
)


# ============================================================
# 1. Configuration
# ============================================================

PENALTY_VALUES = [
    0.0,
    0.10,
    0.25,
    0.50,
    0.75,
]

TOP_K_VALUES = [3, 5, 7]


# ============================================================
# 2. Basic Helpers
# ============================================================

def get_rank_map(results):
    """
    Chunk ID -> Rank
    """

    rank_map = {}

    for rank, item in enumerate(results, start=1):

        chunk_id = item.get("id")

        if chunk_id is not None:
            rank_map[chunk_id] = rank

    return rank_map


def calculate_gold_metrics(
    results,
    gold_ids,
    k
):
    """
    Gold Preservation 和 Complete Coverage。
    """

    retrieved_ids = set(
        get_item_ids(results[:k])
    )

    gold_set = set(gold_ids)

    hits = len(
        retrieved_ids.intersection(gold_set)
    )

    total = len(gold_set)

    preservation = (
        hits / total
        if total
        else 0.0
    )

    return {
        "gold_hits": hits,
        "total_gold": total,
        "preservation": preservation,
        "complete": hits == total,
    }


def calculate_non_gold_metrics(
    results,
    gold_ids,
    k
):
    """
    计算 Top-K 非 Gold 结果的来源多样性。
    """

    gold_set = set(gold_ids)

    non_gold = [
        item
        for item in results[:k]
        if item.get("id") not in gold_set
    ]

    sources = [
        get_source_key(item)
        for item in non_gold
    ]

    counts = Counter(sources)

    total = len(non_gold)

    unique = len(counts)

    duplicate_rate = (
        (total - unique) / total
        if total
        else 0.0
    )

    return {
        "non_gold_count": total,
        "unique_sources": unique,
        "duplicate_rate": duplicate_rate,
    }


def calculate_gold_rank_metrics(
    results,
    gold_ids
):
    """
    计算 Gold Evidence 排名。

    未命中的 Gold 使用 len(results)+1 作为惩罚排名，
    与当前 Mean Gold Evidence Rank 的约定保持一致。
    """

    ranks = get_gold_ranks(
        results,
        gold_ids
    )

    penalty_rank = len(results) + 1

    effective_ranks = [
        rank if rank is not None else penalty_rank
        for rank in ranks
    ]

    mean_rank = (
        sum(effective_ranks) / len(effective_ranks)
        if effective_ranks
        else 0.0
    )

    return {
        "ranks": ranks,
        "mean_gold_rank": mean_rank,
    }


# ============================================================
# 3. Aggregate Metrics
# ============================================================

def calculate_aggregate_metrics(question_results):
    """
    逐题计算后宏平均。

    Gold Preservation 使用全部 Gold 引用的 micro average。
    其余来源指标和排名指标使用逐题宏平均。
    """

    if not question_results:
        return {}

    total_gold_hits = sum(
        item["gold"]["gold_hits"]
        for item in question_results
    )

    total_gold = sum(
        item["gold"]["total_gold"]
        for item in question_results
    )

    preservation = (
        total_gold_hits / total_gold
        if total_gold
        else 0.0
    )

    complete_rate = sum(
        1
        for item in question_results
        if item["gold"]["complete"]
    ) / len(question_results)

    mean_gold_rank = sum(
        item["rank"]["mean_gold_rank"]
        for item in question_results
    ) / len(question_results)

    mean_unique_sources = sum(
        item["non_gold"]["unique_sources"]
        for item in question_results
    ) / len(question_results)

    mean_duplicate_rate = sum(
        item["non_gold"]["duplicate_rate"]
        for item in question_results
    ) / len(question_results)

    return {
        "Gold Preservation": preservation,
        "Complete Gold Coverage": complete_rate,
        "Mean Gold Evidence Rank": mean_gold_rank,
        "Non-Gold Unique Sources": mean_unique_sources,
        "Non-Gold Duplicate Rate": mean_duplicate_rate,
    }


# ============================================================
# 4. Main
# ============================================================

def main():

    print("=" * 100)
    print("Day 09-24 Source Penalty Optimization")
    print("=" * 100)

    print("\nConfiguration:")
    print(f"PENALTY_VALUES: {PENALTY_VALUES}")
    print(f"TOP_K_VALUES: {TOP_K_VALUES}")
    print(f"CANDIDATE_K: {CANDIDATE_K}")

    embedding = LocalEmbedding()

    vector_store = ChromaVectorStore()

    reranker = BGEReranker()

    # penalty -> top_k -> question results
    experiment_results = {
        penalty: {
            k: []
            for k in TOP_K_VALUES
        }
        for penalty in PENALTY_VALUES
    }

    # Original Greedy baseline
    baseline_results = {
        k: []
        for k in TOP_K_VALUES
    }

    candidate_recall_count = 0

    penalty_zero_identical_count = 0

    # ========================================================
    # A. Process Each Question Once
    # ========================================================

    for item in MULTI_EVIDENCE_DATASET:

        question_id = item["id"]

        question = item["question"]

        gold_ids = item["relevant_chunk_ids"]

        print("\n\n" + "#" * 100)

        print(
            f"{question_id}: {question}"
        )

        print("#" * 100)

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

            for chunk_id in missing_gold:
                print(f"Missing Gold: {chunk_id}")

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

        # ----------------------------------------------------
        # 5. Test Each Penalty
        # ----------------------------------------------------

        penalty_zero_full = None

        for penalty in PENALTY_VALUES:

            source_aware_full = source_aware_greedy(
                candidates=candidates,
                subquery_rankings=subquery_rankings,
                source_penalty=penalty
            )

            if penalty == 0.0:
                penalty_zero_full = source_aware_full

            # ------------------------------------------------
            # Evaluate Top-K
            # ------------------------------------------------

            for k in TOP_K_VALUES:

                selected = source_aware_full[:k]

                gold_metrics = calculate_gold_metrics(
                    source_aware_full,
                    gold_ids,
                    k
                )

                rank_metrics = calculate_gold_rank_metrics(
                    source_aware_full,
                    gold_ids
                )

                non_gold_metrics = calculate_non_gold_metrics(
                    source_aware_full,
                    gold_ids,
                    k
                )

                experiment_results[penalty][k].append({
                    "gold": gold_metrics,
                    "rank": rank_metrics,
                    "non_gold": non_gold_metrics,
                    "retrieved_ids": get_item_ids(selected),
                })

        # ----------------------------------------------------
        # 6. Original Greedy Metrics
        # ----------------------------------------------------

        for k in TOP_K_VALUES:

            baseline_selected = baseline_full[:k]

            baseline_results[k].append({
                "gold": calculate_gold_metrics(
                    baseline_full,
                    gold_ids,
                    k
                ),
                "rank": calculate_gold_rank_metrics(
                    baseline_full,
                    gold_ids
                ),
                "non_gold": calculate_non_gold_metrics(
                    baseline_full,
                    gold_ids,
                    k
                ),
                "retrieved_ids": get_item_ids(
                    baseline_selected
                ),
            })

        # ----------------------------------------------------
        # 7. Penalty=0 Consistency
        # ----------------------------------------------------

        if penalty_zero_full is not None:

            same_order = (
                get_item_ids(baseline_full)
                ==
                get_item_ids(penalty_zero_full)
            )

            if same_order:
                penalty_zero_identical_count += 1

            print(
                "\nPenalty=0 consistency: "
                f"{'PASS' if same_order else 'FAILED'}"
            )

            if not same_order:

                print(
                    "Baseline IDs:",
                    get_item_ids(baseline_full)
                )

                print(
                    "Penalty=0 IDs:",
                    get_item_ids(penalty_zero_full)
                )

    # ========================================================
    # B. Aggregate Evaluation
    # ========================================================

    print("\n\n" + "#" * 100)

    print("DAY 09-24 AGGREGATE RESULTS")

    print("#" * 100)

    print(
        f"\nCandidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(
        f"Penalty=0 consistency: "
        f"{penalty_zero_identical_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    aggregate_results = {}

    for penalty in PENALTY_VALUES:

        aggregate_results[penalty] = {}

        for k in TOP_K_VALUES:

            metrics = calculate_aggregate_metrics(
                experiment_results[penalty][k]
            )

            aggregate_results[penalty][k] = metrics

            print("\n" + "=" * 100)

            print(
                f"PENALTY={penalty:.2f} | TOP_K={k}"
            )

            print("=" * 100)

            for name, value in metrics.items():

                print(
                    f"{name}: {value:.4f}"
                )

    # ========================================================
    # C. Original Greedy Baseline
    # ========================================================

    print("\n\n" + "=" * 110)

    print("ORIGINAL GREEDY BASELINE")

    print("=" * 110)

    baseline_aggregate = {}

    for k in TOP_K_VALUES:

        metrics = calculate_aggregate_metrics(
            baseline_results[k]
        )

        baseline_aggregate[k] = metrics

        print(f"\nTOP_K={k}")

        for name, value in metrics.items():

            print(
                f"{name}: {value:.4f}"
            )

    # ========================================================
    # D. Comparison Table
    # ========================================================

    print("\n\n" + "=" * 160)

    print("DAY 09-24 PENALTY OPTIMIZATION COMPARISON")

    print("=" * 160)

    print(
        f"{'Penalty':<10}"
        f"{'Top-K':<10}"
        f"{'Gold Preserve':<17}"
        f"{'Complete':<13}"
        f"{'Mean Gold Rank':<18}"
        f"{'Non-Gold Sources':<20}"
        f"{'Duplicate Rate':<17}"
    )

    print("-" * 160)

    for penalty in PENALTY_VALUES:

        for k in TOP_K_VALUES:

            metrics = aggregate_results[penalty][k]

            print(
                f"{penalty:<10.2f}"
                f"{k:<10}"
                f"{metrics['Gold Preservation']:<17.4f}"
                f"{metrics['Complete Gold Coverage']:<13.4f}"
                f"{metrics['Mean Gold Evidence Rank']:<18.4f}"
                f"{metrics['Non-Gold Unique Sources']:<20.4f}"
                f"{metrics['Non-Gold Duplicate Rate']:<17.4f}"
            )

    # ========================================================
    # E. Compare with Original Greedy
    # ========================================================

    print("\n\n" + "=" * 130)

    print("SOURCE-AWARE VS ORIGINAL GREEDY")

    print("=" * 130)

    for penalty in PENALTY_VALUES:

        for k in TOP_K_VALUES:

            source_metrics = aggregate_results[penalty][k]

            baseline_metrics = baseline_aggregate[k]

            print(
                f"\nPenalty={penalty:.2f} | Top-K={k}"
            )

            print(
                "Gold Preservation Delta: "
                f"{source_metrics['Gold Preservation'] - baseline_metrics['Gold Preservation']:+.4f}"
            )

            print(
                "Complete Coverage Delta: "
                f"{source_metrics['Complete Gold Coverage'] - baseline_metrics['Complete Gold Coverage']:+.4f}"
            )

            print(
                "Mean Gold Rank Delta: "
                f"{source_metrics['Mean Gold Evidence Rank'] - baseline_metrics['Mean Gold Evidence Rank']:+.4f}"
            )

            print(
                "Non-Gold Unique Sources Delta: "
                f"{source_metrics['Non-Gold Unique Sources'] - baseline_metrics['Non-Gold Unique Sources']:+.4f}"
            )

            print(
                "Non-Gold Duplicate Rate Delta: "
                f"{source_metrics['Non-Gold Duplicate Rate'] - baseline_metrics['Non-Gold Duplicate Rate']:+.4f}"
            )

    # ========================================================
    # F. Final Checks
    # ========================================================

    print("\n\n" + "=" * 100)

    print("FINAL CHECKS")

    print("=" * 100)

    print(
        f"Candidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(
        f"Penalty=0 consistency: "
        f"{penalty_zero_identical_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print("\nChromaDB data was not modified.")

    print("Day 09-24 Evaluation Completed.")

    print("=" * 100)


if __name__ == "__main__":

    main()
