
"""
Day 09-21
Source Diversity Metrics and Penalty Ablation

实验目标：
1. 比较不同 Source Diversity Penalty 对多证据检索的影响。
2. 计算 Unique Sources@5。
3. 计算 Duplicate Source Rate@5。
4. 比较 Complete Evidence@3 和 Mean Gold Evidence Rank。
5. 同一问题只执行一次 Hybrid Search 和 Subquery Reranking，
   保证不同 penalty 配置使用相同候选和排序结果。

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
    TOP_K,
    CANDIDATE_K,
    RRF_K,
    get_item_ids,
    get_gold_ranks,
    get_chunk_index,
)


# ============================================================
# 1. Experiment Configuration
# ============================================================

PENALTY_VALUES = [
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
]

DIVERSITY_K = 5


# ============================================================
# 2. Basic Helpers
# ============================================================

def get_source_key(item):
    """
    获取来源标识。

    正常情况下使用 metadata["source"]。
    如果 source 缺失，则使用 Chunk ID 作为独立标识，
    避免多个未知来源被错误地合并成同一个来源。
    """

    metadata = item.get("metadata") or {}

    source = metadata.get("source")

    if isinstance(source, str) and source.strip():
        return source.strip()

    doc_id = item.get("id")

    if doc_id is not None:
        return f"unknown:{doc_id}"

    return "unknown:missing_id"


def calculate_source_metrics(results, k=5):
    """
    计算来源多样性指标。

    Unique Sources@K:
        Top K 中不同来源文件的数量。

    Duplicate Source Rate@K:
        (实际结果数 - 不同来源数) / 实际结果数。

    使用实际结果数作为分母，避免结果不足 K 时产生偏差。
    """

    top_results = results[:k]

    if not top_results:
        return {
            "unique_sources": 0,
            "duplicate_source_rate": 0.0,
            "duplicate_chunk_count": 0,
            "source_distribution": {},
        }

    source_counts = Counter(
        get_source_key(item)
        for item in top_results
    )

    actual_count = len(top_results)
    unique_count = len(source_counts)

    duplicate_count = actual_count - unique_count

    duplicate_rate = (
        duplicate_count / actual_count
    )

    return {
        "unique_sources": unique_count,
        "duplicate_source_rate": duplicate_rate,
        "duplicate_chunk_count": duplicate_count,
        "source_distribution": dict(source_counts),
    }


def calculate_complete_evidence(results, gold_ids, k=3):
    ranks = get_gold_ranks(
        results,
        gold_ids
    )

    return all(
        rank is not None and rank <= k
        for rank in ranks
    )


# ============================================================
# 3. RRF Coverage Score
# ============================================================

def calculate_coverage_scores(subquery_rankings):

    scores = {}

    for results in subquery_rankings.values():

        for rank, item in enumerate(
            results,
            start=1
        ):
            doc_id = item.get("id")

            if doc_id is None:
                continue

            scores.setdefault(doc_id, 0.0)

            scores[doc_id] += (
                1.0 / (RRF_K + rank)
            )

    return scores


# ============================================================
# 4. Source-aware Greedy
# ============================================================

def source_aware_greedy(
    candidates,
    subquery_rankings,
    source_penalty
):
    """
    Stage 1:
        每个子问题选择自己的 Top-1。

    Stage 2:
        根据 RRF Coverage Score 补充候选。

        adjusted_score =
            base_score / (1 + penalty * source_count)

    penalty=0.0 时：
        不进行来源惩罚，退化为普通 Greedy Coverage。
    """

    candidate_map = {
        item["id"]: item
        for item in candidates
        if item.get("id") is not None
    }

    coverage_scores = calculate_coverage_scores(
        subquery_rankings
    )

    selected_ids = set()
    selected_results = []

    source_counts = Counter()

    # --------------------------------------------------------
    # Stage 1: Subquery Top-1
    # --------------------------------------------------------

    for results in subquery_rankings.values():

        if not results:
            continue

        top_item = results[0]
        doc_id = top_item.get("id")

        if (
            doc_id is None
            or doc_id not in candidate_map
            or doc_id in selected_ids
        ):
            continue

        result = candidate_map[doc_id].copy()

        result["coverage_score"] = (
            coverage_scores.get(doc_id, 0.0)
        )

        selected_ids.add(doc_id)
        selected_results.append(result)

        source_counts[get_source_key(result)] += 1

    # --------------------------------------------------------
    # Stage 2: Greedy Supplement
    # --------------------------------------------------------

    remaining_ids = [
        doc_id
        for doc_id in coverage_scores
        if (
            doc_id not in selected_ids
            and doc_id in candidate_map
        )
    ]

    while remaining_ids:

        best_id = None
        best_score = float("-inf")

        for doc_id in remaining_ids:

            item = candidate_map[doc_id]

            source = get_source_key(item)

            base_score = coverage_scores[doc_id]

            repeat_count = source_counts[source]

            adjusted_score = (
                base_score
                /
                (
                    1.0
                    +
                    source_penalty * repeat_count
                )
            )

            if adjusted_score > best_score:
                best_score = adjusted_score
                best_id = doc_id

        if best_id is None:
            break

        result = candidate_map[best_id].copy()

        result["coverage_score"] = (
            coverage_scores[best_id]
        )

        result["source_adjusted_score"] = (
            best_score
        )

        source = get_source_key(result)

        selected_ids.add(best_id)
        selected_results.append(result)

        source_counts[source] += 1

        remaining_ids.remove(best_id)

    return selected_results


# ============================================================
# 5. Per-question Diagnostics
# ============================================================

def print_question_diagnostics(
    question_id,
    penalty,
    results,
    gold_ids
):

    ranks = get_gold_ranks(
        results,
        gold_ids
    )

    source_metrics = calculate_source_metrics(
        results,
        DIVERSITY_K
    )

    complete_at_3 = calculate_complete_evidence(
        results,
        gold_ids,
        k=3
    )

    print("\n" + "-" * 75)
    print(
        f"{question_id} | "
        f"Penalty={penalty}"
    )
    print("-" * 75)

    print(f"Gold Ranks: {ranks}")

    print(
        f"Complete Evidence@3: "
        f"{'Yes' if complete_at_3 else 'No'}"
    )

    print(
        f"Unique Sources@5: "
        f"{source_metrics['unique_sources']}"
    )

    print(
        f"Duplicate Source Rate@5: "
        f"{source_metrics['duplicate_source_rate']:.4f}"
    )

    print(
        f"Duplicate Chunk Count@5: "
        f"{source_metrics['duplicate_chunk_count']}"
    )

    print("\nTop 5 Source Distribution:")

    for source, count in (
        source_metrics["source_distribution"].items()
    ):
        print(f"  {source}: {count}")

    print("\nTop 5 Chunks:")

    for rank, item in enumerate(
        results[:TOP_K],
        start=1
    ):
        print(
            f"{rank}. "
            f"Source={get_source_key(item)} | "
            f"Chunk={get_chunk_index(item)} | "
            f"ID={item.get('id', 'Unknown')[:16]}"
        )

    return source_metrics


# ============================================================
# 6. Aggregate Metrics
# ============================================================

def calculate_ablation_metrics(
    retrieved_lists,
    relevant_lists,
    source_metric_lists
):

    retrieval_metrics = evaluate_metrics(
        retrieved_lists,
        relevant_lists
    )

    unique_sources_values = [
        item["unique_sources"]
        for item in source_metric_lists
    ]

    duplicate_rates = [
        item["duplicate_source_rate"]
        for item in source_metric_lists
    ]

    average_unique_sources = (
        sum(unique_sources_values)
        / len(unique_sources_values)
        if unique_sources_values
        else 0.0
    )

    average_duplicate_rate = (
        sum(duplicate_rates)
        / len(duplicate_rates)
        if duplicate_rates
        else 0.0
    )

    return {
        **retrieval_metrics,
        "Unique Sources@5": average_unique_sources,
        "Duplicate Source Rate@5": average_duplicate_rate,
    }


# ============================================================
# 7. Main
# ============================================================

def main():

    print("=" * 85)
    print("Day 09-21 Source Diversity Penalty Ablation")
    print("=" * 85)

    print("\nConfiguration:")
    print(f"TOP_K: {TOP_K}")
    print(f"CANDIDATE_K: {CANDIDATE_K}")
    print(f"RRF_K: {RRF_K}")
    print(f"PENALTY_VALUES: {PENALTY_VALUES}")

    embedding = LocalEmbedding()
    vector_store = ChromaVectorStore()
    reranker = BGEReranker()

    # 每个 penalty 独立保存评估结果
    experiment_results = {
        penalty: {
            "retrieved_ids": [],
            "source_metrics": [],
        }
        for penalty in PENALTY_VALUES
    }

    all_relevant_ids = []

    candidate_recall_count = 0

    # --------------------------------------------------------
    # A. Retrieve and Rerank Once Per Question
    # --------------------------------------------------------

    for item in MULTI_EVIDENCE_DATASET:

        question_id = item["id"]
        question = item["question"]
        gold_ids = item["relevant_chunk_ids"]

        all_relevant_ids.append(set(gold_ids))

        print("\n\n" + "#" * 85)
        print(f"{question_id}: {question}")
        print("#" * 85)

        query_embedding = embedding.embed_query(
            question
        )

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
        # B. Query Decomposition + Reranking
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
        # C. Ablation: Reuse Identical Candidates/Rankings
        # ----------------------------------------------------

        for penalty in PENALTY_VALUES:

            results = source_aware_greedy(
                candidates=candidates,
                subquery_rankings=subquery_rankings,
                source_penalty=penalty
            )[:TOP_K]

            retrieved_ids = get_item_ids(
                results
            )

            source_metrics = print_question_diagnostics(
                question_id=question_id,
                penalty=penalty,
                results=results,
                gold_ids=gold_ids
            )

            experiment_results[penalty][
                "retrieved_ids"
            ].append(retrieved_ids)

            experiment_results[penalty][
                "source_metrics"
            ].append(source_metrics)

    # --------------------------------------------------------
    # D. Aggregate Results
    # --------------------------------------------------------

    print("\n\n" + "#" * 85)
    print("DAY 09-21 AGGREGATE RESULTS")
    print("#" * 85)

    print(
        f"\nCandidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    aggregate_results = {}

    for penalty in PENALTY_VALUES:

        data = experiment_results[penalty]

        metrics = calculate_ablation_metrics(
            retrieved_lists=data["retrieved_ids"],
            relevant_lists=all_relevant_ids,
            source_metric_lists=data["source_metrics"]
        )

        aggregate_results[penalty] = metrics

        print("\n" + "=" * 85)
        print(f"PENALTY = {penalty}")
        print("=" * 85)

        for name, value in metrics.items():

            if isinstance(value, float):
                print(f"{name}: {value:.4f}")
            else:
                print(f"{name}: {value}")

    # --------------------------------------------------------
    # E. Comparison Table
    # --------------------------------------------------------

    print("\n\n" + "=" * 125)
    print("SOURCE DIVERSITY PENALTY ABLATION COMPARISON")
    print("=" * 125)

    header = (
        f"{'Penalty':<10}"
        f"{'Complete@3':<15}"
        f"{'Mean Gold Rank':<18}"
        f"{'Unique Sources@5':<20}"
        f"{'Duplicate Rate@5':<20}"
    )

    print(header)
    print("-" * 125)

    for penalty in PENALTY_VALUES:

        metrics = aggregate_results[penalty]

        print(
            f"{penalty:<10.2f}"
            f"{metrics['Complete Evidence@3']:<15.4f}"
            f"{metrics['Mean Gold Evidence Rank']:<18.4f}"
            f"{metrics['Unique Sources@5']:<20.4f}"
            f"{metrics['Duplicate Source Rate@5']:<20.4f}"
        )

    # --------------------------------------------------------
    # F. Penalty 0.0 vs Penalty 0.5
    # --------------------------------------------------------

    zero_ids = experiment_results[0.0]["retrieved_ids"]
    half_ids = experiment_results[0.5]["retrieved_ids"]

    same_count = sum(
        1
        for a, b in zip(zero_ids, half_ids)
        if a == b
    )

    print("\n" + "=" * 85)
    print("PENALTY COMPARISON DIAGNOSTICS")
    print("=" * 85)

    print(
        f"Penalty 0.0 vs 0.5 identical Top-5: "
        f"{same_count}/{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(
        "\nNote: Penalty 0.0 is the no-source-penalty "
        "Greedy baseline."
    )

    print("\nChromaDB data was not modified.")
    print("=" * 85)
    print("Day 09-21 Evaluation Completed.")
    print("=" * 85)


if __name__ == "__main__":
    main()
