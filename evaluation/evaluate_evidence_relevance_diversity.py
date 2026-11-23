
"""
Day 09-23
Evidence Relevance and Source Diversity Trade-off Analysis

比较：
1. Original Greedy Evidence Coverage
2. Source-aware Greedy, Penalty=0.25

分析：
- Gold Evidence Preservation
- Complete Gold Coverage
- Gold Evidence Rank Shift
- Non-Gold Source Diversity
- Non-Gold Duplicate Source Rate

每道题只执行一次：
- Embedding
- Hybrid Search
- Subquery Reranking

不同策略复用相同候选和子问题排序。

只读取 ChromaDB，不修改数据库。
"""

from collections import Counter

from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore
from rag.reranker import BGEReranker

from evaluation.multi_evidence_dataset import (
    MULTI_EVIDENCE_DATASET
)

from evaluation.evaluate_source_aware_coverage import (
    SUB_QUESTIONS,
    CANDIDATE_K,
    get_item_ids,
    greedy_evidence_coverage,
)

from evaluation.evaluate_source_diversity_ablation import (
    source_aware_greedy,
)


# ============================================================
# 1. Configuration
# ============================================================

TOP_K_VALUES = [3, 5, 7]

SOURCE_DIVERSITY_PENALTY = 0.25


# ============================================================
# 2. Basic Helpers
# ============================================================

def get_source(item):
    """
    从检索结果中获取来源文件名。
    """

    metadata = item.get("metadata", {})

    source = metadata.get("source")

    if source:
        return source

    # 缺少 source 时使用独立 ID，避免错误合并来源
    return f"unknown:{item.get('id', 'unknown')}"


def get_result_id(item):
    """
    获取单条检索结果的 Chunk ID。
    """

    return item.get("id")


def build_rank_map(results):
    """
    构建 Chunk ID -> 排名映射。

    排名从 1 开始。
    """

    rank_map = {}

    for rank, item in enumerate(results, start=1):

        chunk_id = get_result_id(item)

        if chunk_id is not None:
            rank_map[chunk_id] = rank

    return rank_map


def get_gold_rank_shift(
    baseline_results,
    source_aware_results,
    gold_ids
):
    """
    计算每个 Gold Evidence 的排名变化。

    Rank Shift:
        Source-aware Rank - Baseline Rank

    负数：排名提前
    正数：排名下降
    0：排名不变

    所有排名基于完整候选排序，而不是截断后的 Top-K。
    """

    baseline_rank_map = build_rank_map(
        baseline_results
    )

    source_aware_rank_map = build_rank_map(
        source_aware_results
    )

    shifts = []

    for gold_id in gold_ids:

        baseline_rank = baseline_rank_map.get(
            gold_id
        )

        source_aware_rank = source_aware_rank_map.get(
            gold_id
        )

        if (
            baseline_rank is None
            or source_aware_rank is None
        ):
            continue

        shifts.append({
            "chunk_id": gold_id,
            "baseline_rank": baseline_rank,
            "source_aware_rank": source_aware_rank,
            "rank_shift": (
                source_aware_rank - baseline_rank
            ),
        })

    return shifts


# ============================================================
# 3. Gold Evidence Metrics
# ============================================================

def calculate_gold_metrics(
    results,
    gold_ids,
    k
):
    """
    计算指定 Top-K 下的 Gold Evidence 保留情况。

    Gold Evidence Preservation:
        Top-K 中命中的 Gold 数 / Gold 总数

    Complete Gold Coverage:
        是否所有 Gold 都在 Top-K 中
    """

    top_results = results[:k]

    retrieved_ids = set(
        get_item_ids(top_results)
    )

    gold_set = set(gold_ids)

    hit_count = len(
        retrieved_ids.intersection(gold_set)
    )

    total_gold = len(gold_set)

    preservation = (
        hit_count / total_gold
        if total_gold > 0
        else 0.0
    )

    complete_coverage = (
        hit_count == total_gold
        if total_gold > 0
        else False
    )

    return {
        "gold_hits": hit_count,
        "total_gold": total_gold,
        "preservation": preservation,
        "complete_coverage": complete_coverage,
    }


# ============================================================
# 4. Non-Gold Source Diversity
# ============================================================

def calculate_non_gold_source_metrics(
    results,
    gold_ids,
    k
):
    """
    只分析 Top-K 中的非 Gold 结果。

    Non-Gold Unique Sources:
        非 Gold 结果中的不同来源数量。

    Non-Gold Duplicate Rate:
        (非 Gold 结果数量 - 不同来源数量)
        / 非 Gold 结果数量。

    注意：
    这里衡量的是来源多样性，不代表非 Gold 文档没有价值。
    """

    top_results = results[:k]

    gold_set = set(gold_ids)

    non_gold_results = [
        item
        for item in top_results
        if get_result_id(item) not in gold_set
    ]

    sources = [
        get_source(item)
        for item in non_gold_results
    ]

    source_counts = Counter(sources)

    total_non_gold = len(non_gold_results)

    unique_sources = len(source_counts)

    duplicate_count = (
        total_non_gold - unique_sources
    )

    duplicate_rate = (
        duplicate_count / total_non_gold
        if total_non_gold > 0
        else 0.0
    )

    return {
        "non_gold_count": total_non_gold,
        "unique_sources": unique_sources,
        "duplicate_count": duplicate_count,
        "duplicate_rate": duplicate_rate,
        "source_counts": source_counts,
        "non_gold_results": non_gold_results,
    }


# ============================================================
# 5. Per-Question Diagnostics
# ============================================================

def print_gold_diagnostics(
    item,
    baseline_full,
    source_aware_full
):
    """
    打印每道题的 Gold Evidence 排名和变化。
    """

    question_id = item["id"]

    gold_ids = item["relevant_chunk_ids"]

    evidence_roles = item.get(
        "evidence_roles",
        {}
    )

    shifts = get_gold_rank_shift(
        baseline_full,
        source_aware_full,
        gold_ids
    )

    print("\nGold Evidence Rank Diagnostics:")

    for entry in shifts:

        chunk_id = entry["chunk_id"]

        role = evidence_roles.get(
            chunk_id,
            "No evidence role description"
        )

        shift = entry["rank_shift"]

        if shift < 0:
            status = "IMPROVED"
        elif shift > 0:
            status = "DEGRADED"
        else:
            status = "UNCHANGED"

        print(f"\n  Chunk ID: {chunk_id[:16]}...")

        print(
            f"  Evidence Role: {role}"
        )

        print(
            f"  Baseline Rank: "
            f"{entry['baseline_rank']}"
        )

        print(
            f"  Source-aware Rank: "
            f"{entry['source_aware_rank']}"
        )

        print(
            f"  Rank Shift: "
            f"{shift:+d} ({status})"
        )

    return shifts


def print_non_gold_diagnostics(
    results,
    gold_ids,
    k,
    method_name
):
    """
    打印指定方法 Top-K 中非 Gold 文档的来源。
    """

    metrics = calculate_non_gold_source_metrics(
        results,
        gold_ids,
        k
    )

    print(f"\n{method_name} | Top-{k} Non-Gold Analysis")

    print(
        f"  Non-Gold Count: "
        f"{metrics['non_gold_count']}"
    )

    print(
        f"  Non-Gold Unique Sources: "
        f"{metrics['unique_sources']}"
    )

    print(
        f"  Non-Gold Duplicate Rate: "
        f"{metrics['duplicate_rate']:.4f}"
    )

    for source, count in metrics["source_counts"].items():

        print(
            f"    {source}: {count}"
        )

    return metrics


# ============================================================
# 6. Aggregate Metrics
# ============================================================

def calculate_aggregate_metrics(question_results):
    """
    对问题进行宏平均。

    每道题权重相同，不让 Gold 数量较多的题目
    在汇总结果中获得更高权重。
    """

    total_questions = len(question_results)

    if total_questions == 0:
        return {}

    total_gold_hits = 0
    total_gold_references = 0

    complete_count = 0

    all_rank_shifts = []

    non_gold_unique_sum = 0
    non_gold_duplicate_rate_sum = 0

    for result in question_results:

        gold_metrics = result["gold_metrics"]

        total_gold_hits += gold_metrics["gold_hits"]

        total_gold_references += (
            gold_metrics["total_gold"]
        )

        if gold_metrics["complete_coverage"]:
            complete_count += 1

        all_rank_shifts.extend(
            result["rank_shifts"]
        )

        non_gold_metrics = result[
            "non_gold_metrics"
        ]

        non_gold_unique_sum += (
            non_gold_metrics["unique_sources"]
        )

        non_gold_duplicate_rate_sum += (
            non_gold_metrics["duplicate_rate"]
        )

    preservation = (
        total_gold_hits / total_gold_references
        if total_gold_references > 0
        else 0.0
    )

    complete_coverage = (
        complete_count / total_questions
    )

    mean_rank_shift = (
        sum(
            item["rank_shift"]
            for item in all_rank_shifts
        ) / len(all_rank_shifts)
        if all_rank_shifts
        else 0.0
    )

    mean_absolute_rank_shift = (
        sum(
            abs(item["rank_shift"])
            for item in all_rank_shifts
        ) / len(all_rank_shifts)
        if all_rank_shifts
        else 0.0
    )

    mean_non_gold_unique_sources = (
        non_gold_unique_sum / total_questions
    )

    mean_non_gold_duplicate_rate = (
        non_gold_duplicate_rate_sum
        / total_questions
    )

    return {
        "Gold Evidence Preservation": preservation,
        "Complete Gold Coverage": complete_coverage,
        "Mean Gold Rank Shift": mean_rank_shift,
        "Mean Absolute Gold Rank Shift": (
            mean_absolute_rank_shift
        ),
        "Mean Non-Gold Unique Sources": (
            mean_non_gold_unique_sources
        ),
        "Mean Non-Gold Duplicate Rate": (
            mean_non_gold_duplicate_rate
        ),
    }


def print_aggregate_metrics(
    method_name,
    question_results
):
    """
    打印聚合指标。
    """

    metrics = calculate_aggregate_metrics(
        question_results
    )

    print("\n" + "-" * 90)
    print(method_name)
    print("-" * 90)

    for name, value in metrics.items():

        print(
            f"{name}: {value:.4f}"
        )

    return metrics


# ============================================================
# 7. Main
# ============================================================

def main():

    print("=" * 100)
    print("Day 09-23 Evidence Relevance and Diversity Analysis")
    print("=" * 100)

    print("\nConfiguration:")
    print(f"TOP_K_VALUES: {TOP_K_VALUES}")
    print(f"CANDIDATE_K: {CANDIDATE_K}")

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

    # --------------------------------------------------------
    # Storage
    # --------------------------------------------------------

    experiment_results = {
        k: {
            "baseline": [],
            "source_aware": [],
        }
        for k in TOP_K_VALUES
    }

    candidate_recall_count = 0

    # --------------------------------------------------------
    # Process Questions
    # --------------------------------------------------------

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
        # 3. Subquery Reranking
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
        # 4. Generate Two Rankings
        # ----------------------------------------------------

        baseline_full = greedy_evidence_coverage(
            candidates,
            subquery_rankings
        )

        source_aware_full = source_aware_greedy(
            candidates=candidates,
            subquery_rankings=subquery_rankings,
            source_penalty=SOURCE_DIVERSITY_PENALTY
        )

        # ----------------------------------------------------
        # 5. Gold Rank Diagnostics
        # ----------------------------------------------------

        rank_shifts = print_gold_diagnostics(
            item,
            baseline_full,
            source_aware_full
        )

        # ----------------------------------------------------
        # 6. Evaluate Different Top-K Values
        # ----------------------------------------------------

        for k in TOP_K_VALUES:

            print("\n" + "=" * 85)

            print(
                f"{question_id} | TOP_K={k}"
            )

            print("=" * 85)

            # Gold metrics
            baseline_gold = calculate_gold_metrics(
                baseline_full,
                gold_ids,
                k
            )

            source_aware_gold = calculate_gold_metrics(
                source_aware_full,
                gold_ids,
                k
            )

            # Non-Gold source diversity
            baseline_non_gold = print_non_gold_diagnostics(
                baseline_full,
                gold_ids,
                k,
                "ORIGINAL GREEDY"
            )

            source_aware_non_gold = print_non_gold_diagnostics(
                source_aware_full,
                gold_ids,
                k,
                "SOURCE-AWARE GREEDY"
            )

            print("\nGold Preservation:")

            print(
                "  Baseline: "
                f"{baseline_gold['gold_hits']}/"
                f"{baseline_gold['total_gold']} "
                f"({baseline_gold['preservation']:.4f})"
            )

            print(
                "  Source-aware: "
                f"{source_aware_gold['gold_hits']}/"
                f"{source_aware_gold['total_gold']} "
                f"({source_aware_gold['preservation']:.4f})"
            )

            print(
                "  Baseline Complete: "
                f"{baseline_gold['complete_coverage']}"
            )

            print(
                "  Source-aware Complete: "
                f"{source_aware_gold['complete_coverage']}"
            )

            # Store baseline
            experiment_results[k]["baseline"].append({
                "gold_metrics": baseline_gold,
                "non_gold_metrics": baseline_non_gold,
                "rank_shifts": rank_shifts,
            })

            # Store source-aware
            experiment_results[k]["source_aware"].append({
                "gold_metrics": source_aware_gold,
                "non_gold_metrics": source_aware_non_gold,
                "rank_shifts": rank_shifts,
            })

    # ========================================================
    # 8. Aggregate Evaluation
    # ========================================================

    print("\n\n" + "#" * 100)

    print("DAY 09-23 AGGREGATE RESULTS")

    print("#" * 100)

    print(
        f"\nCandidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    aggregate_results = {}

    for k in TOP_K_VALUES:

        print("\n\n" + "=" * 100)

        print(f"TOP_K = {k}")

        print("=" * 100)

        baseline_metrics = print_aggregate_metrics(
            "ORIGINAL GREEDY",
            experiment_results[k]["baseline"]
        )

        source_aware_metrics = print_aggregate_metrics(
            "SOURCE-AWARE GREEDY",
            experiment_results[k]["source_aware"]
        )

        aggregate_results[k] = {
            "baseline": baseline_metrics,
            "source_aware": source_aware_metrics,
        }

    # ========================================================
    # 9. Final Comparison
    # ========================================================

    print("\n\n" + "=" * 150)

    print("DAY 09-23 FINAL COMPARISON")

    print("=" * 150)

    print(
        f"{'Top-K':<10}"
        f"{'Method':<24}"
        f"{'Gold Preserve':<18}"
        f"{'Complete Coverage':<20}"
        f"{'Mean Rank Shift':<18}"
        f"{'Non-Gold Sources':<20}"
        f"{'Non-Gold Dup Rate':<20}"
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
                f"{metrics['Gold Evidence Preservation']:<18.4f}"
                f"{metrics['Complete Gold Coverage']:<20.4f}"
                f"{metrics['Mean Gold Rank Shift']:<18.4f}"
                f"{metrics['Mean Non-Gold Unique Sources']:<20.4f}"
                f"{metrics['Mean Non-Gold Duplicate Rate']:<20.4f}"
            )

    # ========================================================
    # 10. Final Checks
    # ========================================================

    print("\n" + "=" * 100)

    print("FINAL CHECKS")

    print("=" * 100)

    print(
        f"Candidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(
        "\nChromaDB data was not modified."
    )

    print(
        "Day 09-23 Evaluation Completed."
    )

    print("=" * 100)


if __name__ == "__main__":

    main()
