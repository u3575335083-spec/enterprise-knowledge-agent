
"""
对比四种检索策略：

1. Vector Search
2. Hybrid + BGE Reranker
3. Greedy Evidence Coverage
4. Source-aware Greedy Evidence Coverage

Source-aware Greedy:
- 第一阶段：每个子问题选择自己的 Top-1。
- 第二阶段：根据多子问题 RRF 分数补充候选。
- 对重复来源施加软惩罚，而不是硬性删除。
- 保留同一来源的不同 Chunk，避免损失必要证据。

Gold IDs 只用于离线评估，不参与候选选择。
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


# ============================================================
# 1. Configuration
# ============================================================

TOP_K = 5
CANDIDATE_K = 10
RRF_K = 60

# Source-aware 软惩罚系数。
# 越大，越倾向于选择尚未出现过的来源。
# 这是实验参数，不是概率。
SOURCE_DIVERSITY_PENALTY = 0.5


# ============================================================
# 2. Query Decomposition
# ============================================================

SUB_QUESTIONS = {
    "ME01": [
        {
            "name": "Q1：海外派遣补贴",
            "question": (
                "正式长期海外派遣员工每月可以获得多少补贴？"
                "补贴从什么时候开始计算？"
            ),
        },
        {
            "name": "Q2：季度绩效奖金",
            "question": (
                "员工的季度绩效奖金根据什么考核结果确定或发放？"
            ),
        },
    ],

    "ME02": [
        {
            "name": "Q1：短期海外商务差旅",
            "question": (
                "员工短期海外商务差旅属于什么性质？"
                "可以申请哪些差旅费用或报销？"
            ),
        },
        {
            "name": "Q2：正式长期海外派遣",
            "question": (
                "正式长期海外派遣员工每月享有什么补贴？"
                "补贴金额和起算时间是什么？"
            ),
        },
    ],

    "ME03": [
        {
            "name": "Q1：考勤与派遣补贴",
            "question": (
                "员工考勤记录是否直接决定海外派遣资格"
                "或海外派遣补贴金额？"
            ),
        },
        {
            "name": "Q2：派遣补贴起算时间",
            "question": (
                "海外派遣补贴从哪一天开始计算？"
            ),
        },
    ],

    "ME04": [
        {
            "name": "Q1：员工手册年假",
            "question": (
                "员工手册规定员工每年享有多少天带薪年假？"
            ),
        },
        {
            "name": "Q2：测试用休假制度",
            "question": (
                "测试用休假制度规定员工申请休假前"
                "需要提交什么申请？由谁审批？"
            ),
        },
    ],

    "ME05": [
        {
            "name": "Q1：员工手册病假证明",
            "question": (
                "员工手册对员工申请病假时需要提供"
                "哪些证明材料作出了什么规定？"
            ),
        },
        {
            "name": "Q2：测试用休假制度",
            "question": (
                "测试用休假制度对病假证明材料、"
                "休假申请提交和负责人审批有什么要求？"
            ),
        },
    ],
}


# ============================================================
# 3. Basic Helpers
# ============================================================

def get_vector_ids(vector_results):
    ids = vector_results.get("ids", [])

    if ids and isinstance(ids[0], list):
        return ids[0]

    return ids


def get_item_ids(results):
    return [
        item.get("id")
        for item in results
        if item.get("id") is not None
    ]


def get_gold_ranks(results, gold_ids):
    rank_map = {
        doc_id: rank
        for rank, doc_id in enumerate(
            get_item_ids(results),
            start=1
        )
    }

    return [
        rank_map.get(gold_id)
        for gold_id in gold_ids
    ]


def complete_at_k(ranks, k):
    return all(
        rank is not None and rank <= k
        for rank in ranks
    )


def get_source(item):
    metadata = item.get("metadata") or {}

    return metadata.get("source", "Unknown")


def get_chunk_index(item):
    metadata = item.get("metadata") or {}

    return metadata.get("chunk_index", "Unknown")


def get_short_id(item):
    doc_id = item.get("id")

    if isinstance(doc_id, str):
        return doc_id[:16]

    return "Unknown"


# ============================================================
# 4. Diagnostics
# ============================================================

def print_chunk_diagnostics(
    results,
    gold_ids,
    title
):
    print("\n" + "-" * 75)
    print(title)
    print("-" * 75)

    source_counts = Counter()

    for rank, item in enumerate(
        results[:TOP_K],
        start=1
    ):
        doc_id = item.get("id")
        source = get_source(item)
        chunk_index = get_chunk_index(item)

        is_gold = doc_id in gold_ids

        source_counts[source] += 1

        print(
            f"{rank}. "
            f"Source={source} | "
            f"Chunk Index={chunk_index} | "
            f"ID={get_short_id(item)} | "
            f"Gold={'Yes' if is_gold else 'No'}"
        )

        if "rerank_score" in item:
            print(
                f"   Reranker Score: "
                f"{item['rerank_score']:.6f}"
            )

        if "coverage_score" in item:
            print(
                f"   Coverage Score: "
                f"{item['coverage_score']:.6f}"
            )

    print("\nSource Distribution:")

    for source, count in source_counts.items():
        print(f"  {source}: {count} chunk(s)")


def print_question_results(
    question_id,
    method_name,
    results,
    gold_ids
):
    ranks = get_gold_ranks(results, gold_ids)

    print("\n" + "=" * 75)
    print(f"{question_id} | {method_name}")
    print("=" * 75)

    print(f"Gold Ranks: {ranks}")

    for k in [1, 3, 5]:
        print(
            f"Complete@{k}: "
            f"{'Yes' if complete_at_k(ranks, k) else 'No'}"
        )

    print_chunk_diagnostics(
        results,
        gold_ids,
        "Chunk-level Diagnostics"
    )


# ============================================================
# 5. RRF Coverage Scores
# ============================================================

def calculate_coverage_scores(
    subquery_rankings
):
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
# 6. Original Greedy Evidence Coverage
# ============================================================

def greedy_evidence_coverage(
    candidates,
    subquery_rankings
):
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

    print("\nSTAGE 1: SUBQUERY TOP-1")

    for subquery_name, results in subquery_rankings.items():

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

        result["covered_by"] = subquery_name

        selected_ids.add(doc_id)
        selected_results.append(result)

        print(
            f"{subquery_name}: "
            f"{get_source(result)}"
        )

    remaining = []

    for doc_id, score in coverage_scores.items():

        if doc_id in selected_ids:
            continue

        if doc_id not in candidate_map:
            continue

        result = candidate_map[doc_id].copy()

        result["coverage_score"] = score
        result["covered_by"] = "RRF Supplement"

        remaining.append(result)

    remaining.sort(
        key=lambda item: item["coverage_score"],
        reverse=True
    )

    return selected_results + remaining


# ============================================================
# 7. Source-aware Greedy Evidence Coverage
# ============================================================

def source_aware_greedy(
    candidates,
    subquery_rankings,
    source_penalty=SOURCE_DIVERSITY_PENALTY
):
    """
    Source-aware Greedy:

    Stage 1:
        每个子问题选择自己的 Top-1。

    Stage 2:
        对剩余候选计算：

        adjusted_score =
            RRF_score / (1 + penalty * source_count)

    source_count:
        当前结果中该 source 已出现的次数。

    注意：
        不会硬性删除重复来源。
        同一来源的不同 Chunk 仍然可以被选中。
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

    print("\nSTAGE 1: SUBQUERY TOP-1")

    for subquery_name, results in subquery_rankings.items():

        if not results:
            continue

        top_item = results[0]
        doc_id = top_item.get("id")

        if (
            doc_id is None
            or doc_id not in candidate_map
            or doc_id in selected_ids
        ):
            print(
                f"Skipped duplicate or invalid candidate: "
                f"{subquery_name}"
            )
            continue

        result = candidate_map[doc_id].copy()

        result["coverage_score"] = (
            coverage_scores.get(doc_id, 0.0)
        )

        result["covered_by"] = subquery_name

        selected_ids.add(doc_id)
        selected_results.append(result)

        source_counts[get_source(result)] += 1

        print(
            f"Selected: {get_source(result)} | "
            f"Chunk={get_chunk_index(result)}"
        )

    # --------------------------------------------------------
    # Stage 2: Source-aware Supplement
    # --------------------------------------------------------

    print("\nSTAGE 2: SOURCE-AWARE SUPPLEMENT")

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
            source = get_source(item)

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

        result["covered_by"] = (
            "Source-aware RRF Supplement"
        )

        source = get_source(result)

        selected_ids.add(best_id)
        selected_results.append(result)

        source_counts[source] += 1

        remaining_ids.remove(best_id)

        print(
            f"Selected: {source} | "
            f"Chunk={get_chunk_index(result)} | "
            f"Adjusted Score={best_score:.6f}"
        )

    return selected_results


# ============================================================
# 8. Aggregate Metrics
# ============================================================

def print_aggregate_metrics(
    method_name,
    retrieved_lists,
    relevant_lists
):
    metrics = evaluate_metrics(
        retrieved_lists,
        relevant_lists
    )

    print("\n" + "=" * 75)
    print(method_name)
    print("=" * 75)

    for name, value in metrics.items():

        if isinstance(value, float):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")

    return metrics


# ============================================================
# 9. Main
# ============================================================

def main():

    print("=" * 75)
    print("Day 09-20 Source-aware Evidence Coverage Evaluation")
    print("=" * 75)

    print("\nConfiguration:")
    print(f"TOP_K: {TOP_K}")
    print(f"CANDIDATE_K: {CANDIDATE_K}")
    print(f"RRF_K: {RRF_K}")
    print(
        "SOURCE_DIVERSITY_PENALTY: "
        f"{SOURCE_DIVERSITY_PENALTY}"
    )

    embedding = LocalEmbedding()
    vector_store = ChromaVectorStore()
    reranker = BGEReranker()

    all_vector_ids = []
    all_baseline_ids = []
    all_greedy_ids = []
    all_source_aware_ids = []

    all_relevant_ids = []

    candidate_recall_count = 0

    for item in MULTI_EVIDENCE_DATASET:

        question_id = item["id"]
        question = item["question"]
        gold_ids = item["relevant_chunk_ids"]

        all_relevant_ids.append(set(gold_ids))

        print("\n\n" + "#" * 75)
        print(f"{question_id}: {question}")
        print("#" * 75)

        # ----------------------------------------------------
        # A. Vector Search
        # ----------------------------------------------------

        query_embedding = embedding.embed_query(
            question
        )

        vector_results = vector_store.search(
            query_embedding=query_embedding,
            top_k=TOP_K
        )

        vector_ids = get_vector_ids(
            vector_results
        )[:TOP_K]

        all_vector_ids.append(vector_ids)

        # ----------------------------------------------------
        # B. Hybrid Search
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
        # C. Hybrid + Reranker
        # ----------------------------------------------------

        baseline_results = reranker.rerank(
            query=question,
            documents=candidates,
            top_k=TOP_K
        )

        baseline_ids = get_item_ids(
            baseline_results
        )

        all_baseline_ids.append(
            baseline_ids
        )

        print_question_results(
            question_id,
            "HYBRID + BGE RERANKER",
            baseline_results,
            gold_ids
        )

        # ----------------------------------------------------
        # D. Query Decomposition
        # ----------------------------------------------------

        subquery_rankings = {}

        for sub_question in SUB_QUESTIONS[question_id]:

            name = sub_question["name"]
            query = sub_question["question"]

            print(f"\nSubquery: {name}")
            print(f"Query: {query}")

            results = reranker.rerank(
                query=query,
                documents=candidates,
                top_k=None
            )

            subquery_rankings[name] = results

            print("\nSubquery Top 3:")

            for rank, result in enumerate(
                results[:3],
                start=1
            ):
                print(
                    f"{rank}. {get_source(result)} | "
                    f"Chunk={get_chunk_index(result)} | "
                    f"ID={get_short_id(result)} | "
                    f"Score={result['rerank_score']:.6f}"
                )

        # ----------------------------------------------------
        # E. Original Greedy
        # ----------------------------------------------------

        greedy_results = greedy_evidence_coverage(
            candidates,
            subquery_rankings
        )[:TOP_K]

        greedy_ids = get_item_ids(
            greedy_results
        )

        all_greedy_ids.append(
            greedy_ids
        )

        print_question_results(
            question_id,
            "GREEDY EVIDENCE COVERAGE",
            greedy_results,
            gold_ids
        )

        # ----------------------------------------------------
        # F. Source-aware Greedy
        # ----------------------------------------------------

        source_aware_results = source_aware_greedy(
            candidates,
            subquery_rankings
        )[:TOP_K]

        source_aware_ids = get_item_ids(
            source_aware_results
        )

        all_source_aware_ids.append(
            source_aware_ids
        )

        print_question_results(
            question_id,
            "SOURCE-AWARE GREEDY",
            source_aware_results,
            gold_ids
        )

    # ========================================================
    # Aggregate Results
    # ========================================================

    print("\n\n" + "#" * 75)
    print("DAY 09-20 AGGREGATE RESULTS")
    print("#" * 75)

    print(
        f"\nCandidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print_aggregate_metrics(
        "METHOD 1: VECTOR SEARCH",
        all_vector_ids,
        all_relevant_ids
    )

    print_aggregate_metrics(
        "METHOD 2: HYBRID + BGE RERANKER",
        all_baseline_ids,
        all_relevant_ids
    )

    print_aggregate_metrics(
        "METHOD 3: GREEDY EVIDENCE COVERAGE",
        all_greedy_ids,
        all_relevant_ids
    )

    source_metrics = print_aggregate_metrics(
        "METHOD 4: SOURCE-AWARE GREEDY",
        all_source_aware_ids,
        all_relevant_ids
    )

    # --------------------------------------------------------
    # Complete Evidence Summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("COMPLETE EVIDENCE SUMMARY")
    print("=" * 75)

    methods = [
        ("Vector Search", all_vector_ids),
        ("Hybrid + Reranker", all_baseline_ids),
        ("Greedy Coverage", all_greedy_ids),
        ("Source-aware Greedy", all_source_aware_ids),
    ]

    print(
        f"{'Method':<30}"
        f"{'Complete@1':<15}"
        f"{'Complete@3':<15}"
        f"{'Complete@5':<15}"
    )

    for name, retrieved_lists in methods:

        counts = {1: 0, 3: 0, 5: 0}

        for retrieved, relevant in zip(
            retrieved_lists,
            all_relevant_ids
        ):

            ranks = get_gold_ranks(
                [
                    {"id": doc_id}
                    for doc_id in retrieved
                ],
                relevant
            )

            for k in [1, 3, 5]:

                if complete_at_k(ranks, k):
                    counts[k] += 1

        print(
            f"{name:<30}"
            f"{counts[1]}/5{'':<10}"
            f"{counts[3]}/5{'':<10}"
            f"{counts[5]}/5"
        )

    print("\nChromaDB data was not modified.")

    print("=" * 75)
    print("Day 09-20 Evaluation Completed.")
    print("=" * 75)


if __name__ == "__main__":
    main()
