
"""
比较三种方法：
1. Vector Search
2. Hybrid Search + BGE Reranker
3. Hybrid Search + Greedy Evidence Coverage

Day 09-19 改进：
1. 增加子问题 Reranker Score 阈值。
2. 每个子问题只提名排名第一的候选。
3. 如果不同子问题提名同一文档，不自动选择第二名。
4. 未通过阈值或发生重复选择时，输出诊断警告。
5. 保留 RRF 补充机制。

注意：
- Gold IDs 仅用于离线评估，不参与排序选择。
- 所有检索方法使用 Top-5 结果计算指标。
- 子问题分别对同一组 Hybrid Candidates 进行 Reranker 排序。
- Reranker Score 是模型原始排序分数，不是概率。
- MIN_RERANK_SCORE 是当前实验使用的启发式阈值，
  需要在更大的验证集上进一步校准。
- 不修改、不删除、不覆盖 ChromaDB 数据。
"""

from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore
from rag.reranker import BGEReranker

from evaluation.multi_evidence_dataset import (
    MULTI_EVIDENCE_DATASET
)

from evaluation.metrics import evaluate_metrics


# ============================================================
# 1. Experiment Configuration
# ============================================================

TOP_K = 5
CANDIDATE_K = 10
RRF_K = 60

# 子问题第一名候选的最低 Reranker Score
# 注意：这是实验启发式阈值，不是概率。
MIN_RERANK_SCORE = 0.90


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
# 3. Helper Functions
# ============================================================

def get_vector_ids(vector_results):
    """提取 Chroma Vector Search 返回的 Chunk IDs。"""

    ids = vector_results.get("ids", [])

    if ids and isinstance(ids[0], list):
        return ids[0]

    return ids


def get_item_ids(results):
    """提取普通候选列表中的 Chunk IDs。"""

    return [
        item.get("id")
        for item in results
        if item.get("id") is not None
    ]


def get_gold_ranks(results, gold_ids):
    """计算所有 Gold Evidence 的排名。"""

    rank_map = {
        item_id: rank
        for rank, item_id in enumerate(
            get_item_ids(results),
            start=1
        )
    }

    return [
        rank_map.get(gold_id)
        for gold_id in gold_ids
    ]


def calculate_complete_at_k(ranks, k):
    """检查所有 Gold Evidence 是否都进入 Top-K。"""

    return all(
        rank is not None and rank <= k
        for rank in ranks
    )


def print_question_results(
    question_id,
    method_name,
    results,
    gold_ids
):
    """打印单题的检索结果。"""

    ranks = get_gold_ranks(results, gold_ids)

    print("\n" + "-" * 75)
    print(f"{question_id} | {method_name}")
    print("-" * 75)

    print(f"Gold Ranks: {ranks}")

    for k in [1, 3, 5]:
        result = calculate_complete_at_k(ranks, k)

        print(
            f"Complete@{k}: "
            f"{'Yes' if result else 'No'}"
        )

    print("\nTop Retrieved Documents:")

    for rank, item in enumerate(
        results[:TOP_K],
        start=1
    ):
        doc_id = item.get("id")
        metadata = item.get("metadata", {})
        source = metadata.get("source", "Unknown")

        marker = (
            " [GOLD]"
            if doc_id in gold_ids
            else ""
        )

        print(f"{rank}. {source}{marker}")

        if "rerank_score" in item:
            print(
                f"   Rerank Score: "
                f"{item['rerank_score']:.6f}"
            )

        if "coverage_score" in item:
            print(
                f"   Coverage Score: "
                f"{item['coverage_score']:.6f}"
            )

        if "covered_by" in item:
            print(
                f"   Covered By: "
                f"{item['covered_by']}"
            )


def print_aggregate_metrics(
    method_name,
    all_retrieved_ids,
    all_relevant_ids
):
    """打印五道题的总体评估指标。"""

    metrics = evaluate_metrics(
        all_retrieved_ids,
        all_relevant_ids
    )

    print("\n" + "=" * 75)
    print(method_name)
    print("=" * 75)

    for metric_name, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric_name}: {value:.4f}")
        else:
            print(f"{metric_name}: {value}")

    return metrics


# ============================================================
# 4. Greedy Evidence Coverage
# ============================================================

def greedy_evidence_coverage(
    candidates,
    subquery_rankings,
    min_rerank_score=MIN_RERANK_SCORE
):
    """
    Greedy Evidence Coverage - Day 09-19

    第一阶段：
    每个子问题只提名自己的第一名候选。
    只有分数达到阈值才允许选择。

    如果两个子问题提名同一文档：
    不自动选择第二名，避免把不相关的第二名
    错误地标记为该子问题的证据。

    第二阶段：
    使用子问题排名的 RRF 分数补充剩余候选。

    重要：
    本函数不读取 Gold IDs。
    """

    print("\nSelection Configuration:")
    print(
        f"Minimum Reranker Score: "
        f"{min_rerank_score:.4f}"
    )

    # --------------------------------------------------------
    # A. 计算子问题排名的 RRF 分数
    # --------------------------------------------------------

    coverage_scores = {}

    for results in subquery_rankings.values():

        for rank, item in enumerate(
            results,
            start=1
        ):
            doc_id = item.get("id")

            if doc_id is None:
                continue

            coverage_scores.setdefault(
                doc_id,
                0.0
            )

            coverage_scores[doc_id] += (
                1.0 / (RRF_K + rank)
            )

    # --------------------------------------------------------
    # B. 建立候选文档映射
    # --------------------------------------------------------

    candidate_map = {
        item.get("id"): item
        for item in candidates
        if item.get("id") is not None
    }

    selected_ids = set()
    selected_results = []

    # --------------------------------------------------------
    # C. 第一阶段：每个子问题只检查第一名
    # --------------------------------------------------------

    print("\n" + "-" * 75)
    print("STAGE 1: SUBQUERY TOP-1 SELECTION")
    print("-" * 75)

    for subquery_name, results in subquery_rankings.items():

        # 没有候选结果
        if not results:
            print(
                f"WARNING: {subquery_name} "
                "没有可用候选结果"
            )
            continue

        # 只检查排名第一的候选
        top_item = results[0]

        doc_id = top_item.get("id")

        rerank_score = top_item.get(
            "rerank_score"
        )

        # 检查候选 ID
        if doc_id is None:
            print(
                f"WARNING: {subquery_name} "
                "第一名没有有效 Chunk ID"
            )
            continue

        # 检查候选是否存在于原始候选集
        if doc_id not in candidate_map:
            print(
                f"WARNING: {subquery_name} "
                "第一名不在原始候选集中"
            )
            continue

        # 检查 Reranker Score
        if rerank_score is None:
            print(
                f"WARNING: {subquery_name} "
                "没有 Reranker Score，跳过选择"
            )
            continue

        rerank_score = float(rerank_score)

        source = candidate_map[doc_id].get(
            "metadata", {}
        ).get("source", "Unknown")

        print(f"\n{subquery_name}")
        print(f"Top-1 Source: {source}")
        print(
            f"Reranker Score: "
            f"{rerank_score:.6f}"
        )

        # ----------------------------------------------------
        # 阈值检查
        # ----------------------------------------------------

        if rerank_score < min_rerank_score:
            print(
                "Selection: REJECTED "
                "(Below Minimum Score)"
            )

            print(
                f"Required Score: "
                f"{min_rerank_score:.6f}"
            )

            continue

        # ----------------------------------------------------
        # 重复候选检查
        # ----------------------------------------------------

        if doc_id in selected_ids:
            print(
                "Selection: REJECTED "
                "(Duplicate Candidate)"
            )

            print(
                "Reason: Another sub-question "
                "has already selected this document."
            )

            print(
                "The algorithm will not automatically "
                "select the second-ranked candidate."
            )

            continue

        # ----------------------------------------------------
        # 正式加入选择结果
        # ----------------------------------------------------

        result = candidate_map[doc_id].copy()

        result["coverage_score"] = (
            coverage_scores.get(doc_id, 0.0)
        )

        result["covered_by"] = subquery_name

        result["selection_rerank_score"] = (
            rerank_score
        )

        selected_ids.add(doc_id)
        selected_results.append(result)

        print("Selection: ACCEPTED")

    # --------------------------------------------------------
    # D. 第二阶段：RRF 补充剩余候选
    # --------------------------------------------------------

    print("\n" + "-" * 75)
    print("STAGE 2: RRF SUPPLEMENT")
    print("-" * 75)

    remaining_results = []

    for doc_id, score in coverage_scores.items():

        if doc_id in selected_ids:
            continue

        if doc_id not in candidate_map:
            continue

        result = candidate_map[doc_id].copy()

        result["coverage_score"] = score
        result["covered_by"] = "RRF Supplement"

        remaining_results.append(result)

    remaining_results.sort(
        key=lambda item: item["coverage_score"],
        reverse=True
    )

    print(
        f"Selected in Stage 1: "
        f"{len(selected_results)}"
    )

    print(
        f"RRF Supplement Candidates: "
        f"{len(remaining_results)}"
    )

    # --------------------------------------------------------
    # E. 合并结果
    # --------------------------------------------------------

    final_results = (
        selected_results + remaining_results
    )

    return final_results


# ============================================================
# 5. Main Evaluation
# ============================================================

def main():

    print("=" * 75)
    print("Day 09-19 Multi-Evidence Coverage Evaluation")
    print("=" * 75)

    print("\nExperiment Configuration:")
    print(f"TOP_K: {TOP_K}")
    print(f"CANDIDATE_K: {CANDIDATE_K}")
    print(f"RRF_K: {RRF_K}")
    print(
        f"MIN_RERANK_SCORE: "
        f"{MIN_RERANK_SCORE}"
    )

    # --------------------------------------------------------
    # 初始化模型和数据库
    # --------------------------------------------------------

    embedding = LocalEmbedding()
    vector_store = ChromaVectorStore()
    reranker = BGEReranker()

    # --------------------------------------------------------
    # 三种方法的评估结果
    # --------------------------------------------------------

    all_vector_ids = []
    all_reranker_ids = []
    all_greedy_ids = []

    all_relevant_ids = []

    # 记录候选召回情况
    candidate_recall_count = 0

    # ========================================================
    # 逐题评估
    # ========================================================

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

        missing_ids = (
            set(gold_ids) - candidate_ids
        )

        print(
            f"\nHybrid Candidate Count: "
            f"{len(candidates)}"
        )

        if missing_ids:
            print(
                "WARNING: Candidate Recall FAILED"
            )

            for missing_id in missing_ids:
                print(f"Missing Gold ID: {missing_id}")

        else:
            candidate_recall_count += 1
            print("Candidate Recall: PASS")

        # ----------------------------------------------------
        # C. Hybrid + BGE Reranker
        # ----------------------------------------------------

        baseline_results = reranker.rerank(
            query=question,
            documents=candidates,
            top_k=TOP_K
        )

        all_reranker_ids.append(
            get_item_ids(baseline_results)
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

        sub_questions = SUB_QUESTIONS[question_id]

        subquery_rankings = {}

        print("\n" + "=" * 75)
        print("QUERY DECOMPOSITION")
        print("=" * 75)

        for sub_question in sub_questions:

            subquery_name = sub_question["name"]
            subquery_text = sub_question["question"]

            print(f"\n{subquery_name}")
            print(f"Query: {subquery_text}")

            # 每个子问题对同一组 Hybrid Candidates
            # 独立进行 Reranker 排序。
            subquery_results = reranker.rerank(
                query=subquery_text,
                documents=candidates,
                top_k=None
            )

            subquery_rankings[
                subquery_name
            ] = subquery_results

            print("\nTop 3:")

            for rank, result in enumerate(
                subquery_results[:3],
                start=1
            ):
                source = result.get(
                    "metadata", {}
                ).get("source", "Unknown")

                score = result.get(
                    "rerank_score"
                )

                if score is not None:
                    print(
                        f"  {rank}. {source} "
                        f"| Score: {score:.6f}"
                    )
                else:
                    print(
                        f"  {rank}. {source} "
                        "| Score: N/A"
                    )

        # ----------------------------------------------------
        # E. Greedy Evidence Coverage
        # ----------------------------------------------------

        print("\n" + "=" * 75)
        print("GREEDY EVIDENCE COVERAGE")
        print("=" * 75)

        greedy_results = greedy_evidence_coverage(
            candidates=candidates,
            subquery_rankings=subquery_rankings,
            min_rerank_score=MIN_RERANK_SCORE
        )

        greedy_results = greedy_results[:TOP_K]

        all_greedy_ids.append(
            get_item_ids(greedy_results)
        )

        print_question_results(
            question_id,
            "HYBRID + GREEDY EVIDENCE COVERAGE",
            greedy_results,
            gold_ids
        )

    # ========================================================
    # 6. Aggregate Metrics
    # ========================================================

    print("\n\n" + "#" * 75)
    print("DAY 09-19 AGGREGATE EVALUATION")
    print("#" * 75)

    print(
        f"\nCandidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    vector_metrics = print_aggregate_metrics(
        "METHOD 1: VECTOR SEARCH",
        all_vector_ids,
        all_relevant_ids
    )

    reranker_metrics = print_aggregate_metrics(
        "METHOD 2: HYBRID + BGE RERANKER",
        all_reranker_ids,
        all_relevant_ids
    )

    greedy_metrics = print_aggregate_metrics(
        "METHOD 3: HYBRID + GREEDY EVIDENCE COVERAGE",
        all_greedy_ids,
        all_relevant_ids
    )

    # ========================================================
    # 7. Complete Evidence Comparison
    # ========================================================

    print("\n" + "=" * 75)
    print("COMPLETE EVIDENCE COMPARISON")
    print("=" * 75)

    methods = [
        ("Vector Search", all_vector_ids),
        ("Hybrid + Reranker", all_reranker_ids),
        ("Greedy Evidence Coverage", all_greedy_ids),
    ]

    print(
        f"{'Method':<32}"
        f"{'Complete@1':<15}"
        f"{'Complete@3':<15}"
        f"{'Complete@5':<15}"
    )

    print("-" * 75)

    for method_name, retrieved_lists in methods:

        complete_counts = {
            1: 0,
            3: 0,
            5: 0,
        }

        for retrieved_ids, relevant_ids in zip(
            retrieved_lists,
            all_relevant_ids
        ):

            ranks = get_gold_ranks(
                [
                    {"id": doc_id}
                    for doc_id in retrieved_ids
                ],
                relevant_ids
            )

            for k in [1, 3, 5]:

                if calculate_complete_at_k(
                    ranks,
                    k
                ):
                    complete_counts[k] += 1

        print(
            f"{method_name:<32}"
            f"{complete_counts[1]}/5{'':<10}"
            f"{complete_counts[3]}/5{'':<10}"
            f"{complete_counts[5]}/5"
        )

    # ========================================================
    # 8. Final Summary
    # ========================================================

    print("\n" + "=" * 75)
    print("DAY 09-19 EXPERIMENT SUMMARY")
    print("=" * 75)

    print(
        "Candidate Recall: "
        f"{candidate_recall_count}/"
        f"{len(MULTI_EVIDENCE_DATASET)}"
    )

    print(
        "Greedy Complete Evidence@3: "
        f"{greedy_metrics.get('Complete Evidence@3')}"
    )

    print(
        "Greedy Mean Gold Evidence Rank: "
        f"{greedy_metrics.get('Mean Gold Evidence Rank')}"
    )

    print(
        f"Minimum Reranker Score: "
        f"{MIN_RERANK_SCORE}"
    )

    print("\nChromaDB data was not modified.")

    print("=" * 75)
    print("Day 09-19 Evaluation Completed.")
    print("=" * 75)


if __name__ == "__main__":
    main()
