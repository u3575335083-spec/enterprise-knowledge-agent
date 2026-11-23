
def recall_at_k(retrieved_ids, relevant_ids, k):
    """
    Recall@K:
    Top K 检索结果中命中的 Gold Evidence 数量
    除以全部 Gold Evidence 数量。
    支持一个问题对应多个 Gold Evidence。
    """
    if not relevant_ids:
        return 0.0

    top_k_ids = set(retrieved_ids[:k])
    relevant_ids = set(relevant_ids)

    hits = len(top_k_ids & relevant_ids)

    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Reciprocal Rank:
    第一个相关 Evidence 排名的倒数。
    如果没有找到相关 Evidence，则为 0。
    """
    relevant_ids = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(all_retrieved_ids, all_relevant_ids):
    """
    MRR:
    所有问题 Reciprocal Rank 的平均值。
    """
    if not all_retrieved_ids:
        return 0.0

    scores = []

    for retrieved_ids, relevant_ids in zip(
        all_retrieved_ids,
        all_relevant_ids
    ):
        scores.append(
            reciprocal_rank(retrieved_ids, relevant_ids)
        )

    return sum(scores) / len(scores)


def complete_evidence_at_k(retrieved_ids, relevant_ids, k):
    """
    Complete Evidence@K:
    判断 Top K 是否包含当前问题的全部 Gold Evidence。

    全部命中：1
    缺少任意一个：0
    """
    if not relevant_ids:
        return 0.0

    top_k_ids = set(retrieved_ids[:k])
    relevant_ids = set(relevant_ids)

    return 1.0 if relevant_ids.issubset(top_k_ids) else 0.0


def mean_gold_evidence_rank(retrieved_ids, relevant_ids):
    """
    Mean Gold Evidence Rank:
    当前问题所有 Gold Evidence 的平均排名。

    排名从 1 开始。
    未检索到的 Gold Evidence，按
    len(retrieved_ids) + 1 计入惩罚排名。

    例如：
    检索结果有 5 个，Gold Evidence 排名为 [1, 4]：

    Mean Gold Evidence Rank = (1 + 4) / 2 = 2.5

    如果其中一个 Gold Evidence 未出现，
    则将其排名按 6 计算。
    """
    if not relevant_ids:
        return 0.0

    rank_map = {
        chunk_id: rank
        for rank, chunk_id in enumerate(
            retrieved_ids,
            start=1
        )
    }

    missing_rank = len(retrieved_ids) + 1

    gold_ranks = [
        rank_map.get(chunk_id, missing_rank)
        for chunk_id in relevant_ids
    ]

    return sum(gold_ranks) / len(gold_ranks)


def evaluate_metrics(all_retrieved_ids, all_relevant_ids):
    """
    统一计算 RAG 检索评估指标：

    原有指标：
    - Recall@1
    - Recall@3
    - Recall@5
    - MRR

    新增指标：
    - Complete Evidence@1
    - Complete Evidence@3
    - Complete Evidence@5
    - Mean Gold Evidence Rank

    支持单个问题对应一个或多个 Gold Evidence。
    """

    # 检查评估数据数量
    if len(all_retrieved_ids) != len(all_relevant_ids):
        raise ValueError(
            f"评估数据数量不一致："
            f"检索结果 {len(all_retrieved_ids)} 条，"
            f"相关答案 {len(all_relevant_ids)} 条。"
        )

    # 空数据处理
    if not all_retrieved_ids:
        return {
            "Recall@1": 0.0,
            "Recall@3": 0.0,
            "Recall@5": 0.0,
            "MRR": 0.0,
            "Complete Evidence@1": 0.0,
            "Complete Evidence@3": 0.0,
            "Complete Evidence@5": 0.0,
            "Mean Gold Evidence Rank": 0.0,
        }

    recall_1 = []
    recall_3 = []
    recall_5 = []

    complete_1 = []
    complete_3 = []
    complete_5 = []

    gold_ranks = []

    for retrieved_ids, relevant_ids in zip(
        all_retrieved_ids,
        all_relevant_ids
    ):

        # Recall@K
        recall_1.append(
            recall_at_k(retrieved_ids, relevant_ids, 1)
        )

        recall_3.append(
            recall_at_k(retrieved_ids, relevant_ids, 3)
        )

        recall_5.append(
            recall_at_k(retrieved_ids, relevant_ids, 5)
        )

        # Complete Evidence@K
        complete_1.append(
            complete_evidence_at_k(
                retrieved_ids, relevant_ids, 1
            )
        )

        complete_3.append(
            complete_evidence_at_k(
                retrieved_ids, relevant_ids, 3
            )
        )

        complete_5.append(
            complete_evidence_at_k(
                retrieved_ids, relevant_ids, 5
            )
        )

        # Mean Gold Evidence Rank
        gold_ranks.append(
            mean_gold_evidence_rank(
                retrieved_ids, relevant_ids
            )
        )

    return {
        "Recall@1": sum(recall_1) / len(recall_1),
        "Recall@3": sum(recall_3) / len(recall_3),
        "Recall@5": sum(recall_5) / len(recall_5),

        "MRR": mean_reciprocal_rank(
            all_retrieved_ids,
            all_relevant_ids
        ),

        "Complete Evidence@1": (
            sum(complete_1) / len(complete_1)
        ),

        "Complete Evidence@3": (
            sum(complete_3) / len(complete_3)
        ),

        "Complete Evidence@5": (
            sum(complete_5) / len(complete_5)
        ),

        "Mean Gold Evidence Rank": (
            sum(gold_ranks) / len(gold_ranks)
        ),
    }
