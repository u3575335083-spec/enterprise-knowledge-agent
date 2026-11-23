
from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore
from rag.reranker import BGEReranker


ORIGINAL_QUESTION = (
    "正式长期海外派遣补贴与季度绩效奖金有什么区别？"
    "分别按照什么方式确定或发放？"
)

SUB_QUESTIONS = [
    {
        "name": "Q1：海外派遣补贴",
        "question": (
            "正式长期海外派遣员工每月可以获得多少补贴？"
            "补贴从什么时候开始计算？"
        ),
        "gold_id": (
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ),
    },
    {
        "name": "Q2：季度绩效奖金",
        "question": (
            "员工的季度绩效奖金根据什么考核结果确定或发放？"
        ),
        "gold_id": (
            "f715d2a933dfa22c56e0f865532c397b9bc5d11e2f92b3ebbba2fbf7ebd136fd"
        ),
    },
]

TOP_K = 5
RRF_K = 60


def get_gold_ranks(results, gold_ids):
    """返回 Gold Evidence 在排序结果中的排名。"""
    rank_map = {
        item.get("id"): rank
        for rank, item in enumerate(results, start=1)
    }

    return [
        rank_map.get(gold_id)
        for gold_id in gold_ids
    ]


def print_results(title, results, gold_ids):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    ranks = get_gold_ranks(results, gold_ids)

    print(f"Gold Ranks: {ranks}")

    for k in [1, 3, 5]:
        found = all(
            rank is not None and rank <= k
            for rank in ranks
        )
        print(f"Complete@{k}: {'Yes' if found else 'No'}")

    print("\nRetrieved Documents:")

    for rank, item in enumerate(results[:TOP_K], start=1):
        doc_id = item.get("id")
        metadata = item.get("metadata", {})
        source = metadata.get("source", "Unknown")

        marker = " [GOLD]" if doc_id in gold_ids else ""

        print(f"\n{rank}. {source}{marker}")
        print(f"   ID: {doc_id}")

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


def main():
    print("=" * 75)
    print("ME01 Multi-Evidence Coverage Reranking")
    print("=" * 75)

    # 1. 初始化
    embedding = LocalEmbedding()
    vector_store = ChromaVectorStore()
    reranker = BGEReranker()

    gold_ids = [
        item["gold_id"]
        for item in SUB_QUESTIONS
    ]

    # 2. 对原始问题执行一次 Hybrid Search
    query_embedding = embedding.embed_query(
        ORIGINAL_QUESTION
    )

    candidates = vector_store.hybrid_search(
        query=ORIGINAL_QUESTION,
        query_embedding=query_embedding,
        top_k=10,
        candidate_k=10
    )

    print(f"\nHybrid Candidates: {len(candidates)}")

    # 3. 检查候选集是否包含全部 Gold
    candidate_ids = {
        item.get("id")
        for item in candidates
    }

    missing_ids = set(gold_ids) - candidate_ids

    if missing_ids:
        print("\nERROR: Gold Evidence missing from candidates.")

        for doc_id in missing_ids:
            print(f"Missing ID: {doc_id}")

        return

    print("Candidate Recall Check: PASS")

    # 4. Baseline：原始问题直接 Rerank
    baseline_results = reranker.rerank(
        query=ORIGINAL_QUESTION,
        documents=candidates,
        top_k=None
    )

    print_results(
        "BASELINE: ORIGINAL QUESTION RERANKING",
        baseline_results,
        gold_ids
    )

    
    # 5. 每个子问题分别执行 Reranker
    subquery_rankings = {}

    for sub_question in SUB_QUESTIONS:
        print(
            "\nRunning sub-question: "
            f"{sub_question['name']}"
        )

        results = reranker.rerank(
            query=sub_question["question"],
            documents=candidates,
            top_k=None
        )

        subquery_rankings[sub_question["name"]] = results

        # 输出该子问题的完整排名
        print("\n" + "=" * 75)
        print(f"SUB-QUESTION RANKING: {sub_question['name']}")
        print(f"Query: {sub_question['question']}")
        print("=" * 75)

        for rank, item in enumerate(results, start=1):
            doc_id = item.get("id")
            source = item.get("metadata", {}).get(
                "source", "Unknown"
            )

            marker = (
                " [GOLD]"
                if doc_id == sub_question["gold_id"]
                else ""
            )

            print(
                f"{rank}. {source}{marker} | "
                f"Score: {item.get('rerank_score'):.6f}"
            )


    
    # 6. Greedy Evidence Coverage Reranking

    print("\n" + "=" * 75)
    print("GREEDY EVIDENCE COVERAGE SELECTION")
    print("=" * 75)

    # 计算各子问题的 RRF 分数
    coverage_scores = {}

    for subquery_name, results in subquery_rankings.items():
        for rank, item in enumerate(results, start=1):
            doc_id = item.get("id")

            if doc_id is None:
                continue

            if doc_id not in coverage_scores:
                coverage_scores[doc_id] = 0.0

            coverage_scores[doc_id] += 1.0 / (RRF_K + rank)

    # 建立候选文档索引
    candidate_map = {
        item.get("id"): item
        for item in candidates
    }

    # 记录已经选择的文档
    selected_ids = set()
    selected_results = []

    # 第一阶段：每个子问题优先选择一份独立证据
    for sub_question in SUB_QUESTIONS:

        subquery_name = sub_question["name"]
        results = subquery_rankings[subquery_name]

        selected_item = None

        for item in results:
            doc_id = item.get("id")

            if doc_id is None:
                continue

            # 避免不同子问题重复选择同一文档
            if doc_id not in selected_ids:
                selected_item = item
                break

        if selected_item is None:
            print(
                f"WARNING: {subquery_name} "
                "没有找到新的候选文档"
            )
            continue

        doc_id = selected_item["id"]

        result = candidate_map[doc_id].copy()
        result["coverage_score"] = coverage_scores.get(
            doc_id, 0.0
        )
        result["covered_by"] = subquery_name

        selected_ids.add(doc_id)
        selected_results.append(result)

        source = result.get("metadata", {}).get(
            "source", "Unknown"
        )

        print(
            f"{subquery_name} -> "
            f"{source} "
            f"(RRF Score: "
            f"{result['coverage_score']:.6f})"
        )

    # 第二阶段：按 RRF 分数补充剩余候选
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

    # 合并最终排序结果
    coverage_results = (
        selected_results + remaining_results
    )

    print(
        "\nEvidence documents selected: "
        f"{len(selected_results)}"
    )


    # 7. 输出联合排序结果
    print_results(
        "MULTI-EVIDENCE RRF COVERAGE RERANKING",
        coverage_results,
        gold_ids
    )

    # 8. 汇总对比
    baseline_ranks = get_gold_ranks(
        baseline_results,
        gold_ids
    )

    coverage_ranks = get_gold_ranks(
        coverage_results,
        gold_ids
    )

    print("\n" + "=" * 75)
    print("FINAL COMPARISON")
    print("=" * 75)

    print(f"{'Method':<35} {'Gold Ranks':<18} {'Complete@3'}")
    print("-" * 75)

    for name, ranks in [
        ("Original BGE Reranker", baseline_ranks),
        ("Multi-Evidence RRF", coverage_ranks),
    ]:
        complete_at_3 = all(
            rank is not None and rank <= 3
            for rank in ranks
        )

        print(
            f"{name:<35} "
            f"{str(ranks):<18} "
            f"{'Yes' if complete_at_3 else 'No'}"
        )

    print("\n" + "=" * 75)
    print("Experiment completed.")
    print("No ChromaDB data was modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
