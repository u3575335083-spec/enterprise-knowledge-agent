
from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore
from rag.reranker import BGEReranker


# 原始问题
ORIGINAL_QUESTION = (
    "正式长期海外派遣补贴与季度绩效奖金有什么区别？"
    "分别按照什么方式确定或发放？"
)

# 拆解后的子问题
SUB_QUESTIONS = [
    {
        "name": "Q1：海外派遣补贴",
        "question": "正式长期海外派遣员工每月可以获得多少补贴？补贴从什么时候开始计算？",
        "gold_id": (
            "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0"
        ),
    },
    {
        "name": "Q2：季度绩效奖金",
        "question": "员工的季度绩效奖金根据什么考核结果确定或发放？",
        "gold_id": (
            "f715d2a933dfa22c56e0f865532c397b9bc5d11e2f92b3ebbba2fbf7ebd136fd"
        ),
    },
]


def print_ranking(title, results, gold_ids):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    for rank, item in enumerate(results, start=1):
        doc_id = item.get("id")
        metadata = item.get("metadata", {})
        source = metadata.get("source", "Unknown")
        score = item.get("rerank_score")

        marker = " [GOLD]" if doc_id in gold_ids else ""

        print(f"\nRank: {rank}{marker}")
        print(f"Source: {source}")
        print(f"ID: {doc_id}")

        if score is not None:
            print(f"Rerank Score: {score:.6f}")

        print(f"Text: {item.get('text', '')}")


def main():
    print("=" * 75)
    print("ME01 Query Decomposition Diagnostic")
    print("=" * 75)

    # 1. 初始化模型和数据库
    embedding = LocalEmbedding()
    vector_store = ChromaVectorStore()
    reranker = BGEReranker()

    # 2. 使用原始问题执行一次 Hybrid Search
    query_embedding = embedding.embed_query(ORIGINAL_QUESTION)

    candidates = vector_store.hybrid_search(
        query=ORIGINAL_QUESTION,
        query_embedding=query_embedding,
        top_k=10,
        candidate_k=10
    )

    print(f"\nHybrid candidate count: {len(candidates)}")

    gold_ids = {
        item["gold_id"]
        for item in SUB_QUESTIONS
    }

    candidate_ids = {
        item.get("id")
        for item in candidates
    }

    missing_ids = gold_ids - candidate_ids

    print("\nCandidate Recall Check:")
    print(f"Gold Evidence count: {len(gold_ids)}")
    print(f"Gold Evidence found: {len(gold_ids) - len(missing_ids)}")

    if missing_ids:
        print("WARNING: Some Gold Evidence is missing from candidates.")
        for missing_id in missing_ids:
            print(f"Missing: {missing_id}")
        print("Stop diagnosis because candidate recall is incomplete.")
        return

    # 3. Baseline：原始问题直接 Rerank
    original_results = reranker.rerank(
        query=ORIGINAL_QUESTION,
        documents=candidates,
        top_k=None
    )

    print_ranking(
        "BASELINE: ORIGINAL QUESTION",
        original_results,
        gold_ids
    )

    # 4. 分别对每个子问题进行 Rerank
    for sub_question in SUB_QUESTIONS:
        results = reranker.rerank(
            query=sub_question["question"],
            documents=candidates,
            top_k=None
        )

        print_ranking(
            f"DECOMPOSED QUERY: {sub_question['name']}\n"
            f"Question: {sub_question['question']}",
            results,
            {sub_question["gold_id"]}
        )

        # 5. 输出对应 Gold Evidence 的排名
        gold_rank = next(
            (
                rank
                for rank, item in enumerate(results, start=1)
                if item.get("id") == sub_question["gold_id"]
            ),
            None
        )

        gold_result = next(
            (
                item
                for item in results
                if item.get("id") == sub_question["gold_id"]
            ),
            None
        )

        print("\nSub-question Gold Diagnostic:")
        print(f"Gold Rank: {gold_rank}")

        if gold_result is not None:
            print(
                "Gold Rerank Score: "
                f"{gold_result.get('rerank_score'):.6f}"
            )

    print("\n" + "=" * 75)
    print("Query decomposition diagnostic completed.")
    print("No ChromaDB data was modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()
