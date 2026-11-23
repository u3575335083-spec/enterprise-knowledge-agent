
from rag.qa import RAGService


QUESTION = (
    "正式长期海外派遣补贴与季度绩效奖金有什么区别？"
    "分别按照什么方式确定或发放？"
)

# 两种表达方式：
# A：当前 Query Decomposition 生成的完整子问题
# B：精简后的核心检索表达
QUERY_VARIANTS = {
    "Q1_完整子问题": "正式长期海外派遣补贴按照什么方式确定或发放？",
    "Q1_精简表达": "正式长期海外派遣补贴",
    "Q1_核心关键词": "海外派遣补贴",
    "Q1_补贴规则": "海外派遣补贴计算规则",

    "Q2_完整子问题": "季度绩效奖金按照什么方式确定或发放？",
    "Q2_精简表达": "季度绩效奖金",
}

GOLD_IDS = {
    "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0":
        "new_company_policy.txt",

    "f715d2a933dfa22c56e0f865532c397b9bc5d11e2f92b3ebbba2fbf7ebd136fd":
        "salary_benefits_test.txt",
}


def main():

    print("=" * 70)
    print("ME01 Reranker Query Variant Diagnosis")
    print("=" * 70)

    print("\n初始化 RAG 系统...")
    rag = RAGService()

    print("\n原始问题：")
    print(QUESTION)

    # 只构建一次候选池，保证不同查询使用相同候选
    print("\n构建统一 Hybrid Search 候选池...")

    query_embedding = rag.embedding_model.embed_query(
        QUESTION
    )

    candidates = rag.vector_store.hybrid_search(
        query=QUESTION,
        query_embedding=query_embedding,
        top_k=10,
        candidate_k=10
    )

    print(f"候选数量：{len(candidates)}")

    if not candidates:
        print("没有检索到候选文本，实验终止。")
        return

    # 对每一种查询表达分别进行 Reranker
    for query_name, query_text in QUERY_VARIANTS.items():

        print("\n" + "=" * 70)
        print(query_name)
        print("=" * 70)

        print("查询表达：", query_text)

        results = rag.reranker.rerank(
            query=query_text,
            documents=candidates,
            top_k=len(candidates)
        )

        gold_ranks = {}

        for rank, item in enumerate(results, start=1):

            item_id = item.get("id")
            metadata = item.get("metadata") or {}
            source = metadata.get("source", "unknown")

            if item_id in GOLD_IDS:
                gold_ranks[GOLD_IDS[item_id]] = rank

            if rank <= 5:
                print(
                    f"Rank={rank} | "
                    f"Source={source} | "
                    f"Score={item.get('rerank_score')} | "
                    f"ID={item_id}"
                )

        print("\nGold Evidence 排名：")

        for gold_source in GOLD_IDS.values():
            rank = gold_ranks.get(gold_source)

            if rank is None:
                print(f"{gold_source}: 未命中")
            else:
                print(f"{gold_source}: Rank {rank}")

    print("\n" + "=" * 70)
    print("诊断实验完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
