
from rag.embeddings import LocalEmbedding
from rag.vector_store import ChromaVectorStore
from rag.reranker import BGEReranker


QUESTION = (
    "正式长期海外派遣补贴与季度绩效奖金有什么区别？"
    "分别按照什么方式确定或发放？"
)

GOLD_IDS = {
    "497c7d45409232e9b171abb1f99c57aae23d9fdb3a3deadb5b3fbce2023ba9b0",
    "f715d2a933dfa22c56e0f865532c397b9bc5d11e2f92b3ebbba2fbf7ebd136fd",
}


def main():
    print("=" * 70)
    print("ME01 Reranker Diagnostic")
    print("=" * 70)

    embedding = LocalEmbedding()
    vector_store = ChromaVectorStore()
    reranker = BGEReranker()

    # 1. 生成 Query Embedding
    query_embedding = embedding.embed_query(QUESTION)

    # 2. 获取 Hybrid Search 的全部候选
    hybrid_results = vector_store.hybrid_search(
        query=QUESTION,
        query_embedding=query_embedding,
        top_k=10,
        candidate_k=10
    )

    print(f"\nHybrid candidates: {len(hybrid_results)}")

    # 3. 输出 Hybrid 原始排名
    print("\n" + "=" * 70)
    print("HYBRID SEARCH ORIGINAL RANKING")
    print("=" * 70)

    for rank, item in enumerate(hybrid_results, start=1):
        doc_id = item.get("id")
        metadata = item.get("metadata", {})

        marker = " [GOLD]" if doc_id in GOLD_IDS else ""

        print(f"\nRank: {rank}{marker}")
        print(f"ID: {doc_id}")
        print(f"Source: {metadata.get('source')}")
        print(f"RRF Score: {item.get('rrf_score')}")
        print(f"Vector Rank: {item.get('vector_rank')}")
        print(f"Keyword Rank: {item.get('keyword_rank')}")
        print(f"Distance: {item.get('distance')}")
        print(f"BM25 Score: {item.get('bm25_score')}")
        print(f"Text: {item.get('text')}")

    # 4. 对全部候选进行 Reranker 排序
    reranked_results = reranker.rerank(
        query=QUESTION,
        documents=hybrid_results,
        top_k=None
    )

    # 5. 输出 Reranker 全部排序结果
    print("\n" + "=" * 70)
    print("RERANKER FULL RANKING")
    print("=" * 70)

    for rank, item in enumerate(reranked_results, start=1):
        doc_id = item.get("id")
        metadata = item.get("metadata", {})

        marker = " [GOLD]" if doc_id in GOLD_IDS else ""

        print(f"\nRank: {rank}{marker}")
        print(f"ID: {doc_id}")
        print(f"Source: {metadata.get('source')}")
        print(f"Rerank Score: {item.get('rerank_score')}")
        print(f"Text: {item.get('text')}")

    print("\n" + "=" * 70)
    print("Diagnostic completed. No ChromaDB data was modified.")
    print("=" * 70)


if __name__ == "__main__":
    main()
