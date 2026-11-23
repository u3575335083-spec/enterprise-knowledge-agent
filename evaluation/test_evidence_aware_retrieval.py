
from rag.qa import RAGService


def main():

    print("=" * 65)
    print("Day 09-26 Evidence-aware Retrieval Test")
    print("=" * 65)

    # 初始化 RAG 服务
    rag = RAGService()

    # 多证据测试问题
    question = (
        "正式长期海外派遣补贴与季度绩效奖金有什么区别？"
        "分别按照什么方式确定或发放？"
    )

    print("\n测试问题：")
    print(question)

    # 执行多证据感知检索
    results = rag.retrieve_evidence_aware(
        question=question,
        top_k=5,
        candidate_k=10
    )

    print("\n" + "=" * 65)
    print("最终检索结果")
    print("=" * 65)

    for index, item in enumerate(results, start=1):

        metadata = item.get("metadata") or {}

        print(f"\nTop {index}")
        print("-" * 50)

        print("ID:", item.get("id"))
        print("Source:", metadata.get("source"))
        print("Chunk Index:", metadata.get("chunk_index"))
        print("Coverage Score:", item.get("coverage_score"))
        print("Rerank Score:", item.get("rerank_score"))
        print("Text:", item.get("text"))

    print("\n" + "=" * 65)
    print("测试统计")
    print("=" * 65)

    print("返回结果数量：", len(results))

    valid_ids = [
        item.get("id")
        for item in results
        if item.get("id") is not None
    ]

    print("有效 Chunk ID 数量：", len(valid_ids))
    print("Chunk ID 是否全部唯一：", len(valid_ids) == len(set(valid_ids)))

    print("\nEvidence-aware Retrieval 测试完成。")


if __name__ == "__main__":
    main()
