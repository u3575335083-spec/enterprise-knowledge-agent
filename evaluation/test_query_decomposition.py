
from rag.qa import RAGService


def main():
    print("=" * 65)
    print("Query Decomposition Prompt Test")
    print("=" * 65)

    rag = RAGService()

    question = (
        "正式长期海外派遣补贴与季度绩效奖金有什么区别？"
        "分别按照什么方式确定或发放？"
    )

    print("\n原始问题：")
    print(question)

    print("\n开始执行 Query Decomposition...")

    result = rag.evidence_selector.decompose_query(
        question=question,
        llm=rag.llm
    )

    print("\n拆解结果：")
    print(result)

    print("\n测试完成。")


if __name__ == "__main__":
    main()
