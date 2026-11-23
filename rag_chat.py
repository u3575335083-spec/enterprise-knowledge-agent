
from rag.qa import RAGService


def main():

    print("=" * 60)
    print("企业知识库 Agent")
    print("=" * 60)

    # 1. 初始化 RAG 系统
    rag = RAGService()

    document_count = rag.vector_store.count()

    print(f"\n知识库当前文本块数量：{document_count}")

    if document_count == 0:
        print("知识库为空，请先导入企业文档。")
        return

    # 2. 初始化对话历史
    chat_history = []

    MAX_HISTORY_MESSAGES = 6

    print("\n系统已经准备就绪！")
    print("输入 exit 可以退出。")
    print("输入 clear 可以清空当前对话历史。")

    # 3. 多轮问答循环
    while True:

        question = input("\n请输入你的问题：").strip()

        if question.lower() in ["exit", "quit", "退出"]:
            print("感谢使用企业知识库 Agent！")
            break

        # 清空历史记录
        if question.lower() == "clear":
            chat_history.clear()
            print("对话历史已经清空！")
            continue

        if not question:
            print("问题不能为空，请重新输入。")
            continue

        try:

            # 4. 执行 RAG 问答，并传入历史记录
            result = rag.ask(
                question,
                top_k=3,
                chat_history=chat_history
            )

            # 5. 输出答案
            print("\n" + "=" * 60)
            print("AI 回答：\n")
            print(result["answer"])

            # 6. 输出检索候选来源
            print("\n检索到的来源：")

            if result["sources"]:

                for source in result["sources"]:

                    print(
                        f"\n[{source['reference']}] "
                        f"{source['source']}"
                    )

                    if source["page"] is not None:
                        print("页码：", source["page"])

                    print("Chunk：", source["chunk_index"])
                    print("检索距离：", source["distance"])

            else:
                print("没有检索到相关资料。")

            print("=" * 60)

            # 7. 保存本轮对话
            chat_history.append({
                "role": "user",
                "content": question
            })

            chat_history.append({
                "role": "assistant",
                "content": result["answer"]
            })

            # 8. 只保留最近6条消息
            if len(chat_history) > MAX_HISTORY_MESSAGES:
                chat_history = chat_history[-MAX_HISTORY_MESSAGES:]

            print(
                f"\n当前保留 {len(chat_history) // 2} 轮对话历史"
            )

        except Exception as error:

            print("\n问答过程中出现错误：")
            print(error)


if __name__ == "__main__":
    main()
