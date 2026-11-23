
from rag.qa import RAGService

from agent.graph import build_rag_graph


def main():

    print("=" * 60)
    print("Enterprise Knowledge Base Agent")
    print("LangGraph Version")
    print("=" * 60)

    # 1. 初始化原有 RAG 服务
    rag_service = RAGService()

    # 2. 检查知识库
    document_count = rag_service.vector_store.count()

    print(
        f"\n知识库当前文本块数量：{document_count}"
    )

    if document_count == 0:

        print("知识库为空，请先导入企业文档。")

        return

    # 3. 构建 LangGraph 工作流
    graph = build_rag_graph(
        rag_service
    )

        # 4. 选择检索模式
    print("\n请选择检索模式：")
    print("1. Hybrid Search（默认模式）")
    print("2. Evidence-aware Retrieval（多证据检索）")

    mode_choice = input("请输入 1 或 2（默认 1）：").strip()

    if mode_choice == "2":
        retrieval_mode = "evidence_aware"
    else:
        retrieval_mode = "hybrid"

    print(f"\n当前检索模式：{retrieval_mode}")

    # 5. 初始化对话历史
    chat_history = []

    MAX_HISTORY_MESSAGES = 6

    print("\n企业知识库 Agent 已启动！")
    print("输入 exit 退出。")
    print("输入 clear 清空对话历史。")

    # 5. 多轮问答
    while True:

        question = input(
            "\n请输入你的问题："
        ).strip()

        if question.lower() in [
            "exit",
            "quit",
            "退出"
        ]:

            print("Agent 已退出。")

            break

        # 清空历史
        if question.lower() == "clear":

            chat_history.clear()

            print("对话历史已经清空！")

            continue

        if not question:

            print("问题不能为空。")

            continue

        try:

            # 6. 输入初始 State
            initial_state = {

                "question": question,

                "chat_history": chat_history[-MAX_HISTORY_MESSAGES:],

                "top_k": 3,

                "retrieval_mode": retrieval_mode

            }

            # 7. 执行 LangGraph 工作流
            result = graph.invoke(
                initial_state
            )

            # 8. 展示执行结果
            print("\n" + "=" * 60)

            print("AI 回答：\n")

            print(result.get(
                "answer",
                "系统没有生成答案。"
            ))

            # 9. 展示检索来源
            print("\n参考来源：")

            sources = result.get(
                "sources",
                []
            )

            if sources:

                for source in sources:

                    print(
                        f"\n[{source['reference']}] "
                        f"{source['source']}"
                    )

                    if source["page"] is not None:

                        print(
                            "页码：",
                            source["page"]
                        )

                    print(
                        "Chunk：",
                        source["chunk_index"]
                    )

                    print(
                        "检索距离：",
                        source["distance"]
                    )

            else:

                print("没有检索到相关资料。")

            print("=" * 60)

            # 10. 保存对话历史
            chat_history.append({

                "role": "user",

                "content": question

            })

            chat_history.append({

                "role": "assistant",

                "content": result.get("answer", "")

            })

            # 只保留最近6条消息
            if len(chat_history) > MAX_HISTORY_MESSAGES:

                chat_history = chat_history[
                    -MAX_HISTORY_MESSAGES:
                ]

            print(
                f"\n当前保留 {len(chat_history) // 2} 轮对话历史"
            )

        except Exception as error:

            print("\nAgent 执行过程中发生错误：")

            print(repr(error))


if __name__ == "__main__":

    main()
