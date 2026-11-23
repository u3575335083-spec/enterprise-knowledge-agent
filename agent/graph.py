
from typing import Literal

from langgraph.graph import StateGraph, START, END

from agent.state import RAGState


def build_rag_graph(rag_service):
    """
    构建企业知识库 Agent 工作流。

    工作流程：

    START
      |
      v
    rewrite_query
      |
      v
    retrieve (Hybrid Search + RRF + Reranker)
      |
      v
    relevance_check
      |
        +------ 相关 ------> generate_answer
        |                       |
        |                       v
        |                      END
        |
        +------ 不相关 ----> fallback
                                |
                                v
                               END
    """

    # ==================================
    # Node 1：查询改写
    # ==================================

    def rewrite_query_node(state: RAGState):
        """
        根据对话历史改写用户问题。
        """

        print("\n[LangGraph] 执行 Query Rewrite Node")

        question = state["question"]

        chat_history = state.get(
            "chat_history",
            []
        )

        search_question = rag_service.rewrite_query(
            question=question,
            chat_history=chat_history
        )

        print("检索使用的问题：", search_question)

        return {
            "search_question": search_question
        }

    # ==================================
    # Node 2：企业知识库混合检索
    # ==================================

    def retrieve_node(state: RAGState):
        """
        根据 retrieval_mode 选择检索策略：
        1. hybrid：Hybrid Search + RRF + BGE Reranker
        2. evidence_aware：Evidence-aware Retrieval
        """

        print("\n[LangGraph] 执行 Retrieve Node")

        search_question = state["search_question"]
        top_k = state.get("top_k", 3)
        retrieval_mode = state.get("retrieval_mode", "hybrid")

        candidate_k = max(10, top_k * 3)

        documents = []
        actual_mode = retrieval_mode

        # ==================================
        # 模式一：Evidence-aware Retrieval
        # ==================================

        if retrieval_mode == "evidence_aware":

            print("[LangGraph] 使用 Evidence-aware Retrieval")

            try:
                documents = rag_service.retrieve_evidence_aware(
                    question=search_question,
                    top_k=top_k,
                    candidate_k=candidate_k
                )

                if not documents:
                    print(
                        "[LangGraph] Evidence-aware 未返回结果，"
                        "回退到 Hybrid Search"
                    )

            except Exception as e:
                print(
                    f"[LangGraph] Evidence-aware 检索异常：{e}"
                )
                print("[LangGraph] 回退到 Hybrid Search")

        # ==================================
        # 模式二：Hybrid Search
        # ==================================

        if retrieval_mode != "evidence_aware" or not documents:

            print("[LangGraph] 使用 Hybrid Search")

            actual_mode = "hybrid"

            documents = rag_service.retrieve_hybrid(
                question=search_question,
                top_k=top_k,
                candidate_k=candidate_k
            )

        print(
            f"[LangGraph] 检索完成，"
            f"模式：{actual_mode}，"
            f"最终获得 {len(documents)} 个文本块"
        )

        return {
            "retrieved_documents": documents
    }
    
    # ==================================
    # Node 3：判断检索结果是否相关
    # ==================================

    def relevance_check_node(state: RAGState):
        """
        判断混合检索是否返回候选资料。
        """

        print("\n[LangGraph] 执行 Relevance Check Node")

        documents = state.get(
            "retrieved_documents",
            []
        )

        is_relevant = len(documents) > 0

        if is_relevant:
            print("检索结果有效，准备生成答案。")
        else:
            print("没有相关资料，进入备用回答节点。")

        return {
            "is_relevant": is_relevant
        }

    # ==================================
    # Node 4：生成答案
    # ==================================

    def generate_answer_node(state: RAGState):
        """
        使用检索资料和对话历史构建 Prompt，
        再调用 Qwen 生成答案。
        """

        print("\n[LangGraph] 执行 Generate Answer Node")

        question = state["question"]

        documents = state["retrieved_documents"]

        chat_history = state.get(
            "chat_history",
            []
        )

        # 构建 RAG Prompt
        messages = rag_service.build_prompt(
            question=question,
            documents=documents,
            chat_history=chat_history
        )

        # 调用 Qwen
        answer = rag_service.llm.chat(
            messages
        )

        # 整理来源信息
        sources = []

        for index, document in enumerate(documents):

            metadata = document["metadata"]

            distance = document.get("distance")

            sources.append({
                "reference": f"资料{index + 1}",

                "source": metadata.get(
                    "source",
                    "未知文件"
                ),

                "page": metadata.get("page"),

                "chunk_index": metadata.get(
                    "chunk_index"
                ),

                # BM25-only 结果可能没有向量距离
                "distance": (
                    round(float(distance), 4)
                    if distance is not None
                    else None
                ),

                # 保留 Reranker 分数，便于后续评估
                "rerank_score": document.get(
                    "rerank_score"
                )
            })

        return {
            "answer": answer,
            "sources": sources
        }

    # ==================================
    # Node 5：没有相关资料时的处理
    # ==================================

    def fallback_node(state: RAGState):
        """
        当检索没有返回候选资料时，
        直接返回资料不足。
        """

        print("\n[LangGraph] 执行 Fallback Node")

        answer = (
            "根据当前知识库资料，无法确定答案。"
        )

        return {
            "answer": answer,
            "sources": []
        }

    # ==================================
    # Conditional Edge：选择下一步
    # ==================================

    def route_after_relevance_check(
        state: RAGState
    ) -> Literal["generate_answer", "fallback"]:

        if state.get("is_relevant", False):
            return "generate_answer"

        return "fallback"

    # ==================================
    # 构建 StateGraph
    # ==================================

    workflow = StateGraph(RAGState)

    # 注册节点
    workflow.add_node(
        "rewrite_query",
        rewrite_query_node
    )

    workflow.add_node(
        "retrieve",
        retrieve_node
    )

    workflow.add_node(
        "relevance_check",
        relevance_check_node
    )

    workflow.add_node(
        "generate_answer",
        generate_answer_node
    )

    workflow.add_node(
        "fallback",
        fallback_node
    )

    # 定义执行顺序
    workflow.add_edge(
        START,
        "rewrite_query"
    )

    workflow.add_edge(
        "rewrite_query",
        "retrieve"
    )

    workflow.add_edge(
        "retrieve",
        "relevance_check"
    )

    # 定义条件分支
    workflow.add_conditional_edges(
        "relevance_check",
        route_after_relevance_check,
        {
            "generate_answer": "generate_answer",
            "fallback": "fallback"
        }
    )

    # 定义结束节点
    workflow.add_edge(
        "generate_answer",
        END
    )

    workflow.add_edge(
        "fallback",
        END
    )

    # 编译工作流
    app = workflow.compile()

    print("LangGraph 工作流编译成功！")

    return app
