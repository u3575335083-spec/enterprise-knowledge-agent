
from contextlib import asynccontextmanager
from typing import List, Dict, Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from rag.qa import RAGService
from agent.graph import build_rag_graph
from api.documents import router as documents_router


# ==========================================
# 1. 初始化 RAG 和 LangGraph
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 启动时初始化 RAG 服务和 LangGraph。
    上传接口和聊天接口共享同一个 RAG 实例。
    """

    print("=" * 60)
    print("正在启动 Enterprise Knowledge Base Agent...")
    print("=" * 60)

    # 初始化 RAG 服务：加载 BGE、ChromaDB、Qwen
    rag_service = RAGService()

    # 构建 LangGraph 工作流
    graph = build_rag_graph(rag_service)

    # 保存到 app.state，供不同 API 路由共享
    app.state.rag_service = rag_service
    app.state.graph = graph

    print(
        f"知识库当前文本块数量：{rag_service.vector_store.count()}"
    )
    print("Enterprise Knowledge Base Agent 启动成功！")

    yield

    print("Enterprise Knowledge Base Agent 正在关闭...")


# ==========================================
# 2. 创建 FastAPI 应用
# ==========================================

app = FastAPI(
    title="Enterprise Knowledge Base Agent",
    description="基于 RAG + LangGraph 的企业知识库 Agent API",
    version="1.1.0",
    lifespan=lifespan
)


# ==========================================
# 3. 定义聊天请求数据结构
# ==========================================

class ChatRequest(BaseModel):

    question: str = Field(
        ...,
        min_length=1,
        description="用户提出的问题"
    )

    chat_history: List[Dict[str, str]] = Field(
        default_factory=list,
        description="历史对话记录"
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
        description="检索文本块数量"
    )

    retrieval_mode: str = Field(
        default="hybrid",
        pattern="^(hybrid|evidence_aware)$",
        description="检索模式：hybrid 或 evidence_aware"
    )


# ==========================================
# 4. 定义聊天响应数据结构
# ==========================================

class ChatResponse(BaseModel):

    question: str

    answer: str

    sources: List[Dict[str, Any]] = Field(
        default_factory=list
    )


# ==========================================
# 5. 健康检查接口
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "message": "Enterprise Knowledge Agent API is running"
    }


# ==========================================
# 6. 聊天接口：调用 LangGraph Agent
# ==========================================

@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"]
)
def chat(request: ChatRequest):

    # 获取已经初始化的 LangGraph
    graph = getattr(
        app.state,
        "graph",
        None
    )

    if graph is None:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=503,
            detail="Agent 尚未完成初始化"
        )

    question = request.question.strip()

    if not question:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail="问题不能为空"
        )

    try:

        # 构建 LangGraph 初始 State
        initial_state = {

            "question": question,

            "chat_history": request.chat_history[-6:],

            "top_k": request.top_k,

            "retrieval_mode": request.retrieval_mode

        }

        # 执行 LangGraph 工作流
        result = graph.invoke(
            initial_state
        )

        # 返回答案和参考来源
        return ChatResponse(

            question=question,

            answer=result.get(
                "answer",
                "系统没有生成答案。"
            ),

            sources=result.get(
                "sources",
                []
            )

        )

    except Exception as error:

        from fastapi import HTTPException

        print("Agent 执行过程中发生错误：")
        print(repr(error))

        raise HTTPException(
            status_code=500,
            detail=f"Agent 执行失败：{str(error)}"
        )


# ==========================================
# 7. 注册文档上传接口
# ==========================================

app.include_router(
    documents_router
)


# ==========================================
# 8. 查看知识库状态
# ==========================================

@app.get(
    "/knowledge-base/status",
    tags=["Knowledge Base"]
)
def knowledge_base_status():

    rag_service = getattr(
        app.state,
        "rag_service",
        None
    )

    if rag_service is None:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=503,
            detail="RAG 服务尚未完成初始化"
        )

    return {
        "status": "ok",
        "collection": "enterprise_knowledge",
        "document_chunks": rag_service.vector_store.count()
    }
