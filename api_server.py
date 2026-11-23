
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.qa import RAGService
from agent.graph import build_rag_graph


# ==========================================
# 1. 全局服务对象
# ==========================================

rag_service = None
graph = None


# ==========================================
# 2. 服务启动和关闭管理
# ==========================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    global rag_service, graph

    print("=" * 60)
    print("正在初始化企业知识库 Agent API...")
    print("=" * 60)

    try:

        # 初始化 RAG 服务
        rag_service = RAGService()

        # 构建 LangGraph 工作流
        graph = build_rag_graph(rag_service)

        print("RAG 服务初始化成功！")
        print("LangGraph 工作流编译成功！")
        print("FastAPI 后端准备就绪！")

    except Exception as error:

        print(f"初始化失败：{error}")
        raise

    yield

    print("FastAPI 服务正在关闭...")


# ==========================================
# 3. 创建 FastAPI 应用
# ==========================================

app = FastAPI(
    title="Enterprise Knowledge Base Agent",
    description="基于 RAG 和 LangGraph 的企业知识库问答 API",
    version="1.0.0",
    lifespan=lifespan
)


# ==========================================
# 4. 定义请求数据结构
# ==========================================

class ChatMessage(BaseModel):

    role: str

    content: str


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        description="用户提出的问题"
    )

    chat_history: list[ChatMessage] = Field(
        default_factory=list
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )

    # 新增：检索模式
    retrieval_mode: str = Field(
        default="hybrid",
        pattern="^(hybrid|evidence_aware)$",
        description="检索模式：hybrid 或 evidence_aware"
    )


class ChatResponse(BaseModel):

    question: str

    answer: str

    sources: list[dict] = Field(
        default_factory=list
    )


# ==========================================
# 5. 健康检查接口
# ==========================================

@app.get("/")
def root():

    return {
        "message": "Enterprise Knowledge Base Agent API",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health_check():

    if rag_service is None or graph is None:

        raise HTTPException(
            status_code=503,
            detail="Agent 尚未初始化"
        )

    try:

        document_count = rag_service.vector_store.count()

        return {
            "status": "ok",
            "message": "企业知识库 Agent 正常运行",
            "document_count": document_count
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"健康检查失败：{str(error)}"
        )


# ==========================================
# 6. 知识库问答接口
# ==========================================

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    if graph is None:

        raise HTTPException(
            status_code=503,
            detail="Agent 尚未初始化"
        )

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="问题不能为空"
        )

    # 转换历史消息
    chat_history = [

        {
            "role": message.role,
            "content": message.content
        }

        for message in request.chat_history

    ][-6:]

    try:

        print("\n收到用户问题：", question)
        print("当前检索模式：", request.retrieval_mode)

        # 调用 LangGraph
        result = graph.invoke({

            "question": question,

            "chat_history": chat_history,

            "top_k": request.top_k,

            "retrieval_mode": request.retrieval_mode

        })

        answer = result.get(
            "answer",
            "系统没有生成答案。"
        )

        sources = result.get(
            "sources",
            []
        )

        print("Agent 回答完成！")

        return ChatResponse(

            question=question,

            answer=answer,

            sources=sources

        )

    except Exception as error:

        print(f"问答执行失败：{error}")

        raise HTTPException(
            status_code=500,
            detail=f"Agent 执行失败：{str(error)}"
        )
