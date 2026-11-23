
from typing import TypedDict, Any


class RAGState(TypedDict, total=False):

    question: str
    search_question: str
    chat_history: list[dict[str, str]]

    # 检索参数
    top_k: int
    retrieval_mode: str

    # 检索结果
    retrieved_documents: list[dict[str, Any]]

    # 后续工作流状态
    is_relevant: bool
    answer: str
    sources: list[dict[str, Any]]
