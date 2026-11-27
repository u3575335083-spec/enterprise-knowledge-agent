from unittest.mock import MagicMock

from agent.graph import build_rag_graph


def test_hybrid_retrieval_generates_answer_and_sources():

    # 1. 准备模拟的检索结果
    documents = [
        {
            "text": "员工正式长期海外派遣可以获得相应补贴。",
            "metadata": {
                "source": "employee_handbook.pdf",
                "page": 5,
                "chunk_index": 2
            },
            "distance": 0.123456,
            "rerank_score": 0.9876
        }
    ]

    # 2. Mock RAGService
    rag_service = MagicMock()

    rag_service.rewrite_query.return_value = "海外派遣补贴政策"

    rag_service.retrieve_hybrid.return_value = documents

    rag_service.build_prompt.return_value = [
        {"role": "user", "content": "海外派遣补贴有哪些规定？"}
    ]

    rag_service.llm.chat.return_value = "员工符合条件时可以获得海外派遣补贴。"

    # 3. 构建并执行 LangGraph
    app = build_rag_graph(rag_service)

    result = app.invoke({
        "question": "海外派遣补贴有哪些规定？",
        "chat_history": [],
        "top_k": 3,
        "retrieval_mode": "hybrid"
    })

    # 4. 验证查询改写
    rag_service.rewrite_query.assert_called_once_with(
        question="海外派遣补贴有哪些规定？",
        chat_history=[]
    )

    # 5. 验证 Hybrid 检索参数
    rag_service.retrieve_hybrid.assert_called_once_with(
        question="海外派遣补贴政策",
        top_k=3,
        candidate_k=10
    )

    # 6. 验证 Prompt 构建
    rag_service.build_prompt.assert_called_once_with(
        question="海外派遣补贴有哪些规定？",
        documents=documents,
        chat_history=[]
    )

    # 7. 验证 LLM 调用
    rag_service.llm.chat.assert_called_once_with(
        rag_service.build_prompt.return_value
    )

    # 8. 验证最终答案
    assert result["answer"] == "员工符合条件时可以获得海外派遣补贴。"

    # 9. 验证来源信息
    assert result["sources"] == [
        {
            "reference": "资料1",
            "source": "employee_handbook.pdf",
            "page": 5,
            "chunk_index": 2,
            "distance": 0.1235,
            "rerank_score": 0.9876
        }
    ]


def test_evidence_aware_retrieval_generates_answer_without_hybrid_fallback():

    documents = [
        {
            "text": "海外派遣补贴按照公司相关制度执行。",
            "metadata": {
                "source": "overseas_policy.pdf",
                "page": 8,
                "chunk_index": 3
            },
            "distance": 0.234567,
            "rerank_score": 0.9567
        }
    ]

    rag_service = MagicMock()

    rag_service.rewrite_query.return_value = "海外派遣补贴"
    rag_service.retrieve_evidence_aware.return_value = documents
    rag_service.build_prompt.return_value = [
        {"role": "user", "content": "海外派遣补贴政策"}
    ]
    rag_service.llm.chat.return_value = "补贴按照公司相关制度执行。"

    app = build_rag_graph(rag_service)

    result = app.invoke({
        "question": "海外派遣补贴政策是什么？",
        "chat_history": [],
        "top_k": 4,
        "retrieval_mode": "evidence_aware"
    })

    rag_service.retrieve_evidence_aware.assert_called_once_with(
        question="海外派遣补贴",
        top_k=4,
        candidate_k=12
    )

    rag_service.retrieve_hybrid.assert_not_called()

    assert result["answer"] == "补贴按照公司相关制度执行。"

    assert result["sources"] == [
        {
            "reference": "资料1",
            "source": "overseas_policy.pdf",
            "page": 8,
            "chunk_index": 3,
            "distance": 0.2346,
            "rerank_score": 0.9567
        }
    ]


def test_evidence_aware_empty_results_fallback_to_hybrid():

    documents = [
        {
            "text": "公司海外派遣补贴政策。",
            "metadata": {
                "source": "employee_handbook.pdf",
                "page": 6,
                "chunk_index": 1
            },
            "distance": 0.345678,
            "rerank_score": 0.9234
        }
    ]

    rag_service = MagicMock()

    rag_service.rewrite_query.return_value = "海外派遣补贴"

    # Evidence-aware 检索没有找到结果
    rag_service.retrieve_evidence_aware.return_value = []

    # 回退到 Hybrid 后找到文档
    rag_service.retrieve_hybrid.return_value = documents

    rag_service.build_prompt.return_value = [
        {"role": "user", "content": "海外派遣补贴政策"}
    ]

    rag_service.llm.chat.return_value = "公司按照相关政策发放海外派遣补贴。"

    app = build_rag_graph(rag_service)

    result = app.invoke({
        "question": "海外派遣补贴政策是什么？",
        "chat_history": [],
        "top_k": 3,
        "retrieval_mode": "evidence_aware"
    })

    # 1. 验证 Evidence-aware 检索被调用
    rag_service.retrieve_evidence_aware.assert_called_once_with(
        question="海外派遣补贴",
        top_k=3,
        candidate_k=10
    )

    # 2. 验证自动回退到 Hybrid
    rag_service.retrieve_hybrid.assert_called_once_with(
        question="海外派遣补贴",
        top_k=3,
        candidate_k=10
    )

    # 3. 验证最终答案正常生成
    assert result["answer"] == "公司按照相关政策发放海外派遣补贴。"

    # 4. 验证来源来自 Hybrid 检索结果
    assert result["sources"] == [
        {
            "reference": "资料1",
            "source": "employee_handbook.pdf",
            "page": 6,
            "chunk_index": 1,
            "distance": 0.3457,
            "rerank_score": 0.9234
        }
    ]


def test_evidence_aware_exception_fallback_to_hybrid():

    documents = [
        {
            "text": "员工海外派遣补贴按照公司制度执行。",
            "metadata": {
                "source": "employee_handbook.pdf",
                "page": 9,
                "chunk_index": 4
            },
            "distance": 0.456789,
            "rerank_score": 0.9345
        }
    ]

    rag_service = MagicMock()

    rag_service.rewrite_query.return_value = "海外派遣补贴"

    # 模拟 Evidence-aware 检索发生异常
    rag_service.retrieve_evidence_aware.side_effect = RuntimeError(
        "Evidence-aware retrieval failed"
    )

    # Hybrid 检索正常返回文档
    rag_service.retrieve_hybrid.return_value = documents

    rag_service.build_prompt.return_value = [
        {"role": "user", "content": "海外派遣补贴政策"}
    ]

    rag_service.llm.chat.return_value = "员工海外派遣补贴按照公司制度执行。"

    app = build_rag_graph(rag_service)

    result = app.invoke({
        "question": "海外派遣补贴政策是什么？",
        "chat_history": [],
        "top_k": 3,
        "retrieval_mode": "evidence_aware"
    })

    # 验证 Evidence-aware 检索确实被调用
    rag_service.retrieve_evidence_aware.assert_called_once_with(
        question="海外派遣补贴",
        top_k=3,
        candidate_k=10
    )

    # 验证异常后自动回退到 Hybrid
    rag_service.retrieve_hybrid.assert_called_once_with(
        question="海外派遣补贴",
        top_k=3,
        candidate_k=10
    )

    # 验证最终答案
    assert result["answer"] == "员工海外派遣补贴按照公司制度执行。"

    # 验证来源
    assert result["sources"] == [
        {
            "reference": "资料1",
            "source": "employee_handbook.pdf",
            "page": 9,
            "chunk_index": 4,
            "distance": 0.4568,
            "rerank_score": 0.9345
        }
    ]


def test_empty_hybrid_results_uses_fallback_without_calling_llm():

    rag_service = MagicMock()

    rag_service.rewrite_query.return_value = "海外派遣补贴"

    # Hybrid 检索没有找到任何文档
    rag_service.retrieve_hybrid.return_value = []

    app = build_rag_graph(rag_service)

    result = app.invoke({
        "question": "海外派遣补贴政策是什么？",
        "chat_history": [],
        "top_k": 3,
        "retrieval_mode": "hybrid"
    })

    # 1. 验证 Hybrid 检索正常执行
    rag_service.retrieve_hybrid.assert_called_once_with(
        question="海外派遣补贴",
        top_k=3,
        candidate_k=10
    )

    # 2. 验证没有构建 Prompt
    rag_service.build_prompt.assert_not_called()

    # 3. 验证没有调用 LLM
    rag_service.llm.chat.assert_not_called()

    # 4. 验证返回兜底答案
    assert result["answer"] == "根据当前知识库资料，无法确定答案。"

    # 5. 验证来源为空
    assert result["sources"] == []
