from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(main.app.state._state, "graph", None)
    monkeypatch.setitem(main.app.state._state, "rag_service", None)

    return TestClient(main.app)


# 1. Health Check

def test_health_check_success(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "message": "Enterprise Knowledge Agent API is running"
    }


# 2. Chat API

def test_chat_without_initialized_graph_returns_503(client):
    response = client.post(
        "/chat",
        json={"question": "公司的年假政策是什么？"}
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Agent 尚未完成初始化"


def test_chat_with_whitespace_question_returns_400(
    client, monkeypatch
):
    graph = Mock()

    monkeypatch.setitem(main.app.state._state, "graph", graph)

    response = client.post(
        "/chat",
        json={"question": "    "}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "问题不能为空"
    graph.invoke.assert_not_called()


def test_chat_success(client, monkeypatch):
    sources = [
        {
            "source": "employee_handbook.txt",
            "content": "员工每年享有带薪年假。"
        }
    ]

    graph = Mock()
    graph.invoke.return_value = {
        "answer": "员工每年享有带薪年假。",
        "sources": sources
    }

    monkeypatch.setitem(main.app.state._state, "graph", graph)

    response = client.post(
        "/chat",
        json={
            "question": "  公司的年假政策是什么？  ",
            "chat_history": [
                {
                    "role": "user",
                    "content": "之前的问题"
                }
            ],
            "top_k": 5,
            "retrieval_mode": "evidence_aware"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "公司的年假政策是什么？"
    assert data["answer"] == "员工每年享有带薪年假。"
    assert data["sources"] == sources

    graph.invoke.assert_called_once_with({
        "question": "公司的年假政策是什么？",
        "chat_history": [
            {
                "role": "user",
                "content": "之前的问题"
            }
        ],
        "top_k": 5,
        "retrieval_mode": "evidence_aware"
    })


def test_chat_only_passes_last_six_history_messages(
    client, monkeypatch
):
    graph = Mock()
    graph.invoke.return_value = {
        "answer": "测试答案",
        "sources": []
    }

    monkeypatch.setitem(main.app.state._state, "graph", graph)

    chat_history = [
        {
            "role": "user",
            "content": f"第 {i} 条历史消息"
        }
        for i in range(10)
    ]

    response = client.post(
        "/chat",
        json={
            "question": "测试历史消息截断",
            "chat_history": chat_history
        }
    )

    assert response.status_code == 200

    initial_state = graph.invoke.call_args.args[0]

    assert len(initial_state["chat_history"]) == 6
    assert initial_state["chat_history"] == chat_history[-6:]


def test_chat_uses_default_answer_and_sources(
    client, monkeypatch
):
    graph = Mock()
    graph.invoke.return_value = {}

    monkeypatch.setitem(main.app.state._state, "graph", graph)

    response = client.post(
        "/chat",
        json={"question": "测试默认响应"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "系统没有生成答案。"
    assert data["sources"] == []


def test_chat_graph_exception_returns_500(
    client, monkeypatch
):
    graph = Mock()
    graph.invoke.side_effect = RuntimeError("模拟 Agent 执行异常")

    monkeypatch.setitem(main.app.state._state, "graph", graph)

    response = client.post(
        "/chat",
        json={"question": "触发异常"}
    )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Agent 执行失败：模拟 Agent 执行异常"
    )


# 3. Chat Request Validation

def test_chat_empty_question_returns_422(
    client, monkeypatch
):
    graph = Mock()

    monkeypatch.setitem(main.app.state._state, "graph", graph)

    response = client.post(
        "/chat",
        json={"question": ""}
    )

    assert response.status_code == 422
    graph.invoke.assert_not_called()


@pytest.mark.parametrize("top_k", [0, 11])
def test_chat_invalid_top_k_returns_422(client, top_k):
    response = client.post(
        "/chat",
        json={
            "question": "测试 top_k 参数",
            "top_k": top_k
        }
    )

    assert response.status_code == 422


def test_chat_invalid_retrieval_mode_returns_422(client):
    response = client.post(
        "/chat",
        json={
            "question": "测试检索模式",
            "retrieval_mode": "invalid_mode"
        }
    )

    assert response.status_code == 422


# 4. Knowledge Base Status API

def test_knowledge_base_status_without_rag_returns_503(client):
    response = client.get("/knowledge-base/status")

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "RAG 服务尚未完成初始化"
    )


def test_knowledge_base_status_success(
    client, monkeypatch
):
    vector_store = SimpleNamespace(
        count=Mock(return_value=128)
    )

    rag_service = SimpleNamespace(
        vector_store=vector_store
    )

    monkeypatch.setitem(main.app.state._state, "rag_service", rag_service)

    response = client.get("/knowledge-base/status")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "collection": "enterprise_knowledge",
        "document_chunks": 128
    }

    vector_store.count.assert_called_once()



# 5. FastAPI Lifespan

def test_lifespan_initializes_and_closes_services(monkeypatch):

    mock_rag_service = SimpleNamespace(
        vector_store=SimpleNamespace(
            count=Mock(return_value=128)
        )
    )

    mock_graph = Mock()

    rag_service_factory = Mock(
        return_value=mock_rag_service
    )

    graph_factory = Mock(
        return_value=mock_graph
    )

    monkeypatch.setattr(
        main,
        "RAGService",
        rag_service_factory
    )

    monkeypatch.setattr(
        main,
        "build_rag_graph",
        graph_factory
    )

    with TestClient(main.app):

        rag_service_factory.assert_called_once_with()

        graph_factory.assert_called_once_with(
            mock_rag_service
        )

        assert main.app.state.rag_service is mock_rag_service
        assert main.app.state.graph is mock_graph

        mock_rag_service.vector_store.count.assert_called_once_with()
