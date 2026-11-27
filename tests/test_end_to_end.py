
from fastapi.testclient import TestClient

import main
from rag.vector_store import ChromaVectorStore


class FakeEmbedding:
    """使用固定向量替代真实 BGE Embedding。"""

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, query):
        return [1.0, 0.0, 0.0]


class FakeReranker:
    """保留真实检索结果，只模拟重排序。"""

    def rerank(self, query, documents, top_k=None):
        results = []

        for index, item in enumerate(documents):
            result = item.copy()
            result["rerank_score"] = 1.0 - index * 0.01
            results.append(result)

        if top_k is not None:
            results = results[:top_k]

        return results


class FakeLLM:
    """返回确定性答案，避免调用外部 API。"""

    def __init__(self):
        self.messages = None

    def chat(self, messages):
        self.messages = messages
        return "星河项目的应急采购审批负责人是技术运营部。"


def test_upload_and_chat_end_to_end(tmp_path, monkeypatch):
    """测试 TXT 上传、真实入库、混合检索和 LangGraph 问答。"""

    # 1. 创建隔离的真实 ChromaDB
    rag_service = main.RAGService.__new__(main.RAGService)

    rag_service.embedding_model = FakeEmbedding()
    rag_service.vector_store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma_db")
    )
    rag_service.reranker = FakeReranker()
    rag_service.llm = FakeLLM()

    rag_service.distance_threshold = 0.50
    rag_service.default_top_k = 3

    # 2. 替换 FastAPI 生命周期中的 RAGService 初始化
    monkeypatch.setattr(
        main,
        "RAGService",
        lambda: rag_service
    )

    filename = "xinghe_policy.txt"

    document_content = (
        "星河项目应急采购管理制度。"
        "星河项目的应急采购审批负责人是技术运营部。"
        "所有应急采购申请必须经过技术运营部审批。"
        "采购申请需要记录申请原因、采购金额和审批时间。"
    )

    # 3. 启动真实 FastAPI 应用
    with TestClient(main.app) as client:

        # 4. 上传 TXT 文件
        upload_response = client.post(
            "/documents/upload",
            files={
                "file": (
                    filename,
                    document_content.encode("utf-8"),
                    "text/plain"
                )
            }
        )

        assert upload_response.status_code == 200

        upload_data = upload_response.json()

        assert upload_data["filename"] == filename
        assert upload_data["version"] == 1
        assert upload_data["skipped"] is False
        assert upload_data["chunks"] >= 1

        document_id = upload_data["document_id"]

        # 5. 验证真实 ChromaDB 入库
        assert rag_service.vector_store.count() >= 1

        stored_document = (
            rag_service.vector_store.get_document_chunks(
                document_id
            )
        )

        assert len(stored_document["ids"]) >= 1

        assert all(
            metadata["source"] == filename
            for metadata in stored_document["metadatas"]
        )

        # 6. 通过真实 LangGraph 执行问答
        chat_response = client.post(
            "/chat",
            json={
                "question": "星河项目应急采购审批负责人是谁？",
                "retrieval_mode": "hybrid",
                "top_k": 3
            }
        )

        assert chat_response.status_code == 200

        chat_data = chat_response.json()

        assert chat_data["answer"] == (
            "星河项目的应急采购审批负责人是技术运营部。"
        )

        # 7. 验证答案生成时确实使用了上传文档
        assert rag_service.llm.messages is not None

        prompt_text = str(rag_service.llm.messages)

        assert "星河项目的应急采购审批负责人是技术运营部" in prompt_text

        # 8. 验证返回来源指向刚刚上传的文件
        assert len(chat_data["sources"]) >= 1

        assert any(
            source["source"] == filename
            for source in chat_data["sources"]
        )


def test_multiple_documents_isolation_and_deletion(
    tmp_path,
    monkeypatch,
):
    """测试多文档独立存储、查询和删除。"""

    # 1. 创建隔离的 RAGService 和 ChromaDB
    rag_service = main.RAGService.__new__(main.RAGService)

    rag_service.embedding_model = FakeEmbedding()
    rag_service.vector_store = ChromaVectorStore(
        persist_directory=str(tmp_path / "chroma_db")
    )
    rag_service.reranker = FakeReranker()
    rag_service.llm = FakeLLM()

    rag_service.distance_threshold = 0.50
    rag_service.default_top_k = 3

    monkeypatch.setattr(
        main,
        "RAGService",
        lambda: rag_service
    )

    with TestClient(main.app) as client:

        # 2. 上传第一份文档
        response_a = client.post(
            "/documents/upload",
            data={"document_id": "document_a"},
            files={
                "file": (
                    "document_a.txt",
                    "星河项目的采购审批负责人是技术运营部。".encode("utf-8"),
                    "text/plain"
                )
            }
        )

        assert response_a.status_code == 200

        # 3. 上传第二份文档
        response_b = client.post(
            "/documents/upload",
            data={"document_id": "document_b"},
            files={
                "file": (
                    "document_b.txt",
                    "远航项目的预算审批负责人是财务管理部。".encode("utf-8"),
                    "text/plain"
                )
            }
        )

        assert response_b.status_code == 200

        assert rag_service.vector_store.count() == 2

        # 4. 分别查询两份文档
        document_a = rag_service.vector_store.get_document_chunks(
            "document_a"
        )

        document_b = rag_service.vector_store.get_document_chunks(
            "document_b"
        )

        assert len(document_a["ids"]) == 1
        assert len(document_b["ids"]) == 1

        assert all(
            metadata["document_id"] == "document_a"
            for metadata in document_a["metadatas"]
        )

        assert all(
            metadata["document_id"] == "document_b"
            for metadata in document_b["metadatas"]
        )

        # 5. 删除第一份文档
        delete_response = client.delete(
            "/documents/document_a"
        )

        assert delete_response.status_code == 200

        # 6. 验证第一份文档已删除
        deleted_document = (
            rag_service.vector_store.get_document_chunks(
                "document_a"
            )
        )

        assert deleted_document["ids"] == []

        # 7. 验证第二份文档仍然存在
        remaining_document = (
            rag_service.vector_store.get_document_chunks(
                "document_b"
            )
        )

        assert len(remaining_document["ids"]) == 1

        assert remaining_document["metadatas"][0]["document_id"] == (
            "document_b"
        )

        assert rag_service.vector_store.count() == 1
