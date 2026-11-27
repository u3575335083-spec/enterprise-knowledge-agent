
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import anyio
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from api import documents as documents_api


# ============================================================
# 测试环境
# ============================================================

def create_test_client(rag_service=None):
    """
    创建独立 FastAPI 测试应用。

    不使用 main.app 的 lifespan，
    避免初始化真实 RAG、BGE 和 ChromaDB。
    """
    app = FastAPI()
    app.include_router(documents_api.router)

    if rag_service is not None:
        app.state.rag_service = rag_service

    return TestClient(app)


@pytest.fixture
def mock_rag_service():
    rag_service = SimpleNamespace(
        vector_store=MagicMock()
    )

    return rag_service


# ============================================================
# 1. GET /documents
# ============================================================

def test_list_documents_success(mock_rag_service):
    mock_rag_service.vector_store.list_documents.return_value = [
        {
            "document_id": "doc-001",
            "filename": "employee_handbook.txt"
        },
        {
            "document_id": "doc-002",
            "filename": "company_policy.pdf"
        }
    ]

    client = create_test_client(mock_rag_service)

    response = client.get("/documents")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["total"] == 2
    assert len(data["documents"]) == 2

    mock_rag_service.vector_store.list_documents.assert_called_once()


def test_list_documents_empty(mock_rag_service):
    mock_rag_service.vector_store.list_documents.return_value = []

    client = create_test_client(mock_rag_service)

    response = client.get("/documents")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["total"] == 0
    assert data["documents"] == []


def test_list_documents_without_rag_service():
    client = create_test_client()

    response = client.get("/documents")

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG 服务尚未完成初始化"


# ============================================================
# 2. GET /documents/{document_id}
# ============================================================

def test_get_document_success(mock_rag_service):
    mock_rag_service.vector_store.get_document_chunks.return_value = {
        "ids": ["chunk-001", "chunk-002"],
        "documents": [
            "员工入职后需要完成相关培训。",
            "员工应遵守公司的考勤制度。"
        ],
        "metadatas": [
            {
                "source": "employee_handbook.txt",
                "version": 1
            },
            {
                "source": "employee_handbook.txt",
                "version": 1
            }
        ]
    }

    client = create_test_client(mock_rag_service)

    response = client.get("/documents/doc-001")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["document_id"] == "doc-001"
    assert data["total_chunks"] == 2

    assert len(data["chunks"]) == 2

    assert data["chunks"][0]["chunk_id"] == "chunk-001"
    assert data["chunks"][0]["content"] == "员工入职后需要完成相关培训。"

    assert data["chunks"][1]["metadata"]["version"] == 1

    mock_rag_service.vector_store.get_document_chunks.assert_called_once_with(
        "doc-001"
    )


def test_get_document_not_found(mock_rag_service):
    mock_rag_service.vector_store.get_document_chunks.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": []
    }

    client = create_test_client(mock_rag_service)

    response = client.get("/documents/nonexistent")

    assert response.status_code == 404
    assert response.json()["detail"] == "文档不存在"


def test_get_document_without_rag_service():
    client = create_test_client()

    response = client.get("/documents/doc-001")

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG 服务尚未完成初始化"


# ============================================================
# 3. DELETE /documents/{document_id}
# ============================================================

def test_delete_document_success(mock_rag_service):
    # 第一次查询：文档存在
    # 第二次查询：删除后文档不存在
    mock_rag_service.vector_store.get_document_chunks.side_effect = [
        {
            "ids": ["chunk-001", "chunk-002"],
            "documents": [],
            "metadatas": []
        },
        {
            "ids": [],
            "documents": [],
            "metadatas": []
        }
    ]

    mock_rag_service.vector_store.delete_document.return_value = 2
    mock_rag_service.vector_store.count.return_value = 10

    client = create_test_client(mock_rag_service)

    response = client.delete("/documents/doc-001")

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["document_id"] == "doc-001"
    assert data["deleted_chunks"] == 2
    assert data["collection_count"] == 10

    mock_rag_service.vector_store.delete_document.assert_called_once_with(
        "doc-001"
    )

    assert (
        mock_rag_service.vector_store.get_document_chunks.call_count
        == 2
    )


def test_delete_document_not_found(mock_rag_service):
    mock_rag_service.vector_store.get_document_chunks.return_value = {
        "ids": [],
        "documents": [],
        "metadatas": []
    }

    client = create_test_client(mock_rag_service)

    response = client.delete("/documents/nonexistent")

    assert response.status_code == 404
    assert response.json()["detail"] == "文档不存在，无需删除"

    mock_rag_service.vector_store.delete_document.assert_not_called()


def test_delete_document_verification_failed(mock_rag_service):
    # 删除前后都能查询到文档，模拟删除未完成
    mock_rag_service.vector_store.get_document_chunks.side_effect = [
        {
            "ids": ["chunk-001"],
            "documents": [],
            "metadatas": []
        },
        {
            "ids": ["chunk-001"],
            "documents": [],
            "metadatas": []
        }
    ]

    mock_rag_service.vector_store.delete_document.return_value = 0

    client = create_test_client(mock_rag_service)

    response = client.delete("/documents/doc-001")

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "文档删除未完成，请检查向量数据库"
    )


def test_delete_document_without_rag_service():
    client = create_test_client()

    response = client.delete("/documents/doc-001")

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG 服务尚未完成初始化"


# ============================================================
# 4. POST /documents/upload
# ============================================================

def test_upload_document_success(monkeypatch, mock_rag_service):
    """
    测试上传成功，并验证临时文件在请求结束后被清理。
    """

    captured_paths = []

    def mock_process_uploaded_file(
        file_path,
        original_filename,
        rag_service,
        document_id,
        file_hash
    ):
        captured_paths.append(file_path)

        # 处理过程中临时文件应该存在
        assert Path(file_path).exists()

        assert original_filename == "employee_handbook.txt"
        assert rag_service is mock_rag_service
        assert document_id == "doc-001"
        assert len(file_hash) == 64

        return {
            "success": True,
            "skipped": False,
            "message": "首次入库成功",
            "document_id": "doc-001",
            "version": 1,
            "chunks": 5,
            "collection_count": 5
        }

    monkeypatch.setattr(
        documents_api,
        "process_uploaded_file",
        mock_process_uploaded_file
    )

    client = create_test_client(mock_rag_service)

    response = client.post(
        "/documents/upload",
        data={"document_id": "doc-001"},
        files={
            "file": (
                "employee_handbook.txt",
                b"Employee handbook content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["filename"] == "employee_handbook.txt"
    assert data["document_id"] == "doc-001"
    assert data["version"] == 1
    assert data["skipped"] is False
    assert data["chunks"] == 5
    assert data["collection_count"] == 5

    assert len(captured_paths) == 1

    # 请求结束后，临时文件应该已经被删除
    assert not Path(captured_paths[0]).exists()


def test_upload_document_duplicate_skipped(
    monkeypatch,
    mock_rag_service
):
    """
    测试重复上传相同文件时跳过入库。
    """

    mock_process = MagicMock(
        return_value={
            "success": True,
            "skipped": True,
            "message": "文件内容未变化，无需重复入库",
            "document_id": "doc-001",
            "version": 1,
            "chunks": 5,
            "collection_count": 5
        }
    )

    monkeypatch.setattr(
        documents_api,
        "process_uploaded_file",
        mock_process
    )

    client = create_test_client(mock_rag_service)

    response = client.post(
        "/documents/upload",
        data={"document_id": "doc-001"},
        files={
            "file": (
                "employee_handbook.txt",
                b"Employee handbook content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["skipped"] is True
    assert data["version"] == 1


def test_upload_document_unsupported_extension():
    client = create_test_client()

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "malware.exe",
                b"some content",
                "application/octet-stream"
            )
        }
    )

    assert response.status_code == 400

    assert response.json()["detail"] == (
        "仅支持 TXT、PDF、DOCX、MD 文件"
    )


def test_upload_document_blank_document_id():
    client = create_test_client()

    response = client.post(
        "/documents/upload",
        data={"document_id": "   "},
        files={
            "file": (
                "employee_handbook.txt",
                b"some content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "document_id 不能为空字符串"


def test_upload_document_without_rag_service():
    client = create_test_client()

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "employee_handbook.txt",
                b"some content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "RAG 服务尚未完成初始化"


def test_upload_document_without_filename():
    """
    文件名为 None 时，应返回 HTTP 400。
    """

    file = UploadFile(
        file=BytesIO(b"some content"),
        filename=None
    )

    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace()
        )
    )

    async def call_upload():
        return await documents_api.upload_document(
            request=request,
            file=file
        )

    with pytest.raises(HTTPException) as exc_info:
        anyio.run(call_upload)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "文件名不能为空"


def test_upload_document_empty_file(mock_rag_service):
    client = create_test_client(mock_rag_service)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "empty.txt",
                b"",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "上传文件为空"


def test_upload_document_too_large(mock_rag_service):
    client = create_test_client(mock_rag_service)

    # 20 MB + 1 byte
    large_content = b"x" * (20 * 1024 * 1024 + 1)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "large.txt",
                large_content,
                "text/plain"
            )
        }
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "文件不能超过 20 MB"


def test_upload_document_ingestion_failed(
    monkeypatch,
    mock_rag_service
):
    mock_process = MagicMock(
        return_value={
            "success": False,
            "message": "文档入库失败"
        }
    )

    monkeypatch.setattr(
        documents_api,
        "process_uploaded_file",
        mock_process
    )

    client = create_test_client(mock_rag_service)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "employee_handbook.txt",
                b"some content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "文档入库失败"


def test_upload_document_unexpected_exception(
    monkeypatch,
    mock_rag_service
):
    mock_process = MagicMock(
        side_effect=RuntimeError("模拟文档处理异常")
    )

    monkeypatch.setattr(
        documents_api,
        "process_uploaded_file",
        mock_process
    )

    client = create_test_client(mock_rag_service)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "employee_handbook.txt",
                b"some content",
                "text/plain"
            )
        }
    )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "文档处理失败：模拟文档处理异常"
    )
