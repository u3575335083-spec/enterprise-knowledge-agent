
import pytest
from unittest.mock import MagicMock, call

from rag.ingestion import DocumentIngestionService


@pytest.fixture
def rag_service():
    """构造 Mock RAGService，避免加载真实模型和数据库。"""
    service = MagicMock()

    service.embedding_model.embed_documents.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    service.vector_store.count.return_value = 10

    return service


@pytest.fixture
def ingestion_service(rag_service):
    return DocumentIngestionService(rag_service)


@pytest.fixture
def sample_documents():
    return [
        {
            "text": "这是第一份测试文档内容。",
            "metadata": {
                "source": "test_a.txt",
                "file_type": "txt",
            },
        }
    ]


@pytest.fixture
def sample_chunks():
    return [
        {
            "text": "这是第一段文本。",
            "metadata": {
                "source": "test_a.txt",
                "file_type": "txt",
                "chunk_index": 0,
            },
        },
        {
            "text": "这是第二段文本。",
            "metadata": {
                "source": "test_a.txt",
                "file_type": "txt",
                "chunk_index": 1,
            },
        },
    ]


def test_ingest_documents_success(
    ingestion_service,
    rag_service,
    sample_documents,
    sample_chunks,
    monkeypatch,
):
    """测试正常文档入库流程。"""

    split_mock = MagicMock(return_value=sample_chunks)

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        split_mock,
    )

    result = ingestion_service.ingest_documents(
        sample_documents
    )

    # 检查文档切分
    split_mock.assert_called_once_with(
        sample_documents,
        chunk_size=300,
        overlap=50,
    )

    # 检查 Embedding 调用
    rag_service.embedding_model.embed_documents.assert_called_once_with(
        [
            "这是第一段文本。",
            "这是第二段文本。",
        ]
    )

    # 检查向量入库
    rag_service.vector_store.add_chunks.assert_called_once_with(
        sample_chunks,
        rag_service.embedding_model.embed_documents.return_value,
    )

    # 检查返回结果
    assert result == {
        "success": True,
        "message": "文档入库成功",
        "document_id": None,
        "version": 1,
        "chunks": 2,
        "collection_count": 10,
    }


def test_ingest_documents_with_metadata(
    ingestion_service,
    rag_service,
    sample_documents,
    sample_chunks,
    monkeypatch,
):
    """测试 document_id、version 和 file_hash 元数据写入。"""

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        MagicMock(return_value=sample_chunks),
    )

    result = ingestion_service.ingest_documents(
        sample_documents,
        document_id="doc001",
        file_hash="abc123",
        version=2,
    )

    for chunk in sample_chunks:
        assert chunk["metadata"]["document_id"] == "doc001"
        assert chunk["metadata"]["version"] == 2
        assert chunk["metadata"]["file_hash"] == "abc123"

    assert result["success"] is True
    assert result["version"] == 2


def test_ingest_documents_without_optional_metadata(
    ingestion_service,
    rag_service,
    sample_documents,
    sample_chunks,
    monkeypatch,
):
    """测试不传入可选文档管理元数据。"""

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        MagicMock(return_value=sample_chunks),
    )

    ingestion_service.ingest_documents(
        sample_documents
    )

    for chunk in sample_chunks:
        assert "document_id" not in chunk["metadata"]
        assert "version" not in chunk["metadata"]
        assert "file_hash" not in chunk["metadata"]


def test_ingest_documents_empty_documents(
    ingestion_service,
    rag_service,
    monkeypatch,
):
    """测试输入空文档列表。"""

    split_mock = MagicMock()

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        split_mock,
    )

    result = ingestion_service.ingest_documents([])

    assert result == {
        "success": False,
        "message": "没有读取到有效文档内容",
        "chunks": 0,
    }

    split_mock.assert_not_called()

    rag_service.embedding_model.embed_documents.assert_not_called()
    rag_service.vector_store.add_chunks.assert_not_called()
    rag_service.vector_store.count.assert_not_called()


def test_ingest_documents_no_chunks(
    ingestion_service,
    rag_service,
    sample_documents,
    monkeypatch,
):
    """测试文档切分后没有生成有效文本块。"""

    split_mock = MagicMock(return_value=[])

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        split_mock,
    )

    result = ingestion_service.ingest_documents(
        sample_documents
    )

    assert result == {
        "success": False,
        "message": "文档切分后没有生成有效文本块",
        "chunks": 0,
    }

    split_mock.assert_called_once()

    rag_service.embedding_model.embed_documents.assert_not_called()
    rag_service.vector_store.add_chunks.assert_not_called()
    rag_service.vector_store.count.assert_not_called()


def test_ingest_documents_embedding_failure(
    ingestion_service,
    rag_service,
    sample_documents,
    sample_chunks,
    monkeypatch,
):
    """测试 Embedding 生成失败时异常向上传递。"""

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        MagicMock(return_value=sample_chunks),
    )

    rag_service.embedding_model.embed_documents.side_effect = (
        RuntimeError("Embedding failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding failed",
    ):
        ingestion_service.ingest_documents(
            sample_documents
        )

    rag_service.vector_store.add_chunks.assert_not_called()


def test_ingest_documents_vector_store_failure(
    ingestion_service,
    rag_service,
    sample_documents,
    sample_chunks,
    monkeypatch,
):
    """测试向量数据库写入失败时异常向上传递。"""

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        MagicMock(return_value=sample_chunks),
    )

    rag_service.vector_store.add_chunks.side_effect = (
        RuntimeError("Vector store failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Vector store failed",
    ):
        ingestion_service.ingest_documents(
            sample_documents
        )

    rag_service.embedding_model.embed_documents.assert_called_once()
    rag_service.vector_store.add_chunks.assert_called_once()
    rag_service.vector_store.count.assert_not_called()


def test_ingest_documents_custom_version(
    ingestion_service,
    rag_service,
    sample_documents,
    sample_chunks,
    monkeypatch,
):
    """测试自定义版本号。"""

    monkeypatch.setattr(
        "rag.ingestion.split_documents",
        MagicMock(return_value=sample_chunks),
    )

    result = ingestion_service.ingest_documents(
        sample_documents,
        document_id="doc002",
        version=5,
    )

    assert result["version"] == 5

    for chunk in sample_chunks:
        assert chunk["metadata"]["document_id"] == "doc002"
        assert chunk["metadata"]["version"] == 5
