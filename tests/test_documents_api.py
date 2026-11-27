from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from api.documents import process_uploaded_file


DOCUMENT_ID = "doc-001"
FILE_PATH = "temp_upload.txt"
FILENAME = "employee_handbook.txt"


def make_rag_service(get_results, collection_count=10):
    """创建模拟 RAG 服务和 Vector Store。"""
    vector_store = MagicMock()

    vector_store.get_document_chunks.side_effect = get_results
    vector_store.count.return_value = collection_count

    return SimpleNamespace(vector_store=vector_store)


def make_ingestion_service(result):
    """创建模拟文档入库服务。"""
    ingestion_service = MagicMock()
    ingestion_service.ingest_documents.return_value = result
    return ingestion_service


def test_first_upload_creates_version_1(monkeypatch):
    """首次上传成功，版本号应为 1。"""

    old_result = {
        "ids": [],
        "metadatas": []
    }

    new_result = {
        "ids": ["chunk-1", "chunk-2"],
        "metadatas": [
            {"version": 1, "file_hash": "hash-1"},
            {"version": 1, "file_hash": "hash-1"}
        ]
    }

    documents = [
        {
            "text": "员工手册内容",
            "metadata": {
                "source": "temp_upload.txt",
                "file_type": "txt"
            }
        }
    ]

    rag_service = make_rag_service(
        [old_result, new_result],
        collection_count=2
    )

    ingestion_service = make_ingestion_service({
        "success": True,
        "chunks": 2
    })

    monkeypatch.setattr(
        "api.documents.load_document",
        lambda file_path: documents
    )

    monkeypatch.setattr(
        "api.documents.DocumentIngestionService",
        lambda rag_service: ingestion_service
    )

    result = process_uploaded_file(
        FILE_PATH,
        FILENAME,
        rag_service,
        DOCUMENT_ID,
        "hash-1"
    )

    assert result["success"] is True
    assert result["skipped"] is False
    assert result["version"] == 1
    assert result["chunks"] == 2
    assert result["document_id"] == DOCUMENT_ID

    assert documents[0]["metadata"]["source"] == FILENAME

    ingestion_service.ingest_documents.assert_called_once_with(
        documents,
        document_id=DOCUMENT_ID,
        file_hash="hash-1",
        version=1
    )

    rag_service.vector_store.delete_chunks_by_ids.assert_not_called()


def test_duplicate_upload_skips_ingestion(monkeypatch):
    """相同文件哈希重复上传，应跳过入库。"""

    old_result = {
        "ids": ["chunk-1", "chunk-2"],
        "metadatas": [
            {"version": 3, "file_hash": "hash-1"},
            {"version": 3, "file_hash": "hash-1"}
        ]
    }

    rag_service = make_rag_service(
        [old_result],
        collection_count=2
    )

    def unexpected_call(*args, **kwargs):
        raise AssertionError("重复上传不应该重新解析或入库")

    monkeypatch.setattr(
        "api.documents.load_document",
        unexpected_call
    )

    monkeypatch.setattr(
        "api.documents.DocumentIngestionService",
        unexpected_call
    )

    result = process_uploaded_file(
        FILE_PATH,
        FILENAME,
        rag_service,
        DOCUMENT_ID,
        "hash-1"
    )

    assert result["success"] is True
    assert result["skipped"] is True
    assert result["version"] == 3
    assert result["chunks"] == 2

    rag_service.vector_store.get_document_chunks.assert_called_once_with(
        DOCUMENT_ID
    )

    rag_service.vector_store.delete_chunks_by_ids.assert_not_called()


def test_updated_file_increments_version_and_deletes_old_chunks(monkeypatch):
    """文件内容变化后，版本号递增，验证成功后删除旧版本。"""

    old_result = {
        "ids": ["old-1", "old-2"],
        "metadatas": [
            {"version": 2, "file_hash": "old-hash"},
            {"version": 2, "file_hash": "old-hash"}
        ]
    }

    new_result = {
        "ids": [
            "old-1",
            "old-2",
            "new-1",
            "new-2"
        ],
        "metadatas": [
            {"version": 2, "file_hash": "old-hash"},
            {"version": 2, "file_hash": "old-hash"},
            {"version": 3, "file_hash": "new-hash"},
            {"version": 3, "file_hash": "new-hash"}
        ]
    }

    documents = [
        {
            "text": "更新后的员工手册",
            "metadata": {}
        }
    ]

    rag_service = make_rag_service(
        [old_result, new_result],
        collection_count=2
    )

    ingestion_service = make_ingestion_service({
        "success": True,
        "chunks": 2
    })

    monkeypatch.setattr(
        "api.documents.load_document",
        lambda file_path: documents
    )

    monkeypatch.setattr(
        "api.documents.DocumentIngestionService",
        lambda rag_service: ingestion_service
    )

    result = process_uploaded_file(
        FILE_PATH,
        FILENAME,
        rag_service,
        DOCUMENT_ID,
        "new-hash"
    )

    assert result["success"] is True
    assert result["skipped"] is False
    assert result["version"] == 3
    assert result["chunks"] == 2
    assert result["message"] == "文档更新成功"

    ingestion_service.ingest_documents.assert_called_once_with(
        documents,
        document_id=DOCUMENT_ID,
        file_hash="new-hash",
        version=3
    )

    rag_service.vector_store.delete_chunks_by_ids.assert_called_once_with(
        ["old-1", "old-2"]
    )


def test_verification_failure_deletes_new_chunks_and_preserves_old(monkeypatch):
    """新版本验证失败，只清理新版本，不删除旧版本。"""

    old_result = {
        "ids": ["old-1"],
        "metadatas": [
            {"version": 2, "file_hash": "old-hash"}
        ]
    }

    new_result = {
        "ids": [
            "old-1",
            "new-1"
        ],
        "metadatas": [
            {"version": 2, "file_hash": "old-hash"},
            {"version": 3, "file_hash": "new-hash"}
        ]
    }

    documents = [
        {
            "text": "更新后的内容",
            "metadata": {}
        }
    ]

    rag_service = make_rag_service(
        [old_result, new_result]
    )

    ingestion_service = make_ingestion_service({
        "success": True,
        "chunks": 2
    })

    monkeypatch.setattr(
        "api.documents.load_document",
        lambda file_path: documents
    )

    monkeypatch.setattr(
        "api.documents.DocumentIngestionService",
        lambda rag_service: ingestion_service
    )

    with pytest.raises(
        RuntimeError,
        match="新版本写入验证失败"
    ):
        process_uploaded_file(
            FILE_PATH,
            FILENAME,
            rag_service,
            DOCUMENT_ID,
            "new-hash"
        )

    # 只删除已经识别出的新版本文本块。
    rag_service.vector_store.delete_chunks_by_ids.assert_called_once_with(
        ["new-1"]
    )

    # 不应删除旧版本。
    assert (
        ["old-1"]
        not in rag_service.vector_store.delete_chunks_by_ids.call_args_list
    )


def test_ingestion_failure_preserves_old_chunks(monkeypatch):
    """新版本入库失败，不删除旧版本。"""

    old_result = {
        "ids": ["old-1", "old-2"],
        "metadatas": [
            {"version": 2, "file_hash": "old-hash"},
            {"version": 2, "file_hash": "old-hash"}
        ]
    }

    documents = [
        {
            "text": "新文档内容",
            "metadata": {}
        }
    ]

    rag_service = make_rag_service([old_result])

    ingestion_service = make_ingestion_service({
        "success": False,
        "message": "Embedding 失败",
        "chunks": 0
    })

    monkeypatch.setattr(
        "api.documents.load_document",
        lambda file_path: documents
    )

    monkeypatch.setattr(
        "api.documents.DocumentIngestionService",
        lambda rag_service: ingestion_service
    )

    result = process_uploaded_file(
        FILE_PATH,
        FILENAME,
        rag_service,
        DOCUMENT_ID,
        "new-hash"
    )

    assert result["success"] is False
    assert result["message"] == "Embedding 失败"

    # 入库失败后，不继续进行新版本验证。
    rag_service.vector_store.get_document_chunks.assert_called_once_with(
        DOCUMENT_ID
    )

    # 旧版本必须保留。
    rag_service.vector_store.delete_chunks_by_ids.assert_not_called()


def test_version_number_uses_maximum_existing_version(monkeypatch):
    """旧版本元数据不完整时，仍使用最大有效版本号递增。"""

    old_result = {
        "ids": [
            "old-1",
            "old-2",
            "old-3",
            "old-4"
        ],
        "metadatas": [
            None,
            {},
            {"version": 3, "file_hash": "old-hash"},
            {"version": 1}
        ]
    }

    new_result = {
        "ids": [
            "old-1",
            "old-2",
            "old-3",
            "old-4",
            "new-1"
        ],
        "metadatas": [
            None,
            {},
            {"version": 3, "file_hash": "old-hash"},
            {"version": 1},
            {"version": 4, "file_hash": "new-hash"}
        ]
    }

    documents = [
        {
            "text": "新版本文档",
            "metadata": {}
        }
    ]

    rag_service = make_rag_service(
        [old_result, new_result],
        collection_count=1
    )

    ingestion_service = make_ingestion_service({
        "success": True,
        "chunks": 1
    })

    monkeypatch.setattr(
        "api.documents.load_document",
        lambda file_path: documents
    )

    monkeypatch.setattr(
        "api.documents.DocumentIngestionService",
        lambda rag_service: ingestion_service
    )

    result = process_uploaded_file(
        FILE_PATH,
        FILENAME,
        rag_service,
        DOCUMENT_ID,
        "new-hash"
    )

    assert result["success"] is True
    assert result["version"] == 4

    ingestion_service.ingest_documents.assert_called_once_with(
        documents,
        document_id=DOCUMENT_ID,
        file_hash="new-hash",
        version=4
    )

    rag_service.vector_store.delete_chunks_by_ids.assert_called_once_with(
        ["old-1", "old-2", "old-3", "old-4"]
    )
