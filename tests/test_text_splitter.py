
import pytest

from rag.text_splitter import split_text, split_documents


def test_split_text_basic():
    """测试基本文本切分。"""
    text = "A" * 10

    chunks = split_text(
        text,
        chunk_size=4,
        overlap=1,
    )

    assert chunks == [
        "AAAA",
        "AAAA",
        "AAAA",
    ]


def test_split_text_overlap():
    """测试相邻 Chunk 的重叠内容。"""
    text = "ABCDEFGHIJ"

    chunks = split_text(
        text,
        chunk_size=5,
        overlap=2,
    )

    assert chunks == [
        "ABCDE",
        "DEFGH",
        "GHIJ",
    ]


def test_split_text_empty():
    """测试空文本。"""
    assert split_text("") == []


def test_split_text_whitespace():
    """测试纯空白文本。"""
    assert split_text("   \n   ") == []


def test_split_text_invalid_chunk_size():
    """测试非法 Chunk 长度。"""
    with pytest.raises(ValueError):
        split_text("Hello", chunk_size=0)


def test_split_text_invalid_overlap():
    """测试非法重叠长度。"""
    with pytest.raises(ValueError):
        split_text("Hello", chunk_size=5, overlap=5)


def test_split_documents():
    """测试多个文档切分及元数据保留。"""
    documents = [
        {
            "text": "ABCDEFGHIJ",
            "metadata": {
                "source": "document_a.txt",
                "file_type": "txt",
            },
        },
        {
            "text": "123456",
            "metadata": {
                "source": "document_b.txt",
                "file_type": "txt",
            },
        },
    ]

    chunks = split_documents(
        documents,
        chunk_size=5,
        overlap=2,
    )

    assert len(chunks) == 5

    assert chunks[0]["text"] == "ABCDE"
    assert chunks[0]["metadata"]["source"] == "document_a.txt"
    assert chunks[0]["metadata"]["chunk_index"] == 0

    assert chunks[1]["metadata"]["chunk_index"] == 1

    assert chunks[3]["metadata"]["source"] == "document_b.txt"
    assert chunks[3]["metadata"]["chunk_index"] == 0
    assert chunks[4]["metadata"]["chunk_index"] == 1


def test_split_documents_preserves_metadata():
    """测试原始元数据不会丢失。"""
    documents = [
        {
            "text": "Hello World",
            "metadata": {
                "source": "test.txt",
                "document_id": "doc001",
                "version": 2,
            },
        }
    ]

    chunks = split_documents(
        documents,
        chunk_size=20,
        overlap=0,
    )

    assert chunks[0]["metadata"]["source"] == "test.txt"
    assert chunks[0]["metadata"]["document_id"] == "doc001"
    assert chunks[0]["metadata"]["version"] == 2
    assert chunks[0]["metadata"]["chunk_index"] == 0
