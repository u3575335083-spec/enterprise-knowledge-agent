
import hashlib

import numpy as np
import pytest

from rag.vector_store import ChromaVectorStore


class FakeCollection:
    """模拟 ChromaDB Collection。"""

    def __init__(self):
        self.records = {}

    def count(self):
        return len(self.records)

    def upsert(
        self,
        ids,
        documents,
        metadatas,
        embeddings
    ):
        for chunk_id, document, metadata, embedding in zip(
            ids,
            documents,
            metadatas,
            embeddings
        ):
            self.records[chunk_id] = {
                "document": document,
                "metadata": metadata,
                "embedding": embedding
            }

    def query(self, query_embeddings, n_results):
        records = list(self.records.items())[:n_results]

        return {
            "ids": [[item[0] for item in records]],
            "documents": [
                [item[1]["document"] for item in records]
            ],
            "metadatas": [
                [item[1]["metadata"] for item in records]
            ],
            "distances": [
                [0.1 for _ in records]
            ]
        }

    def get(self, include=None, where=None):
        records = list(self.records.items())

        if where:
            for key, value in where.items():
                records = [
                    item
                    for item in records
                    if item[1]["metadata"].get(key) == value
                ]

        result = {
            "ids": [item[0] for item in records]
        }

        if include and "documents" in include:
            result["documents"] = [
                item[1]["document"]
                for item in records
            ]

        if include and "metadatas" in include:
            result["metadatas"] = [
                item[1]["metadata"]
                for item in records
            ]

        return result

    def delete(self, ids):
        for chunk_id in ids:
            self.records.pop(chunk_id, None)


class FakeClient:
    """模拟 ChromaDB PersistentClient。"""

    def __init__(self):
        self.collections = {}
        self.create_calls = []

    def get_or_create_collection(
        self,
        name,
        metadata=None
    ):
        self.create_calls.append({
            "name": name,
            "metadata": metadata
        })

        if name not in self.collections:
            self.collections[name] = FakeCollection()

        return self.collections[name]

    def delete_collection(self, name):
        self.collections.pop(name, None)


@pytest.fixture
def vector_store(monkeypatch):
    """
    使用 Fake ChromaDB 初始化 Vector Store。
    不访问真实数据库。
    """

    import rag.vector_store as vector_store_module

    fake_client = FakeClient()

    monkeypatch.setattr(
        vector_store_module.chromadb,
        "PersistentClient",
        lambda path: fake_client
    )

    store = ChromaVectorStore(
        persist_directory="./fake_test_db"
    )

    return store


def make_chunk(
    text,
    source="employee_handbook.txt",
    document_id="doc_001",
    version=1,
    **extra_metadata
):
    metadata = {
        "source": source,
        "document_id": document_id,
        "version": version,
        **extra_metadata
    }

    return {
        "text": text,
        "metadata": metadata
    }


def test_vector_store_initialization(vector_store):
    assert vector_store.collection is not None

    assert vector_store.count() == 0


def test_add_chunks(vector_store):
    chunks = [
        make_chunk(
            "员工每年享有5天带薪年假。",
            chunk_index=0
        ),
        make_chunk(
            "公司的工作时间是周一至周五。",
            chunk_index=1
        )
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ]

    vector_store.add_chunks(chunks, embeddings)

    assert vector_store.count() == 2

    records = vector_store.collection.records

    assert len(records) == 2

    documents = [
        item["document"]
        for item in records.values()
    ]

    assert "员工每年享有5天带薪年假。" in documents
    assert "公司的工作时间是周一至周五。" in documents


def test_add_chunks_with_numpy_embeddings(vector_store):
    chunks = [
        make_chunk(
            "员工享有带薪年假。",
            chunk_index=0
        )
    ]

    embeddings = np.array([
        [0.1, 0.2, 0.3]
    ])

    vector_store.add_chunks(chunks, embeddings)

    assert vector_store.count() == 1


def test_add_chunks_metadata_filters_none(vector_store):
    chunks = [
        {
            "text": "员工年假政策。",
            "metadata": {
                "source": "handbook.txt",
                "document_id": "doc_001",
                "optional_field": None
            }
        }
    ]

    vector_store.add_chunks(
        chunks,
        [[0.1, 0.2, 0.3]]
    )

    metadata = next(
        iter(vector_store.collection.records.values())
    )["metadata"]

    assert "optional_field" not in metadata


def test_add_chunks_rejects_mismatched_lengths(vector_store):
    chunks = [
        make_chunk("员工年假政策。")
    ]

    embeddings = []

    with pytest.raises(
        ValueError,
        match="文本块数量与向量数量不一致"
    ):
        vector_store.add_chunks(chunks, embeddings)


def test_add_empty_chunks(vector_store):
    vector_store.add_chunks([], [])

    assert vector_store.count() == 0


def test_add_chunks_generates_stable_id(vector_store):
    chunk = make_chunk(
        "员工年假政策。",
        chunk_index=0
    )

    metadata = chunk["metadata"]

    raw_id = (
        str(metadata.get("source", "unknown"))
        + str(metadata.get("document_id", "legacy"))
        + str(metadata.get("version", 1))
        + str(metadata.get("page", ""))
        + str(metadata.get("chunk_index", ""))
        + chunk["text"]
    )

    expected_id = hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()

    vector_store.add_chunks(
        [chunk],
        [[0.1, 0.2, 0.3]]
    )

    assert expected_id in vector_store.collection.records


def test_search(vector_store):
    chunks = [
        make_chunk(
            "员工每年享有5天带薪年假。",
            chunk_index=0
        ),
        make_chunk(
            "公司的工作时间是周一至周五。",
            chunk_index=1
        )
    ]

    vector_store.add_chunks(
        chunks,
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
    )

    results = vector_store.search(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=2
    )

    assert len(results["ids"][0]) == 2
    assert len(results["documents"][0]) == 2
    assert len(results["metadatas"][0]) == 2
    assert len(results["distances"][0]) == 2


def test_search_with_numpy_embedding(vector_store):
    vector_store.add_chunks(
        [make_chunk("员工年假政策。")],
        [[0.1, 0.2, 0.3]]
    )

    results = vector_store.search(
        query_embedding=np.array([0.1, 0.2, 0.3]),
        top_k=1
    )

    assert len(results["ids"][0]) == 1


def test_search_empty_collection(vector_store):
    results = vector_store.search(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=3
    )

    assert results == {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]]
    }


def test_search_rejects_invalid_top_k(vector_store):
    with pytest.raises(
        ValueError,
        match="top_k 必须大于 0"
    ):
        vector_store.search(
            query_embedding=[0.1, 0.2],
            top_k=0
        )


def test_tokenize():
    tokens = ChromaVectorStore._tokenize(
        "员工年假政策 ABC 123 !!!"
    )

    assert tokens
    assert all(isinstance(token, str) for token in tokens)
    assert all(token.strip() for token in tokens)
    assert "!!!" not in tokens


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        None,
        123
    ]
)
def test_tokenize_invalid_input(text):
    assert ChromaVectorStore._tokenize(text) == []


def test_keyword_search(vector_store):
    chunks = [
        make_chunk(
            "员工年假政策规定员工每年享有带薪年假。",
            document_id="doc_001",
            chunk_index=0
        ),
        make_chunk(
            "公司的报销政策规定了差旅费用报销流程。",
            document_id="doc_002",
            chunk_index=0
        )
    ]

    vector_store.add_chunks(
        chunks,
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
    )

    results = vector_store.keyword_search(
        query="年假政策",
        top_k=2
    )

    assert len(results) >= 1

    assert all(
        "id" in item
        and "text" in item
        and "metadata" in item
        and "score" in item
        for item in results
    )

    assert results[0]["metadata"]["document_id"] == "doc_001"


def test_keyword_search_empty_query(vector_store):
    assert vector_store.keyword_search("") == []
    assert vector_store.keyword_search("   ") == []


def test_keyword_search_rejects_invalid_top_k(vector_store):
    with pytest.raises(
        ValueError,
        match="top_k 必须大于 0"
    ):
        vector_store.keyword_search(
            query="年假政策",
            top_k=0
        )


def test_hybrid_search(vector_store, monkeypatch):
    vector_results = {
        "ids": [["chunk_001", "chunk_002"]],
        "documents": [
            ["员工年假政策。", "公司工作时间。"]
        ],
        "metadatas": [
            [
                {"document_id": "doc_001"},
                {"document_id": "doc_002"}
            ]
        ],
        "distances": [[0.1, 0.2]]
    }

    keyword_results = [
        {
            "id": "chunk_002",
            "text": "公司工作时间。",
            "metadata": {"document_id": "doc_002"},
            "score": 2.5
        },
        {
            "id": "chunk_003",
            "text": "员工请假制度。",
            "metadata": {"document_id": "doc_003"},
            "score": 1.5
        }
    ]

    monkeypatch.setattr(
        vector_store,
        "search",
        lambda query_embedding, top_k: vector_results
    )

    monkeypatch.setattr(
        vector_store,
        "keyword_search",
        lambda query, top_k: keyword_results
    )

    results = vector_store.hybrid_search(
        query="员工制度",
        query_embedding=[0.1, 0.2, 0.3],
        top_k=3,
        candidate_k=5,
        rrf_k=60
    )

    assert len(results) == 3

    # chunk_002 同时被两路检索命中，
    # RRF 分数应该高于只被一路命中的结果。
    assert results[0]["id"] == "chunk_002"

    assert results[0]["vector_rank"] == 2
    assert results[0]["keyword_rank"] == 1

    expected_score = (
        1 / (60 + 2)
        + 1 / (60 + 1)
    )

    assert results[0]["rrf_score"] == pytest.approx(
        expected_score
    )

    assert results[0]["bm25_score"] == 2.5


def test_hybrid_search_empty_query(vector_store):
    assert vector_store.hybrid_search(
        query="",
        query_embedding=[0.1, 0.2, 0.3]
    ) == []


@pytest.mark.parametrize(
    "kwargs, error_message",
    [
        (
            {"top_k": 0},
            "top_k 必须大于 0"
        ),
        (
            {"candidate_k": 0},
            "candidate_k 必须大于 0"
        ),
        (
            {"rrf_k": 0},
            "rrf_k 必须大于 0"
        )
    ]
)
def test_hybrid_search_invalid_parameters(
    vector_store,
    kwargs,
    error_message
):
    params = {
        "query": "员工年假政策",
        "query_embedding": [0.1, 0.2, 0.3]
    }

    params.update(kwargs)

    with pytest.raises(
        ValueError,
        match=error_message
    ):
        vector_store.hybrid_search(**params)


def test_count(vector_store):
    assert vector_store.count() == 0

    vector_store.add_chunks(
        [make_chunk("员工年假政策。")],
        [[0.1, 0.2, 0.3]]
    )

    assert vector_store.count() == 1


def test_get_document_chunks(vector_store):
    vector_store.add_chunks(
        [
            make_chunk(
                "文档一内容。",
                document_id="doc_001"
            ),
            make_chunk(
                "文档二内容。",
                document_id="doc_002"
            )
        ],
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
    )

    results = vector_store.get_document_chunks(
        "doc_001"
    )

    assert len(results["ids"]) == 1
    assert results["metadatas"][0]["document_id"] == "doc_001"


def test_delete_chunks_by_ids(vector_store):
    vector_store.add_chunks(
        [
            make_chunk("文本块一。", chunk_index=0),
            make_chunk("文本块二。", chunk_index=1)
        ],
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
    )

    chunk_ids = list(vector_store.collection.records.keys())

    deleted_count = vector_store.delete_chunks_by_ids(
        [chunk_ids[0]]
    )

    assert deleted_count == 1
    assert vector_store.count() == 1


def test_delete_chunks_by_empty_ids(vector_store):
    assert vector_store.delete_chunks_by_ids([]) == 0


def test_delete_document(vector_store):
    vector_store.add_chunks(
        [
            make_chunk(
                "文档一内容。",
                document_id="doc_001",
                chunk_index=0
            ),
            make_chunk(
                "文档一第二段。",
                document_id="doc_001",
                chunk_index=1
            ),
            make_chunk(
                "文档二内容。",
                document_id="doc_002",
                chunk_index=0
            )
        ],
        [
            [0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4],
            [0.4, 0.5, 0.6]
        ]
    )

    deleted_count = vector_store.delete_document(
        "doc_001"
    )

    assert deleted_count == 2
    assert vector_store.count() == 1

    remaining = vector_store.list_documents()

    assert len(remaining) == 1
    assert remaining[0]["document_id"] == "doc_002"


def test_list_documents(vector_store):
    vector_store.add_chunks(
        [
            make_chunk(
                "第一段。",
                document_id="doc_001",
                source="handbook.txt",
                file_type="txt",
                file_hash="hash_001",
                version=2,
                chunk_index=0
            ),
            make_chunk(
                "第二段。",
                document_id="doc_001",
                source="handbook.txt",
                file_type="txt",
                file_hash="hash_001",
                version=2,
                chunk_index=1
            ),
            make_chunk(
                "另一份文档。",
                document_id="doc_002",
                source="policy.pdf",
                file_type="pdf",
                file_hash="hash_002",
                chunk_index=0
            )
        ],
        [
            [0.1, 0.2, 0.3],
            [0.2, 0.3, 0.4],
            [0.4, 0.5, 0.6]
        ]
    )

    documents = vector_store.list_documents()

    assert len(documents) == 2

    doc_001 = next(
        item
        for item in documents
        if item["document_id"] == "doc_001"
    )

    assert doc_001["source"] == "handbook.txt"
    assert doc_001["file_type"] == "txt"
    assert doc_001["file_hash"] == "hash_001"
    assert doc_001["version"] == 2
    assert doc_001["chunks"] == 2


def test_reset(vector_store):
    vector_store.add_chunks(
        [make_chunk("员工年假政策。")],
        [[0.1, 0.2, 0.3]]
    )

    assert vector_store.count() == 1

    vector_store.reset()

    assert vector_store.count() == 0

    assert vector_store.client.create_calls[-1] == {
        "name": "enterprise_knowledge",
        "metadata": {"hnsw:space": "cosine"}
    }


def test_keyword_search_empty_collection(vector_store):
    results = vector_store.keyword_search(
        query="员工年假政策"
    )

    assert results == []


def test_keyword_search_query_without_valid_tokens(vector_store):
    vector_store.add_chunks(
        [make_chunk("员工每年享有带薪年假。")],
        [[0.1, 0.2, 0.3]]
    )

    results = vector_store.keyword_search(
        query="!!! ???"
    )

    assert results == []


def test_keyword_search_all_documents_without_valid_tokens(vector_store):
    vector_store.add_chunks(
        [
            make_chunk("!!! ???"),
            make_chunk("...... !!!")
        ],
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ]
    )

    results = vector_store.keyword_search(
        query="员工年假政策"
    )

    assert results == []


def test_keyword_search_no_token_overlap(vector_store):
    vector_store.add_chunks(
        [make_chunk("员工每年享有带薪年假。")],
        [[0.1, 0.2, 0.3]]
    )

    results = vector_store.keyword_search(
        query="项目费用报销流程"
    )

    assert results == []


def test_list_documents_skips_empty_metadata(vector_store):
    vector_store.add_chunks(
        [
            {
                "text": "历史遗留文本块",
                "metadata": {}
            }
        ],
        [[0.1, 0.2, 0.3]]
    )

    results = vector_store.list_documents()

    assert results == []


def test_list_documents_skips_metadata_without_document_id(vector_store):
    vector_store.add_chunks(
        [
            {
                "text": "历史遗留文本块",
                "metadata": {
                    "source": "legacy.txt"
                }
            }
        ],
        [[0.1, 0.2, 0.3]]
    )

    results = vector_store.list_documents()

    assert results == []
