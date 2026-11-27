
import numpy as np
import pytest

from rag.embeddings import LocalEmbedding


@pytest.fixture
def embedding_model(monkeypatch):
    """
    使用 Mock 替代 SentenceTransformer，
    避免测试时下载或加载真实 BGE 模型。
    """

    class FakeSentenceTransformer:

        def __init__(self, model_name, device):
            self.model_name = model_name
            self.device = device
            self.encode_calls = []

        def encode(self, texts, **kwargs):
            self.encode_calls.append({
                "texts": texts,
                "kwargs": kwargs
            })

            if isinstance(texts, str):
                return np.array([0.1, 0.2, 0.3])

            return np.array([
                [0.1, 0.2, 0.3]
                for _ in texts
            ])

    monkeypatch.setattr(
        "rag.embeddings.SentenceTransformer",
        FakeSentenceTransformer
    )

    return LocalEmbedding()


def test_model_initialization(embedding_model):
    assert embedding_model.model_name == (
        "BAAI/bge-small-zh-v1.5"
    )

    assert embedding_model.model.device == "cpu"


def test_embed_documents(embedding_model):
    texts = [
        "员工每年享有5天带薪年假。",
        "公司的工作时间是周一至周五。"
    ]

    embeddings = embedding_model.embed_documents(texts)

    assert embeddings.shape == (2, 3)

    call = embedding_model.model.encode_calls[-1]

    assert call["texts"] == texts
    assert call["kwargs"]["normalize_embeddings"] is True
    assert call["kwargs"]["show_progress_bar"] is True


def test_embed_documents_empty_list(embedding_model):
    embeddings = embedding_model.embed_documents([])

    assert embeddings == []
    assert embedding_model.model.encode_calls == []


def test_embed_query(embedding_model):
    query = "公司员工一年可以休几天带薪假？"

    embedding = embedding_model.embed_query(query)

    assert embedding.shape == (3,)

    call = embedding_model.model.encode_calls[-1]

    assert call["texts"] == (
        embedding_model.query_instruction + query
    )

    assert call["kwargs"]["normalize_embeddings"] is True


@pytest.mark.parametrize(
    "query",
    [
        "",
        "   ",
        None
    ]
)
def test_embed_query_invalid_input(embedding_model, query):
    with pytest.raises(ValueError, match="查询内容不能为空"):
        embedding_model.embed_query(query)
