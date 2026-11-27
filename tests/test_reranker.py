
import pytest

from rag import reranker as reranker_module
from rag.reranker import BGEReranker


class FakeCrossEncoder:
    """模拟 CrossEncoder，不加载真实模型。"""

    def __init__(self, scores=None, exception=None):
        self.scores = scores if scores is not None else []
        self.exception = exception
        self.last_pairs = None
        self.last_kwargs = None

    def predict(self, pairs, **kwargs):
        self.last_pairs = pairs
        self.last_kwargs = kwargs

        if self.exception:
            raise self.exception

        return self.scores


def create_reranker(monkeypatch, scores=None, exception=None):
    fake_model = FakeCrossEncoder(scores, exception)

    monkeypatch.setattr(
        reranker_module,
        "CrossEncoder",
        lambda *args, **kwargs: fake_model
    )

    return BGEReranker(), fake_model


def test_model_initialization(monkeypatch):
    captured = {}

    def fake_cross_encoder(model_name, **kwargs):
        captured["model_name"] = model_name
        captured.update(kwargs)
        return FakeCrossEncoder()

    monkeypatch.setattr(
        reranker_module,
        "CrossEncoder",
        fake_cross_encoder
    )

    reranker = BGEReranker(
        model_name="test-reranker",
        device="cpu",
        max_length=256
    )

    assert reranker.model_name == "test-reranker"
    assert reranker.device == "cpu"
    assert captured["model_name"] == "test-reranker"
    assert captured["device"] == "cpu"
    assert captured["max_length"] == 256


def test_rerank_sorts_documents_by_score(monkeypatch):
    reranker, _ = create_reranker(monkeypatch, [0.2, 0.9, 0.5])

    documents = [
        {"text": "文档 A", "source": "A"},
        {"text": "文档 B", "source": "B"},
        {"text": "文档 C", "source": "C"}
    ]

    results = reranker.rerank("测试问题", documents)

    assert [item["source"] for item in results] == ["B", "C", "A"]
    assert [item["rerank_score"] for item in results] == [
        0.9, 0.5, 0.2
    ]


def test_rerank_preserves_original_fields(monkeypatch):
    reranker, _ = create_reranker(monkeypatch, [0.85])

    documents = [{
        "text": "员工手册内容",
        "source": "employee_handbook.txt",
        "chunk_id": "chunk_001",
        "version": 2
    }]

    results = reranker.rerank("员工手册", documents)

    assert results[0]["text"] == "员工手册内容"
    assert results[0]["source"] == "employee_handbook.txt"
    assert results[0]["chunk_id"] == "chunk_001"
    assert results[0]["version"] == 2
    assert results[0]["rerank_score"] == pytest.approx(0.85)


def test_rerank_does_not_modify_original_documents(monkeypatch):
    reranker, _ = create_reranker(monkeypatch, [0.9])

    documents = [{"text": "测试文档", "source": "test.txt"}]
    original_documents = [
        {"text": "测试文档", "source": "test.txt"}
    ]

    reranker.rerank("测试问题", documents)

    assert documents == original_documents


def test_rerank_respects_top_k(monkeypatch):
    reranker, _ = create_reranker(monkeypatch, [0.2, 0.9, 0.5])

    documents = [
        {"text": "文档 A"},
        {"text": "文档 B"},
        {"text": "文档 C"}
    ]

    results = reranker.rerank(
        "测试问题",
        documents,
        top_k=2
    )

    assert len(results) == 2
    assert results[0]["rerank_score"] == pytest.approx(0.9)
    assert results[1]["rerank_score"] == pytest.approx(0.5)


def test_rerank_top_k_larger_than_document_count(monkeypatch):
    reranker, _ = create_reranker(monkeypatch, [0.3, 0.8])

    documents = [
        {"text": "文档 A"},
        {"text": "文档 B"}
    ]

    results = reranker.rerank(
        "测试问题",
        documents,
        top_k=10
    )

    assert len(results) == 2


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_rerank_invalid_query_returns_empty(monkeypatch, query):
    reranker, fake_model = create_reranker(monkeypatch, [0.9])

    results = reranker.rerank(
        query,
        [{"text": "测试文档"}]
    )

    assert results == []
    assert fake_model.last_pairs is None


@pytest.mark.parametrize("documents", [None, []])
def test_rerank_empty_documents_returns_empty(monkeypatch, documents):
    reranker, fake_model = create_reranker(monkeypatch, [])

    results = reranker.rerank("测试问题", documents)

    assert results == []
    assert fake_model.last_pairs is None


@pytest.mark.parametrize("top_k", [0, -1])
def test_rerank_invalid_top_k_raises_error(monkeypatch, top_k):
    reranker, _ = create_reranker(monkeypatch, [0.9])

    with pytest.raises(ValueError, match="top_k 必须大于 0"):
        reranker.rerank(
            "测试问题",
            [{"text": "测试文档"}],
            top_k=top_k
        )


@pytest.mark.parametrize("batch_size", [0, -1])
def test_rerank_invalid_batch_size_raises_error(
    monkeypatch,
    batch_size
):
    reranker, _ = create_reranker(monkeypatch, [0.9])

    with pytest.raises(ValueError, match="batch_size 必须大于 0"):
        reranker.rerank(
            "测试问题",
            [{"text": "测试文档"}],
            batch_size=batch_size
        )


def test_rerank_handles_missing_or_invalid_document_text(monkeypatch):
    reranker, fake_model = create_reranker(
        monkeypatch,
        [0.9, 0.8, 0.7]
    )

    documents = [
        {"text": "正常文档"},
        {"source": "missing_text.txt"},
        {"text": None}
    ]

    reranker.rerank("测试问题", documents)

    assert fake_model.last_pairs == [
        ("测试问题", "正常文档"),
        ("测试问题", ""),
        ("测试问题", "")
    ]


def test_rerank_passes_prediction_parameters(monkeypatch):
    reranker, fake_model = create_reranker(monkeypatch, [0.9])

    reranker.rerank(
        "测试问题",
        [{"text": "测试文档"}],
        batch_size=4
    )

    assert fake_model.last_kwargs == {
        "batch_size": 4,
        "show_progress_bar": True,
        "convert_to_numpy": True
    }


def test_rerank_propagates_model_exception(monkeypatch):
    reranker, _ = create_reranker(
        monkeypatch,
        exception=RuntimeError("模型预测失败")
    )

    with pytest.raises(RuntimeError, match="模型预测失败"):
        reranker.rerank(
            "测试问题",
            [{"text": "测试文档"}]
        )


def test_rerank_rejects_fewer_scores_than_documents(monkeypatch):
    """模型返回的分数少于文档数量时，应明确报错。"""
    reranker, _ = create_reranker(
        monkeypatch,
        scores=[0.9]
    )

    documents = [
        {"text": "文档 A"},
        {"text": "文档 B"}
    ]

    with pytest.raises(ValueError, match="分数数量"):
        reranker.rerank("测试问题", documents)


def test_rerank_rejects_more_scores_than_documents(monkeypatch):
    """模型返回的分数多于文档数量时，应明确报错。"""
    reranker, _ = create_reranker(
        monkeypatch,
        scores=[0.9, 0.8, 0.7]
    )

    documents = [
        {"text": "文档 A"},
        {"text": "文档 B"}
    ]

    with pytest.raises(ValueError, match="分数数量"):
        reranker.rerank("测试问题", documents)
