import pytest

from rag.evidence_selector import EvidenceSelector


@pytest.fixture
def selector():
    return EvidenceSelector(
        reranker=None,
        source_penalty=0.10,
        rrf_k=60,
        max_sub_questions=3
    )


class TestEvidenceSelectorInit:

    def test_default_parameters(self):
        selector = EvidenceSelector(reranker=None)

        assert selector.source_penalty == 0.10
        assert selector.rrf_k == 60
        assert selector.max_sub_questions == 3

    def test_negative_source_penalty_raises_error(self):
        with pytest.raises(ValueError):
            EvidenceSelector(
                reranker=None,
                source_penalty=-0.1
            )

    def test_zero_rrf_k_raises_error(self):
        with pytest.raises(ValueError):
            EvidenceSelector(
                reranker=None,
                rrf_k=0
            )

    def test_max_sub_questions_less_than_two_raises_error(self):
        with pytest.raises(ValueError):
            EvidenceSelector(
                reranker=None,
                max_sub_questions=1
            )


class TestGetSourceKey:

    def test_returns_source_from_metadata(self, selector):
        item = {
            "id": "doc_001",
            "metadata": {
                "source": "employee_handbook.txt"
            }
        }

        assert selector.get_source_key(item) == "employee_handbook.txt"

    def test_strips_source_whitespace(self, selector):
        item = {
            "id": "doc_001",
            "metadata": {
                "source": "  employee_handbook.txt  "
            }
        }

        assert selector.get_source_key(item) == "employee_handbook.txt"

    def test_falls_back_to_document_id(self, selector):
        item = {
            "id": "doc_001",
            "metadata": {}
        }

        assert selector.get_source_key(item) == "unknown:doc_001"

    def test_falls_back_when_source_is_empty(self, selector):
        item = {
            "id": "doc_001",
            "metadata": {
                "source": "   "
            }
        }

        assert selector.get_source_key(item) == "unknown:doc_001"

    def test_returns_missing_id_when_no_source_or_id(self, selector):
        item = {
            "metadata": {}
        }

        assert selector.get_source_key(item) == "unknown:missing_id"


class TestCalculateCoverageScores:

    def test_calculates_single_document_score(self, selector):
        rankings = {
            "question_1": [
                {"id": "doc_001"}
            ]
        }

        scores = selector.calculate_coverage_scores(rankings)

        assert scores["doc_001"] == pytest.approx(1 / 61)

    def test_higher_rank_gets_higher_score(self, selector):
        rankings = {
            "question_1": [
                {"id": "doc_001"},
                {"id": "doc_002"}
            ]
        }

        scores = selector.calculate_coverage_scores(rankings)

        assert scores["doc_001"] > scores["doc_002"]
        assert scores["doc_001"] == pytest.approx(1 / 61)
        assert scores["doc_002"] == pytest.approx(1 / 62)

    def test_scores_accumulate_across_subquestions(self, selector):
        rankings = {
            "question_1": [
                {"id": "doc_001"}
            ],
            "question_2": [
                {"id": "doc_001"},
                {"id": "doc_002"}
            ]
        }

        scores = selector.calculate_coverage_scores(rankings)

        assert scores["doc_001"] == pytest.approx(
            1 / 61 + 1 / 61
        )
        assert scores["doc_002"] == pytest.approx(1 / 62)

    def test_ignores_documents_without_id(self, selector):
        rankings = {
            "question_1": [
                {"id": "doc_001"},
                {"text": "document without id"}
            ]
        }

        scores = selector.calculate_coverage_scores(rankings)

        assert scores == {
            "doc_001": pytest.approx(1 / 61)
        }

    def test_empty_rankings_return_empty_scores(self, selector):
        assert selector.calculate_coverage_scores({}) == {}


class TestSelect:

    def test_empty_candidates_return_empty_list(self, selector):
        result = selector.select(
            candidates=[],
            subquery_rankings={
                "q1": [{"id": "doc_001"}]
            }
        )

        assert result == []

    def test_empty_rankings_return_top_k_candidates(self, selector):
        candidates = [
            {"id": "doc_001", "text": "A"},
            {"id": "doc_002", "text": "B"},
            {"id": "doc_003", "text": "C"}
        ]

        result = selector.select(
            candidates=candidates,
            subquery_rankings={},
            top_k=2
        )

        assert result == candidates[:2]

    def test_non_positive_top_k_raises_error(self, selector):
        candidates = [{"id": "doc_001"}]

        with pytest.raises(ValueError):
            selector.select(
                candidates=candidates,
                subquery_rankings={},
                top_k=0
            )

    def test_selects_top_document_from_each_subquery(self, selector):
        candidates = [
            {"id": "doc_001", "text": "A", "metadata": {"source": "a.txt"}},
            {"id": "doc_002", "text": "B", "metadata": {"source": "b.txt"}},
            {"id": "doc_003", "text": "C", "metadata": {"source": "c.txt"}}
        ]

        rankings = {
            "q1": [
                {"id": "doc_001"},
                {"id": "doc_002"}
            ],
            "q2": [
                {"id": "doc_003"},
                {"id": "doc_001"}
            ]
        }

        result = selector.select(candidates, rankings, top_k=5)

        result_ids = [item["id"] for item in result]

        assert result_ids == ["doc_001", "doc_003", "doc_002"]

        assert result[0]["covered_by"] == "q1"
        assert result[1]["covered_by"] == "q2"

    def test_skips_empty_subquery_results(self, selector):
        candidates = [
            {
                "id": "doc_001",
                "text": "A",
                "metadata": {"source": "a.txt"}
            },
            {
                "id": "doc_002",
                "text": "B",
                "metadata": {"source": "b.txt"}
            }
        ]

        rankings = {
            "q1": [],
            "q2": [
                {"id": "doc_002"}
            ]
        }

        result = selector.select(
            candidates=candidates,
            subquery_rankings=rankings,
            top_k=5
        )

        result_ids = [item["id"] for item in result]

        assert result_ids == ["doc_002"]
        assert result[0]["covered_by"] == "q2"

    def test_does_not_select_same_document_twice(self, selector):
        candidates = [
            {"id": "doc_001", "metadata": {"source": "a.txt"}},
            {"id": "doc_002", "metadata": {"source": "b.txt"}}
        ]

        rankings = {
            "q1": [{"id": "doc_001"}],
            "q2": [{"id": "doc_001"}]
        }

        result = selector.select(candidates, rankings, top_k=5)

        result_ids = [item["id"] for item in result]

        assert result_ids.count("doc_001") == 1

    def test_respects_top_k(self, selector):
        candidates = [
            {"id": "doc_001", "metadata": {"source": "a.txt"}},
            {"id": "doc_002", "metadata": {"source": "b.txt"}},
            {"id": "doc_003", "metadata": {"source": "c.txt"}}
        ]

        rankings = {
            "q1": [{"id": "doc_001"}, {"id": "doc_002"}],
            "q2": [{"id": "doc_003"}, {"id": "doc_002"}]
        }

        result = selector.select(candidates, rankings, top_k=1)

        assert len(result) == 1

    def test_selected_results_preserve_original_fields(self, selector):
        candidates = [
            {
                "id": "doc_001",
                "text": "Original content",
                "rerank_score": 0.95,
                "metadata": {"source": "a.txt"}
            }
        ]

        rankings = {
            "q1": [{"id": "doc_001"}]
        }

        result = selector.select(candidates, rankings)

        assert result[0]["text"] == "Original content"
        assert result[0]["rerank_score"] == 0.95
        assert result[0]["metadata"] == {"source": "a.txt"}

    def test_selection_does_not_modify_original_candidates(self, selector):
        candidates = [
            {
                "id": "doc_001",
                "text": "Original content",
                "metadata": {"source": "a.txt"}
            }
        ]

        original = [
            {
                "id": "doc_001",
                "text": "Original content",
                "metadata": {"source": "a.txt"}
            }
        ]

        rankings = {
            "q1": [{"id": "doc_001"}]
        }

        selector.select(candidates, rankings)

        assert candidates == original
        assert "coverage_score" not in candidates[0]
        assert "covered_by" not in candidates[0]

    def test_missing_candidate_ids_fall_back_to_top_k(self, selector):
        candidates = [
            {"text": "A"},
            {"text": "B"}
        ]

        rankings = {
            "q1": [{"id": "doc_001"}],
            "q2": [{"id": "doc_002"}]
        }

        result = selector.select(candidates, rankings, top_k=1)

        assert result == candidates[:1]



class TestSourcePenalty:

    def test_source_penalty_prefers_different_source(self):
        selector = EvidenceSelector(
            reranker=None,
            source_penalty=0.5,
            rrf_k=1,
            max_sub_questions=3
        )

        candidates = [
            {"id": "doc_001", "metadata": {"source": "A.txt"}},
            {"id": "doc_002", "metadata": {"source": "A.txt"}},
            {"id": "doc_003", "metadata": {"source": "B.txt"}}
        ]

        rankings = {
            "q1": [
                {"id": "doc_001"},
                {"id": "doc_002"},
                {"id": "doc_003"}
            ],
            "q2": [
                {"id": "doc_001"}
            ]
        }

        result = selector.select(
            candidates=candidates,
            subquery_rankings=rankings,
            top_k=3
        )

        result_ids = [item["id"] for item in result]

        assert result_ids[0] == "doc_001"
        assert result_ids[1] == "doc_003"
        assert result_ids[2] == "doc_002"

    def test_zero_source_penalty_uses_rrf_score(self):
        selector = EvidenceSelector(
            reranker=None,
            source_penalty=0,
            rrf_k=1,
            max_sub_questions=3
        )

        candidates = [
            {"id": "doc_001", "metadata": {"source": "A.txt"}},
            {"id": "doc_002", "metadata": {"source": "A.txt"}},
            {"id": "doc_003", "metadata": {"source": "B.txt"}}
        ]

        rankings = {
            "q1": [
                {"id": "doc_001"},
                {"id": "doc_002"},
                {"id": "doc_003"}
            ],
            "q2": [
                {"id": "doc_001"}
            ]
        }

        result = selector.select(
            candidates=candidates,
            subquery_rankings=rankings,
            top_k=3
        )

        result_ids = [item["id"] for item in result]

        assert result_ids[0] == "doc_001"
        assert result_ids[1] == "doc_002"
        assert result_ids[2] == "doc_003"


class TestDecomposeQuery:

    def test_valid_decomposition(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题二"]}'
        )

        result = selector.decompose_query(
            "这是一个复杂问题",
            llm
        )

        assert result == {
            "needs_decomposition": True,
            "sub_questions": ["问题一", "问题二"]
        }

    def test_simple_question_returns_fallback(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": false, "sub_questions": []}'
        )

        result = selector.decompose_query("简单问题", llm)

        assert result == {
            "needs_decomposition": False,
            "sub_questions": []
        }

    def test_invalid_question_returns_fallback(self, selector):
        from unittest.mock import Mock

        llm = Mock()

        for question in ["", "   ", None, 123]:
            result = selector.decompose_query(question, llm)

            assert result == {
                "needs_decomposition": False,
                "sub_questions": []
            }

        llm.chat.assert_not_called()

    def test_invalid_json_returns_fallback(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = "这不是有效的 JSON"

        result = selector.decompose_query("复杂问题", llm)

        assert result["needs_decomposition"] is False
        assert result["sub_questions"] == []

    def test_markdown_json_response(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '```json\n'
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题二"]}'
            '\n```'
        )

        result = selector.decompose_query("复杂问题", llm)

        assert result["needs_decomposition"] is True
        assert result["sub_questions"] == ["问题一", "问题二"]

    def test_removes_duplicate_and_empty_questions(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题一", "", "问题二", "  "]}'
        )

        result = selector.decompose_query("复杂问题", llm)

        assert result["needs_decomposition"] is True
        assert result["sub_questions"] == ["问题一", "问题二"]

    def test_respects_max_sub_questions(self):
            from unittest.mock import Mock

            selector = EvidenceSelector(
                reranker=None,
                max_sub_questions=2
            )

            llm = Mock()
            llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题二", "问题三"]}'
            )

            result = selector.decompose_query("复杂问题", llm)

            assert result["sub_questions"] == ["问题一", "问题二"]

    def test_non_string_llm_response_returns_fallback(self, selector):
            from unittest.mock import Mock

            llm = Mock()
            llm.chat.return_value = None

            result = selector.decompose_query("复杂问题", llm)

            assert result == {
                "needs_decomposition": False,
                "sub_questions": []
            }

    def test_invalid_needs_decomposition_type_returns_fallback(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": "true", '
            '"sub_questions": ["问题一", "问题二"]}'
        )

        result = selector.decompose_query("复杂问题", llm)

        assert result == {
            "needs_decomposition": False,
            "sub_questions": []
        }

    def test_non_list_sub_questions_returns_fallback(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": "问题一、问题二"}'
        )

        result = selector.decompose_query("复杂问题", llm)

        assert result == {
            "needs_decomposition": False,
            "sub_questions": []
        }

    def test_non_string_sub_questions_are_ignored(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ['
            '"问题一", 123, null, true, '
            '"问题二"'
            ']}'
        )

        result = selector.decompose_query("复杂问题", llm)

        assert result == {
            "needs_decomposition": True,
            "sub_questions": ["问题一", "问题二"]
        }

    def test_llm_exception_returns_fallback(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.side_effect = RuntimeError("模拟 API 错误")

        result = selector.decompose_query("复杂问题", llm)

        assert result == {
            "needs_decomposition": False,
            "sub_questions": []
        }

    def test_json_array_response_returns_fallback(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = '["问题一", "问题二"]'

        result = selector.decompose_query("复杂问题", llm)

        assert result == {
            "needs_decomposition": False,
            "sub_questions": []
        }


class TestSelectWithDecomposition:

    def test_empty_candidates_return_empty_results(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        result = selector.select_with_decomposition(
            question="测试问题",
            candidates=[],
            llm=llm
        )

        assert result == {
            "used_decomposition": False,
            "sub_questions": [],
            "results": []
        }
        llm.chat.assert_not_called()

    def test_simple_question_uses_original_candidates(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": false, "sub_questions": []}'
        )

        candidates = [
            {"id": "doc_001"},
            {"id": "doc_002"}
        ]

        result = selector.select_with_decomposition(
            question="简单问题",
            candidates=candidates,
            llm=llm,
            top_k=1
        )

        assert result["used_decomposition"] is False
        assert result["results"] == candidates[:1]

    def test_successful_decomposition_and_reranking(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题二"]}'
        )

        reranker = Mock()
        reranker.rerank.side_effect = [
            [
                {"id": "doc_001", "rerank_score": 0.9},
                {"id": "doc_002", "rerank_score": 0.8}
            ],
            [
                {"id": "doc_002", "rerank_score": 0.95},
                {"id": "doc_001", "rerank_score": 0.7}
            ]
        ]

        selector.reranker = reranker

        candidates = [
            {"id": "doc_001", "metadata": {"source": "A.txt"}},
            {"id": "doc_002", "metadata": {"source": "B.txt"}}
        ]

        result = selector.select_with_decomposition(
            question="复杂问题",
            candidates=candidates,
            llm=llm,
            top_k=2
        )

        assert result["used_decomposition"] is True
        assert result["sub_questions"] == ["问题一", "问题二"]
        assert len(result["results"]) == 2

        assert reranker.rerank.call_count == 2

        for call in reranker.rerank.call_args_list:
            assert call.kwargs["documents"] == candidates
            assert call.kwargs["top_k"] is None

    def test_insufficient_valid_rankings_fall_back(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题二"]}'
        )

        reranker = Mock()
        reranker.rerank.side_effect = [
            [{"id": "doc_001"}],
            []
        ]

        selector.reranker = reranker

        candidates = [
            {"id": "doc_001"},
            {"id": "doc_002"}
        ]

        result = selector.select_with_decomposition(
            question="复杂问题",
            candidates=candidates,
            llm=llm,
            top_k=1
        )

        assert result["used_decomposition"] is False
        assert result["results"] == candidates[:1]

    def test_reranker_exception_propagates(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题二"]}'
        )

        reranker = Mock()
        reranker.rerank.side_effect = RuntimeError(
            "模拟 Reranker 错误"
        )

        selector.reranker = reranker

        candidates = [{"id": "doc_001"}]

        with pytest.raises(RuntimeError, match="模拟 Reranker 错误"):
            selector.select_with_decomposition(
                question="复杂问题",
                candidates=candidates,
                llm=llm
            )
    def test_empty_selection_falls_back_to_original_candidates(self, selector):
        from unittest.mock import Mock

        llm = Mock()
        llm.chat.return_value = (
            '{"needs_decomposition": true, '
            '"sub_questions": ["问题一", "问题二"]}'
        )

        reranker = Mock()
        reranker.rerank.side_effect = [
            [{"id": "unknown_doc_001"}],
            [{"id": "unknown_doc_002"}]
        ]

        selector.reranker = reranker

        candidates = [
            {"id": "doc_001", "text": "原始文档 A"},
            {"id": "doc_002", "text": "原始文档 B"}
        ]

        result = selector.select_with_decomposition(
            question="复杂问题",
            candidates=candidates,
            llm=llm,
            top_k=1
        )

        assert result["used_decomposition"] is False
        assert result["sub_questions"] == []
        assert result["results"] == candidates[:1]
        assert reranker.rerank.call_count == 2