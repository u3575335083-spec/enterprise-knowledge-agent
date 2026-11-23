# Day 09 Retrieval Ablation Study

## 1. Overview

This report summarizes the retrieval optimization experiments conducted during Day 09.

The experiments investigate the effects of:

1. Vector Search
2. Hybrid Search (Vector Search + BM25 + RRF)
3. Hybrid Search + BGE Reranker
4. Greedy Evidence Coverage Selection
5. Source-aware Greedy Selection
6. Source Diversity Penalty Optimization

The evaluation focuses on retrieval effectiveness, multi-evidence coverage, evidence ranking, and source diversity.

## 2. Experimental Setup

### 2.1 Retrieval Components

| Component | Description |
|---|---|
| Embedding | BAAI/bge-small-zh-v1.5 |
| Keyword Retrieval | Chinese BM25 with jieba tokenization |
| Vector Database | ChromaDB |
| Hybrid Fusion | Reciprocal Rank Fusion (RRF) |
| Reranker | BAAI/bge-reranker-base |
| Evidence Selection | Greedy Evidence Coverage |
| Source Diversity | Source-aware Greedy Selection |

### 2.2 Evaluation Datasets

Two evaluation settings were used and are reported separately.

**Single-evidence evaluation**
- 20 questions.
- Primarily one annotated Gold Evidence per question.
- Includes direct, paraphrase, detail, incomplete-keyword, and hard-negative questions.
- Results are recorded in `day09_13_results.txt`.

**Multi-evidence evaluation**
- 5 questions.
- 2 annotated Gold Evidence chunks per question.
- 10 Gold Evidence annotations in total.
- Tests whether multiple supporting chunks can be retrieved together.
- Results are recorded in `day09_14_results.txt` and subsequent multi-evidence experiment logs.

The multi-evidence dataset contains a small number of test documents and chunks. Some test policy documents are simulated evaluation data rather than verified real company policies.

The two datasets are not combined into a single aggregate score.

## 3. Single-Evidence Retrieval Results

Source: `day09_13_results.txt`

| Metric | Vector Search | Hybrid Search | Hybrid + BGE Reranker |
|---|---:|---:|---:|
| Recall@1 | 0.8250 | 0.7250 | 0.6750 |
| Recall@3 | 1.0000 | 0.9500 | 0.9750 |
| Recall@5 | 1.0000 | 1.0000 | 1.0000 |
| MRR | 0.9250 | 0.8600 | 0.8417 |
| Complete Evidence@1 | 0.8000 | 0.7000 | 0.6500 |
| Complete Evidence@3 | 1.0000 | 0.9500 | 0.9500 |
| Complete Evidence@5 | 1.0000 | 1.0000 | 1.0000 |
| Mean Gold Evidence Rank | 1.2000 | 1.4250 | 1.4250 |

### 3.1 Observations

- Vector Search achieved the strongest overall ranking performance on this 20-question evaluation set.
- Hybrid Search did not outperform Vector Search on the reported aggregate metrics.
- Adding the BGE Reranker increased Recall@3 from 0.9500 to 0.9750 compared with Hybrid Search, but did not improve MRR.
- All three methods achieved complete Gold Evidence retrieval at Top-5.

### 3.2 Interpretation

Hybrid retrieval and reranking should not be assumed to improve every retrieval metric.

The results suggest that the effectiveness of retrieval optimization depends on the query type and the evaluation objective.

The reranker may change the ordering of relevant and irrelevant candidates. Its value therefore needs to be evaluated beyond aggregate semantic relevance scores.

## 4. Multi-Evidence Retrieval Results

Sources:
- `day09_14_results.txt`
- `day09_18_results.txt`
- `day09_20_source_aware_results.txt`

| Metric | Vector Search | Hybrid + Reranker | Greedy Coverage | Source-aware Greedy |
|---|---:|---:|---:|---:|
| Recall@1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 |
| Recall@3 | 1.0000 | 0.9000 | 1.0000 | 1.0000 |
| Recall@5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MRR | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Complete Evidence@1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Complete Evidence@3 | 1.0000 | 0.8000 | 1.0000 | 1.0000 |
| Complete Evidence@5 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Mean Gold Evidence Rank | 1.5000 | 1.9000 | 1.5000 | 1.5000 |

### 4.1 Greedy Evidence Coverage

Compared with Hybrid + BGE Reranker:

- Complete Evidence@3 increased from 0.80 to 1.00.
- Mean Gold Evidence Rank decreased from 1.90 to 1.50.
- All five questions retrieved both annotated Gold Evidence chunks within the Top-3 results.

The method uses decomposed sub-questions to identify complementary evidence candidates and selects distinct evidence items before filling the remaining ranking positions.

This is a decomposition-guided reranking and evidence-selection strategy. The sub-questions reuse the original Hybrid candidate set rather than independently retrieving new candidate sets.

### 4.2 Comparison with Vector Search

Vector Search also achieved Complete Evidence@3 = 1.00 on this five-question evaluation set.

Therefore, the current experiment supports the usefulness of Greedy Evidence Coverage for correcting multi-evidence coverage degradation introduced by the Hybrid + Reranker pipeline.

It does not demonstrate that Greedy Evidence Coverage outperforms Vector Search on this dataset.

## 5. Source Diversity Analysis

Sources:
- `day09_20_source_aware_results.txt`
- `day09_21_results.txt`
- `day09_22_results.txt`
- `day09_23_results.txt`

Source-aware selection applies a penalty to candidates from sources that have already been selected.

The objective is to reduce redundant chunks from the same source while preserving Gold Evidence ranking.

### 5.1 Day09-23: Evidence Preservation and Diversity

| Top-K | Method | Gold Preservation | Complete Gold Coverage | Mean Gold Rank Shift | Non-Gold Unique Sources | Non-Gold Duplicate Rate |
|---:|---|---:|---:|---:|---:|---:|
| 3 | Original Greedy | 1.00 | 1.00 | 0.00 | 1.0 | 0.00 |
| 3 | Source-aware | 1.00 | 1.00 | 0.00 | 1.0 | 0.00 |
| 5 | Original Greedy | 1.00 | 1.00 | 0.00 | 3.0 | 0.00 |
| 5 | Source-aware | 1.00 | 1.00 | 0.00 | 3.0 | 0.00 |
| 7 | Original Greedy | 1.00 | 1.00 | 0.00 | 4.4 | 0.12 |
| 7 | Source-aware | 1.00 | 1.00 | 0.00 | 5.0 | 0.00 |

### 5.2 Interpretation

At Top-7, Source-aware Greedy:

- Increased the mean number of unique non-Gold sources from 4.4 to 5.0.
- Reduced the non-Gold duplicate-source rate from 12% to 0%.
- Preserved all annotated Gold Evidence.
- Produced zero mean Gold rank shift.

The improvement was concentrated at Top-7. No diversity improvement was observed at Top-3 or Top-5 in this particular experiment.

Source diversity is not equivalent to evidence quality. Multiple chunks from one source may still be necessary to answer a question completely.

## 6. Source Diversity Penalty Optimization

Source: `day09_24_results.txt`

Experiment configuration:

- Penalty values: 0.00, 0.10, 0.25, 0.50, 0.75.
- Top-K values: 3, 5, 7.
- Candidate-K: 10.
- Evaluation questions: 5.

### 6.1 Top-7 Results

| Penalty | Gold Preservation | Complete Coverage | Mean Gold Rank | Non-Gold Unique Sources | Duplicate Rate |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.00 | 1.00 | 1.50 | 4.4 | 0.12 |
| 0.10 | 1.00 | 1.00 | 1.50 | 5.0 | 0.00 |
| 0.25 | 1.00 | 1.00 | 1.50 | 5.0 | 0.00 |
| 0.50 | 1.00 | 1.00 | 1.50 | 5.0 | 0.00 |
| 0.75 | 1.00 | 1.00 | 1.50 | 5.0 | 0.00 |

### 6.2 Interpretation

A penalty of 0.10 was sufficient to achieve the best observed source-diversity results in the tested configurations.

Increasing the penalty beyond 0.10 did not produce further aggregate improvements on this dataset.

Therefore, 0.10 is selected as a provisional experimental parameter for further validation, not as a universally optimal production parameter.

## 7. Top-K Sensitivity Analysis

Source: `day09_22_results.txt`

The experiment compared Top-K values of 3, 5, 7, and 9 using a source diversity penalty of 0.25.

| Top-K | Method | Complete Evidence@3 | Mean Gold Rank | Unique Sources | Duplicate Rate |
|---:|---|---:|---:|---:|---:|
| 3 | Original Greedy | 1.00 | 1.50 | 2.6 | 13.33% |
| 3 | Source-aware | 1.00 | 1.50 | 3.0 | 0.00% |
| 5 | Original Greedy | 1.00 | 1.50 | 4.6 | 8.00% |
| 5 | Source-aware | 1.00 | 1.50 | 5.0 | 0.00% |
| 7 | Original Greedy | 1.00 | 1.50 | 6.0 | 14.29% |
| 7 | Source-aware | 1.00 | 1.50 | 7.0 | 0.00% |
| 9 | Original Greedy | 1.00 | 1.50 | 7.0 | 22.22% |
| 9 | Source-aware | 1.00 | 1.50 | 7.0 | 22.22% |

The source-aware strategy improved diversity at Top-3, Top-5, and Top-7 without changing Gold Evidence ranks.

At Top-9, both methods reached the source-cardinality limit of the current dataset. There were only seven distinct sources among the nine chunks, so a zero duplicate-source rate was not achievable.

## 8. Main Findings

### Finding 1: Vector Search is a strong baseline

On the current 20-question single-evidence evaluation set, Vector Search achieved the best Recall@1, MRR, Complete Evidence@1, and Mean Gold Evidence Rank.

### Finding 2: Hybrid retrieval does not automatically improve ranking

Hybrid Search and Hybrid + Reranker did not consistently outperform Vector Search on the current single-evidence evaluation set.

### Finding 3: Greedy Evidence Coverage improves multi-evidence ranking over the reranker baseline

On the five-question multi-evidence evaluation set, Greedy Evidence Coverage improved Complete Evidence@3 from 0.80 to 1.00 compared with Hybrid + BGE Reranker.

### Finding 4: Source-aware selection improves source diversity

At Top-7, Source-aware Greedy increased unique non-Gold sources from 4.4 to 5.0 and reduced the duplicate-source rate from 12% to 0%, without changing Gold Evidence ranks.

### Finding 5: A small source diversity penalty was sufficient in the current experiment

A penalty of 0.10 achieved the same observed aggregate results as larger tested values.

## 9. Limitations

The current findings should be interpreted as preliminary engineering results.

1. The multi-evidence evaluation contains only five questions.
2. The current ChromaDB collection contains only a small number of chunks.
3. Some evaluation documents are simulated test policies, not verified company policies.
4. Gold Evidence annotations may not capture every valid supporting passage.
5. Vector Search already achieved perfect Complete Evidence@3 on the current multi-evidence dataset.
6. Source diversity does not necessarily imply semantic relevance or factual usefulness.
7. The results do not establish generalization to large enterprise knowledge bases.
8. No statistical significance claim is made.

Further evaluation should use larger datasets, more source documents, more challenging multi-hop questions, and manually reviewed evidence annotations.

## 10. Provisional Configuration for Further Validation

| Component | Current Candidate |
|---|---|
| Embedding | BAAI/bge-small-zh-v1.5 |
| Keyword Search | BM25 with jieba |
| Hybrid Fusion | RRF |
| Reranker | BAAI/bge-reranker-base |
| Evidence Selection | Greedy Evidence Coverage |
| Source Diversity | Source-aware Greedy |
| Source Diversity Penalty | 0.10 (provisional) |
| Candidate-K | 10 |
| Evaluation Top-K | 3, 5, and 7 |

This is a candidate configuration for subsequent experiments, not a final production configuration.

The retrieval pipeline should continue to be evaluated against a strong Vector Search baseline.

## 11. Experiment Logs

| Experiment | Log |
|---|---|
| Initial retrieval ablation | `day09_10_ablation_results.txt` |
| Single-evidence retrieval evaluation | `day09_13_results.txt` |
| Multi-evidence baseline | `day09_14_results.txt` |
| Query decomposition diagnosis | `day09_15_results.txt` |
| ME01 evidence coverage experiments | `day09_16_results.txt`, `day09_17_results.txt` |
| Greedy evidence coverage | `day09_18_results.txt` |
| Reranker score diagnosis | `day09_19_results.txt`, `day09_19_score_diagnostic.txt` |
| Source-aware coverage | `day09_20_source_aware_results.txt` |
| Source diversity penalty ablation | `day09_21_results.txt` |
| Top-K sensitivity | `day09_22_results.txt` |
| Evidence relevance and diversity | `day09_23_results.txt` |
| Source penalty optimization | `day09_24_results.txt` |

---

**Day 09 Retrieval Ablation Study — Summary**

The experiments demonstrate that retrieval optimization should consider not only semantic ranking but also multi-evidence completeness and source diversity.

Greedy Evidence Coverage and Source-aware Greedy show promising results on the current multi-evidence evaluation set. However, larger and more diverse evaluation datasets are required before drawing general conclusions.


