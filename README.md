# Enterprise Knowledge Base Agent

An enterprise knowledge-base question-answering system built with **RAG, LangGraph, FastAPI, Streamlit, and ChromaDB**.

The project focuses on reliable document retrieval, multi-evidence coverage, and modular Agent workflow development.

## 1. Project Overview

This project implements an enterprise knowledge-base Agent that retrieves relevant information from internal documents and generates context-grounded answers.

Key capabilities:

- Document ingestion and text processing
- Local BGE embedding
- ChromaDB vector storage
- Hybrid retrieval combining vector search and BM25
- Reciprocal Rank Fusion (RRF)
- BGE cross-encoder reranking
- Multi-evidence coverage optimization
- LangGraph-based retrieval and answer generation
- FastAPI backend and Streamlit interfaces
- Document upload, version management, and deletion
- Retrieval evaluation and error analysis

## 2. System Architecture

```text
                  User
                   |
             Streamlit UI
                   |
                FastAPI
                   |
              LangGraph
                   |
          Query Processing
                   |
            Retrieval Layer
                   |
        +----------+----------+
        |                     |
   Vector Search          BM25 Search
        |                     |
        +----------+----------+
                   |
             RRF Fusion
                   |
             BGE Reranker
                   |
       Evidence Selection
                   |
           Context Assembly
                   |
             Qwen LLM
                   |
             Final Answer
```

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM | Qwen API |
| Embedding | BGE |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Ranking Fusion | Reciprocal Rank Fusion |
| Reranking | BGE Cross-Encoder |
| Agent Framework | LangGraph |
| Backend | FastAPI |
| Frontend | Streamlit |
| Document Processing | PyMuPDF, python-docx |

## 4. Retrieval Methods

### Hybrid Search

Combines semantic vector retrieval and BM25 keyword retrieval.

The two ranked lists are merged using Reciprocal Rank Fusion (RRF).

### Hybrid Search + Reranker

The fused candidates are reordered using a BGE cross-encoder reranker.

### Greedy Evidence Coverage

A source-aware evidence selection strategy designed to improve multi-evidence coverage.

It prioritizes relevant evidence while considering whether different evidence sources have already been represented.

### Evidence-aware Retrieval

An experimental retrieval approach involving:

1. Query decomposition
2. Sub-question retrieval
3. BGE reranking
4. Evidence coverage selection

This approach was implemented and evaluated against the existing retrieval method.

## 5. Retrieval Evaluation

A preliminary multi-evidence evaluation dataset was constructed.

- Evaluation questions: 5
- Gold evidence chunks: 10
- Question IDs: ME01–ME05

### Evaluation Metrics

| Metric | Description |
|---|---|
| Recall@K | Proportion of gold evidence retrieved in top K |
| MRR | Mean Reciprocal Rank |
| Complete Evidence@K | Proportion of questions with all gold evidence retrieved in top K |
| Mean Gold Evidence Rank | Average rank of retrieved gold evidence |

### Experimental Results

| Metric | Hybrid + Greedy | Evidence-aware |
|---|---:|---:|
| Recall@1 | 0.50 | 0.40 |
| Recall@3 | 1.00 | 0.90 |
| Recall@5 | 1.00 | 0.90 |
| Complete Evidence@3 | 1.00 | 0.80 |
| Complete Evidence@5 | 1.00 | 0.80 |
| Mean Gold Evidence Rank | 1.50 | 2.00 |

**Experimental limitations:**

- The evaluation dataset currently contains only five questions.
- The Greedy baseline and Evidence-aware results were not synchronously rerun.
- The results are preliminary and should not be interpreted as production-level performance.

On the current evaluation set, Hybrid Search + Greedy Evidence Coverage is the best-performing evaluated approach.

## 6. Application Interfaces

The project provides multiple ways to interact with the system:

- Streamlit application
- Streamlit application using the API client
- FastAPI REST API
- LangGraph command-line interface

The retrieval strategy can be selected between:

- `hybrid`
- `evidence_aware`

## 7. Project Structure

```text
enterprise-knowledge-agent/
│
├── agent/
│   ├── graph.py
│   └── state.py
│
├── api/
│   └── documents.py
│
├── data/
│   └── chroma_db/
│
├── evaluation/
│   ├── eval_dataset.py
│   ├── metrics.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_multi_evidence.py
│   └── evaluate_evidence_aware.py
│
├── loaders/
│   └── document_loader.py
│
├── rag/
│   ├── embeddings.py
│   ├── evidence_selector.py
│   ├── ingestion.py
│   ├── llm.py
│   ├── qa.py
│   ├── reranker.py
│   ├── text_splitter.py
│   └── vector_store.py
│
├── api_client.py
├── api_server.py
├── langgraph_chat.py
├── main.py
├── streamlit_app.py
├── streamlit_api_app.py
├── requirements.txt
└── README.md
```

## 8. Installation

### Prerequisites

- Python 3.14 (the current development environment)
- pip
- A DashScope API key

### Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure environment variables

Create a `.env` file in the project root:

```env
DASHSCOPE_API_KEY=your_api_key
QWEN_BASE_URL=your_qwen_base_url
QWEN_MODEL=your_qwen_model
```

Replace the placeholders with your actual configuration.

**Never commit `.env` or API credentials to GitHub.**

## 9. Run the Application

### Start FastAPI

```bash
uvicorn api_server:app --reload
```

The API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Start Streamlit

Open another terminal:

```bash
streamlit run streamlit_api_app.py
```

### Run LangGraph CLI

```bash
python langgraph_chat.py
```

## 10. Engineering Highlights

- Modular RAG architecture
- Hybrid retrieval and ranking fusion
- Cross-encoder reranking
- Multi-evidence retrieval optimization
- LangGraph workflow orchestration
- REST API development
- Document lifecycle and version management
- Retrieval evaluation and ablation experiments
- Error analysis and algorithm iteration

## 11. Future Improvements

- Expand the multi-evidence evaluation dataset.
- Improve query decomposition and evidence alignment.
- Add retrieval and answer-quality evaluation.
- Introduce structured logging and latency monitoring.
- Improve document parsing and chunking strategies.
- Add automated testing and deployment support.

## 12. Project Status

The core RAG pipeline, retrieval strategies, LangGraph workflow, FastAPI backend, and Streamlit interfaces have been implemented and tested.

Further work is focused on evaluation reliability, observability, and production-oriented engineering.