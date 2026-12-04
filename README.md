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

The system follows a modular architecture consisting of user interfaces, LangGraph workflow orchestration, retrieval pipelines, and LLM-based answer generation.

### Architecture Diagram

```mermaid
flowchart TD
    A[User] --> B[Streamlit UI]
    A --> CLI[LangGraph CLI]

    B --> C[FastAPI Backend]
    C --> D[LangGraph Workflow]
    CLI --> D

    D --> E[Query Rewrite]
    E --> F{Retrieval Mode}

    F -->|Hybrid| G[Hybrid Retrieval]
    F -->|Evidence-aware| H[Evidence-aware Retrieval]

    subgraph Hybrid_Pipeline [Hybrid Retrieval Pipeline]
        G --> I[Vector Search]
        G --> J[BM25 Search]
        I --> K[RRF Fusion]
        J --> K
        K --> L[BGE Reranker]
    end

    subgraph Evidence_Pipeline [Evidence-aware Pipeline]
        H --> M[Vector Search + BM25]
        M --> N[RRF Fusion]
        N --> O[Query Decomposition]
        O --> P[Evidence Selector]
        P -->|No decomposition| Q[BGE Reranker Fallback]
    end

    L --> R[Retrieved Documents]
    P --> R
    Q --> R

    R --> S{Any Documents Retrieved?}
    S -->|Yes| T[Context Assembly]
    S -->|No| U[Fallback Response]

    T --> V[Qwen LLM]
    V --> W[Final Answer]

    X[Document Upload and Ingestion] --> Y[Text Splitting and Embedding]
    Y --> Z[(ChromaDB)]
    Z <--> I
    Z <--> J
    Z <--> M
```

### Main Workflow Components

- **User Interfaces:** Streamlit web application and LangGraph command-line interface.
- **Backend:** FastAPI provides REST endpoints for chat and document management.
- **Workflow Orchestration:** LangGraph manages query rewriting, retrieval, relevance checking, answer generation, and fallback handling.
- **Hybrid Retrieval:** Combines vector search and BM25 using Reciprocal Rank Fusion (RRF), followed by BGE cross-encoder reranking.
- **Evidence-aware Retrieval:** Performs query decomposition and multi-evidence selection, with a reranking fallback when decomposition is not used.
- **Knowledge Storage:** ChromaDB stores document embeddings and metadata.
- **Answer Generation:** Qwen generates answers based on retrieved document context.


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

An experimental retrieval approach designed for questions requiring multiple supporting evidence chunks.

The pipeline consists of:

1. Vector search and BM25 candidate retrieval
2. Reciprocal Rank Fusion (RRF)
3. Query decomposition and evidence-aware selection
4. BGE reranking fallback when query decomposition is not used

The evidence selector uses a source-aware greedy strategy to select complementary evidence from the retrieved candidate set.

This approach was implemented and evaluated separately from the standard hybrid retrieval pipeline.


## 5. Retrieval Evaluation

Retrieval performance was evaluated using two independent datasets: single-evidence retrieval and multi-evidence retrieval.

The experiments compare retrieval accuracy, ranking quality, and evidence completeness across different retrieval strategies.

### 5.1 Evaluation Datasets

| Dataset | Questions | Gold Evidence | Evaluation Objective |
|---|---:|---:|---|
| Single-evidence | 20 | Primarily 1 per question | Retrieval accuracy and ranking quality |
| Multi-evidence | 5 | 2 per question (10 total) | Joint retrieval of multiple supporting chunks |

The single-evidence dataset includes direct questions, paraphrases, detail-oriented questions, incomplete-keyword queries, and hard-negative questions.

The multi-evidence dataset evaluates whether multiple supporting chunks can be retrieved together.

The two datasets are evaluated separately and their scores are not combined.

### 5.2 Single-Evidence Retrieval Results

The following experiment compares Vector Search, Hybrid Search, and Hybrid Search with BGE Reranking on 20 questions.

| Metric | Vector Search | Hybrid Search | Hybrid + BGE Reranker |
|---|---:|---:|---:|
| Recall@1 | **0.8250** | 0.7250 | 0.6750 |
| Recall@3 | **1.0000** | 0.9500 | 0.9750 |
| Recall@5 | 1.0000 | 1.0000 | 1.0000 |
| MRR | **0.9250** | 0.8600 | 0.8417 |
| Complete Evidence@1 | **0.8000** | 0.7000 | 0.6500 |
| Complete Evidence@3 | **1.0000** | 0.9500 | 0.9500 |
| Complete Evidence@5 | 1.0000 | 1.0000 | 1.0000 |
| Mean Gold Evidence Rank | **1.2000** | 1.4250 | 1.4250 |

**Key observations:**

- Vector Search achieved the strongest overall ranking performance on this evaluation set.
- Hybrid Search did not outperform the Vector Search baseline on the reported aggregate metrics.
- BGE Reranking improved Recall@3 from 0.9500 to 0.9750 compared with Hybrid Search, but did not improve MRR.
- All three methods achieved complete evidence retrieval within the Top-5 results.

These findings show that adding retrieval components does not automatically improve every evaluation metric. Retrieval strategies should be assessed against a strong baseline and the target evaluation objective.

### 5.3 Multi-Evidence Retrieval Results

This experiment evaluates four retrieval and evidence-selection strategies using five questions, each with two annotated supporting chunks.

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

**Greedy Evidence Coverage:**

Compared with Hybrid + BGE Reranker:

- Improved Complete Evidence@3 from 0.80 to 1.00.
- Reduced Mean Gold Evidence Rank from 1.90 to 1.50.
- Retrieved both annotated supporting chunks within the Top-3 results for all five questions.

The method uses query decomposition to identify complementary evidence candidates, followed by greedy evidence selection. The decomposed sub-questions reuse the original Hybrid candidate set rather than independently retrieving new candidate sets.

**Comparison with Vector Search:**

Vector Search also achieved Complete Evidence@3 = 1.00 on this dataset. Therefore, the experiment demonstrates that Greedy Evidence Coverage can recover the multi-evidence coverage degradation introduced by the Hybrid + Reranker pipeline, but does not establish superiority over Vector Search.

### 5.4 Evidence-aware Retrieval Experiment

An additional experiment compares Hybrid Search + Greedy Evidence Coverage with an Evidence-aware Retrieval strategy.

| Metric | Hybrid + Greedy | Evidence-aware |
|---|---:|---:|
| Recall@1 | 0.50 | 0.40 |
| Recall@3 | 1.00 | 0.90 |
| Recall@5 | 1.00 | 0.90 |
| Complete Evidence@3 | 1.00 | 0.80 |
| Complete Evidence@5 | 1.00 | 0.80 |
| Mean Gold Evidence Rank | 1.50 | 2.00 |

On this five-question experiment, Hybrid Search + Greedy Evidence Coverage achieved better evidence coverage than the Evidence-aware variant.

The current limitation is that document-level query decomposition may fail to distinguish different supporting chunks within the same document. Evidence-aware Retrieval remains experimental and is not selected as the current best-performing strategy.

### 5.5 Evaluation Limitations

- The single-evidence evaluation contains only 20 questions.
- The multi-evidence evaluation contains only five questions and ten Gold Evidence annotations.
- Some evaluation policy documents are simulated test data rather than verified company policies.
- Gold Evidence annotations may not include every valid supporting passage.
- The results do not establish generalization to large-scale enterprise knowledge bases.
- No statistical significance claim is made.

All reported results should therefore be interpreted as preliminary experimental findings rather than production-level performance guarantees.


## 6. Application Interfaces

The project provides multiple ways to interact with the system:

- Streamlit UI with direct RAG service integration
- Streamlit UI with FastAPI backend integration
- FastAPI REST API
- LangGraph command-line interface

The retrieval strategy can be selected between:

- `hybrid`
- `evidence_aware`

## 7. Project Structure

The following tree highlights the main application, evaluation, and test modules. Auxiliary scripts and experiment logs are omitted for readability.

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
├── evaluation/
│   ├── eval_dataset.py
│   ├── multi_evidence_dataset.py
│   ├── metrics.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_multi_evidence.py
│   ├── evaluate_evidence_aware.py
│   └── ablation_summary.md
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
├── tests/
│   ├── test_agent_graph.py
│   ├── test_documents_api.py
│   ├── test_end_to_end.py
│   ├── test_evidence_selector.py
│   ├── test_ingestion.py
│   ├── test_qa.py
│   └── ...
│
├── api_client.py
├── api_server.py
├── langgraph_chat.py
├── main.py
├── streamlit_app.py
├── streamlit_api_app.py
├── requirements.txt
├── .gitignore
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
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen3.8-flash
```

- `DASHSCOPE_API_KEY`: Your DashScope API key.
- `QWEN_BASE_URL`: The DashScope OpenAI-compatible API endpoint.
- `QWEN_MODEL`: The Qwen model name. Defaults to `qwen3.8-flash` if omitted.

**Never commit `.env` or API credentials to GitHub.**

## 9. Run the Application

The project provides a FastAPI backend, a Streamlit web interface, and a LangGraph command-line interface.

Start the FastAPI backend before launching the API-backed Streamlit interface. The LangGraph CLI can be run separately.

### Start FastAPI

```bash
uvicorn api_server:app --reload
```

The API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Start Streamlit

Open another terminal and run:

```bash
streamlit run streamlit_api_app.py
```

### Run LangGraph CLI

```bash
python langgraph_chat.py
```
## 10. Docker Deployment
The project supports containerized deployment using Docker Engine and Docker Compose.

### Prerequisites

- Docker Engine
- Docker Compose v2
- A valid DashScope API key

### Configure environment variables

Create a `.env` file in the project root:

```env
DASHSCOPE_API_KEY=your_api_key
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen3.8-flash
```

**Never commit `.env` or API credentials to GitHub.**

### Build and start containers

Run from the project root:

```bash
docker compose up -d --build
```

Check service status:

```bash
docker compose ps
```

The frontend starts after the backend passes its health check.

### Access the application

| Service | URL |
|---|---|
| Streamlit Web Interface | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

### Container management

View container logs:

```bash
docker compose logs -f
```

Stop and remove containers:

```bash
docker compose down
```

Start services:

```bash
docker compose up -d
```

Rebuild images and start services:

```bash
docker compose up -d --build
```

### Persistent data and model cache

- The local `data/` directory is mounted into the backend container to preserve the ChromaDB database.
- The Hugging Face model cache is mounted into the backend container to reuse downloaded embedding and reranker models.
- The Hugging Face cache path in `compose.yaml` is machine-specific and may need adjustment on other systems.
- The `.env` file is excluded from the Docker build context through `.dockerignore`.

## 11. Engineering Highlights

- Modular RAG pipeline design and implementation
- Hybrid retrieval with vector search, BM25, and Reciprocal Rank Fusion (RRF)
- BGE cross-encoder reranking
- Multi-evidence retrieval and greedy evidence coverage optimization
- LangGraph-based Agent workflow orchestration
- FastAPI REST API and Streamlit application development
- Document ingestion, version management, and deletion
- Retrieval evaluation, ablation studies, and quantitative error analysis
- Automated unit, integration, API, and end-to-end testing


## 12. Testing and Quality Assurance

The project includes unit tests, API tests, component integration tests, and end-to-end tests.

### Test Coverage

| Test Category | Coverage |
|---|---|
| Agent Graph | Workflow orchestration and fallback behavior |
| RAG Pipeline | Retrieval, reranking, and evidence selection |
| Vector Store | ChromaDB operations and hybrid retrieval |
| Document Processing | File loading, text splitting, and ingestion |
| REST API | Chat, upload, document listing, and deletion |
| End-to-End | Document upload, retrieval, answer generation, and deletion |

### Test Results

- Total tests passed: **231**
- Failed tests: **0**
- Overall test coverage: **99%**
- End-to-end integration tests: **2**

Most core application modules, including FastAPI routes, LangGraph workflow, RAG services, and vector store operations, achieved 100% test coverage. The evidence selection module achieved 98% coverage.

### End-to-End Testing

The end-to-end tests use:

- A real FastAPI application and TestClient
- An isolated ChromaDB instance
- Real document loading and text splitting
- Real vector storage and BM25 retrieval
- The actual LangGraph workflow
- Deterministic fake embedding, reranker, and LLM components

The tests validate document ingestion, vector and BM25 retrieval with RRF fusion, LangGraph answer generation, source attribution, multi-document isolation, and document deletion.

### Run Tests

```bash
python -m pytest ./tests -v
```

Run tests with coverage:

```bash
python -m pytest ./tests --cov --cov-branch --cov-report=term-missing
```

## 13. Future Improvements

- Expand the multi-evidence evaluation dataset.
- Improve query decomposition and evidence alignment.
- Add retrieval and answer-quality evaluation.
- Introduce structured logging and latency monitoring.
- Improve document parsing and chunking strategies.
- Expand automated test coverage for production-oriented edge cases.

## 14. Project Status

The core RAG pipeline, retrieval strategies, LangGraph workflow, FastAPI backend, and Streamlit interfaces have been implemented and tested.

Further work is focused on evaluation reliability, observability, and production-oriented engineering.