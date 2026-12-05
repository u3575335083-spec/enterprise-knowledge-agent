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
    E --> F[Retrieve]

    subgraph Retrieval [Retrieval Layer]
        F --> G{Retrieval Mode}

        G -->|Hybrid| H[Hybrid Retrieval]
        G -->|Evidence-aware| I[Evidence-aware Retrieval]

        subgraph Hybrid_Pipeline [Hybrid Retrieval Pipeline]
            H --> J[BGE Embedding]
            J --> K[Vector Search]
            J --> L[BM25 Search]
            K --> M[RRF Fusion]
            L --> M
            M --> N[BGE Reranker]
            N --> O[Top-K Documents]
        end

        subgraph Evidence_Pipeline [Evidence-aware Retrieval Pipeline]
            I --> P[BGE Embedding]
            P --> Q[Hybrid Candidate Retrieval]
            Q --> S[Qwen Query Decomposition]
            S --> T{Needs Decomposition?}

            T -->|Yes| U[Per-subquery BGE Reranking]
            U --> V[Source-aware Greedy Evidence Selection]
            V --> X[Selected Evidence]

            T -->|No / Failed| Y[Original Query BGE Reranker]
            Y --> Z[Top-K Documents]
        end
    end

    O --> AA[Retrieved Documents]
    X --> AA
    Z --> AA

    AA --> AB{Any Documents Retrieved?}
    AB -->|Yes| AC[Prompt Construction]
    AB -->|No| AD[Fallback Response]

    AC --> AE[Qwen LLM]
    AE --> AF[Final Answer]

    AD --> AG[END]
    AF --> AG

    AH[Document Upload and Ingestion] --> AI[Text Splitting and Embedding]
    AI --> AJ[(ChromaDB)]
    AJ --> K

    I -.->|Retrieve-node fallback: exception or empty results| H
```

### Main Workflow Components

- **User Interfaces:** Streamlit web application and LangGraph command-line interface.
- **Backend:** FastAPI provides REST endpoints for chat and document management.
- **Workflow Orchestration:** LangGraph orchestrates query rewriting, retrieval, document-presence checking, answer generation, and fallback handling.
- **Hybrid Retrieval:** Combines vector search and BM25 using Reciprocal Rank Fusion (RRF), followed by BGE cross-encoder reranking.
- **Evidence-aware Retrieval:** Builds a hybrid candidate pool using vector search, BM25, and RRF. Qwen decomposes complex queries into sub-queries, BGE reranks candidates for each sub-query, and a source-aware greedy selector combines evidence coverage scoring with a source-diversity penalty. If decomposition is not used or produces insufficient valid sub-queries, the original query is reranked with BGE.
- **Knowledge Storage:** ChromaDB stores document embeddings and metadata.
- **Answer Generation:** The RAG service constructs prompts using retrieved documents and conversation history, then calls the Qwen LLM to generate answers.


## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| LLM | Qwen API (DashScope OpenAI-compatible API) |
| LLM Client | OpenAI Python SDK |
| Embedding | BGE via Sentence Transformers |
| Deep Learning Framework | PyTorch |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 (`rank-bm25`, `jieba`) |
| Ranking Fusion | Reciprocal Rank Fusion (RRF, custom implementation) |
| Reranking | BGE Cross-Encoder via Sentence Transformers |
| Agent Framework | LangGraph |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Document Processing | PyMuPDF, python-docx |
| Testing | pytest |

## 4. Retrieval Methods

### Hybrid Search

Combines semantic vector retrieval and BM25 keyword retrieval.

The two ranked lists are merged using Reciprocal Rank Fusion (RRF).

### Hybrid Search + Reranker

The fused candidates are reordered using a BGE cross-encoder reranker.

### Source-aware Greedy Evidence Selection

The evidence selector uses a two-stage greedy strategy:

1. **Initial Coverage:** Selects the top-ranked evidence for each valid sub-query.
2. **Iterative Selection:** Selects remaining candidates based on RRF coverage scores, adjusted by a source-diversity penalty.

The source penalty reduces the preference for repeatedly selecting evidence from the same source without strictly excluding it.

This strategy aims to improve multi-evidence coverage while maintaining source diversity.

### Evidence-aware Retrieval

An experimental retrieval approach designed for questions requiring multiple supporting evidence chunks.

The pipeline consists of:

1. Hybrid candidate retrieval using vector search, BM25, and RRF
2. Qwen-based query decomposition for complex multi-evidence questions
3. Per-subquery BGE cross-encoder reranking
4. Source-aware greedy evidence selection using RRF coverage scores and source-diversity penalties
5. Original-query BGE reranking fallback when decomposition is not used or produces insufficient valid sub-queries

This approach was implemented and evaluated separately from the standard hybrid retrieval pipeline.


## 5. Retrieval Evaluation

### Evaluation Metrics

All metrics are calculated per question and then averaged across the evaluation dataset.

- **Recall@K:** For each question, the number of Gold Evidence chunks retrieved within the Top-K results is divided by the total number of Gold Evidence chunks for that question. The per-question scores are then averaged across the dataset.
- **MRR (Mean Reciprocal Rank):** The average reciprocal rank of the first retrieved Gold Evidence for each question. It measures how early the first relevant chunk appears, not whether all supporting chunks are retrieved.
- **Complete Evidence@K:** The proportion of questions for which all annotated Gold Evidence chunks appear within the Top-K results.
- **Mean Gold Evidence Rank:** The average rank of all Gold Evidence chunks for each question, averaged across questions. Missing Gold Evidence is assigned a rank of K+1, where K is the number of retrieved results for that question. Lower values indicate better ranking performance.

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

**Comparison with Source-aware Greedy Selection:**

The Source-aware Greedy variant additionally applies a soft source-diversity penalty during iterative evidence selection. It achieved the same aggregate metrics as the standard Greedy Coverage strategy on this dataset. Therefore, this experiment does not demonstrate a measurable performance improvement from the source-diversity penalty.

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

The project provides two Streamlit web interfaces, a FastAPI REST API, and an independent LangGraph command-line interface.

### Streamlit Web Interfaces

- **Direct HTTP Integration:** Sends HTTP requests directly to the FastAPI `/chat` endpoint using the `requests` library.
- **API Client Integration:** Uses a dedicated API client (`api_client.py`) to communicate with FastAPI, supporting backend health checks, configurable retrieval parameters, and environment-based API URL configuration.

Both interfaces support two retrieval modes:

- `hybrid`
- `evidence_aware`

### FastAPI REST API

The FastAPI backend provides the following endpoints:

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks backend availability |
| `/chat` | POST | Executes the LangGraph workflow and returns generated answers and source references |
| `/knowledge-base/status` | GET | Returns knowledge base status and document chunk count |
| `/documents` | GET | Lists registered documents |
| `/documents/upload` | POST | Uploads and ingests documents with content hashing and version management |
| `/documents/{document_id}` | GET | Retrieves document metadata and text chunks |
| `/documents/{document_id}` | DELETE | Deletes a document and its associated text chunks |

### Document Management

The document management module supports:

- TXT, PDF, DOCX, and Markdown files
- A maximum upload size of 20 MB
- SHA-256-based file content identification
- Duplicate upload detection and skipping
- Document version management
- New-version validation before old-version cleanup
- Document listing, retrieval, and deletion

### LangGraph Command-Line Interface

The independent CLI (`langgraph_chat.py`) directly initializes the RAG service and invokes the LangGraph workflow.

It supports:

- Interactive retrieval mode selection
- Multi-turn conversations with conversation history management
- Answer generation and source reference display
- Conversation history clearing and session termination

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
│   ├── test_document_loader.py
│   ├── test_documents_api.py
│   ├── test_documents_routes.py
│   ├── test_embeddings.py
│   ├── test_end_to_end.py
│   ├── test_evidence_selector.py
│   ├── test_ingestion.py
│   ├── test_llm.py
│   ├── test_main_api.py
│   ├── test_qa.py
│   ├── test_reranker.py
│   ├── test_text_splitter.py
│   └── test_vector_store.py
│
├── api_client.py
├── api_server.py
├── langgraph_chat.py
├── main.py
├── streamlit_app.py
├── streamlit_api_app.py
│
├── scripts/
│   └── ... (辅助检查与调试脚本)
│
├── Dockerfile
├── compose.yaml
├── .dockerignore
├── requirements.txt
├── .gitignore
└── README.md
```

## 8. Installation

API_BASE_URL=http://127.0.0.1:8000
- `API_BASE_URL`: The FastAPI backend URL used by the API client. Defaults to `http://127.0.0.1:8000`.

### Prerequisites

- Python 3.14 (the current development environment)
- pip
- A DashScope API key

### Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux / WSL:

```bash
python -m venv .venv-linux
source .venv-linux/bin/activate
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

The project provides a FastAPI backend, two Streamlit web interfaces, and a LangGraph command-line interface.

Start the FastAPI backend before launching either Streamlit interface. The LangGraph CLI can be run separately.

### Start FastAPI

```bash
uvicorn main:app --reload
```

The API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### Start Streamlit

Start either Streamlit interface in a separate terminal after starting the FastAPI backend.

**Option 1: Direct HTTP Integration**

```bash
streamlit run streamlit_app.py
```
**Option 2: API Client Integration**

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

The environment variables are injected into the backend container at runtime through Docker Compose.
The frontend container uses `http://backend:8000` as its API base URL through the Docker Compose service network. This overrides the local default URL (`http://127.0.0.1:8000`).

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
- The Hugging Face model cache is mounted into the backend container as read-only to reuse downloaded embedding and reranker models.
- The Hugging Face cache path in `compose.yaml` is machine-specific and may need adjustment on other systems.
- The `.env` file is excluded from the Docker build context through `.dockerignore` and injected into the backend container at runtime.

### Deployment Verification

The Docker deployment was tested with the following operations:

- Backend health check and knowledge base status query.
- Streamlit application startup and interactive access.
- Successful question answering in both hybrid and evidence-aware retrieval modes.
- Document listing and document detail retrieval.
- TXT document upload, detail retrieval, and deletion through the API.
- Verification that the ChromaDB collection count returned to its original value after deleting the temporary test document.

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

### Test Scope

| Test Category | Tested Components and Behaviors |
|---|---|
| Agent Graph | Workflow orchestration and fallback behavior |
| RAG Pipeline | Retrieval, reranking, and evidence selection |
| Vector Store | ChromaDB operations and hybrid retrieval |
| Document Processing | File loading, text splitting, and ingestion |
| REST API | Chat, upload, document listing, and deletion |
| End-to-End | Document upload, retrieval, answer generation, and deletion |

### Test Environment

The latest full test and coverage run was performed in the following environment:

- Operating System: Ubuntu on WSL2
- Python: 3.14.4
- pytest: 9.2.0
- pytest-cov: 7.1.0
- coverage: 7.18.0

### Test Results

The latest automated test run reported:

| Metric | Result |
|---|---:|
| Total tests passed | 231 |
| Failed tests | 0 |
| Overall reported coverage | 99% |
| Statements | 2,988 |
| Uncovered statements | 15 |
| Branches | 406 |
| Partially covered branches | 5 |
| End-to-end integration tests | 2 |
| Test execution time | 126.87 seconds |

Most core application modules achieved 100% coverage:

| Module | Coverage |
|---|---:|
| `agent/graph.py` | 100% |
| `api/documents.py` | 100% |
| `loaders/document_loader.py` | 100% |
| `main.py` | 100% |
| `rag/embeddings.py` | 100% |
| `rag/evidence_selector.py` | 98% |
| `rag/ingestion.py` | 100% |
| `rag/llm.py` | 100% |
| `rag/qa.py` | 100% |
| `rag/reranker.py` | 100% |
| `rag/text_splitter.py` | 100% |
| `rag/vector_store.py` | 100% |

The overall coverage figure is the result reported by pytest-cov for all measured files, including test modules. It should not be interpreted as a production reliability guarantee.

### End-to-End Testing

The two end-to-end tests use:

- A real FastAPI application and TestClient
- An isolated ChromaDB instance
- Real document loading and text splitting
- Real vector storage and BM25 retrieval
- The actual LangGraph workflow
- Deterministic fake embedding, reranker, and LLM components

The tests validate document ingestion, vector and BM25 retrieval with RRF fusion, LangGraph answer generation, source attribution, multi-document isolation, and document deletion.

### Run Tests

Run the complete test suite:

```bash
python -m pytest ./tests -v
```

Run tests with statement and branch coverage:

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