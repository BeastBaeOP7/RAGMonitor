# AI Monitoring & Observability

An end-to-end **RAG monitoring and observability system** built to measure, debug, and evaluate Retrieval-Augmented Generation pipelines.

The project goes beyond simply generating an answer. Every request is monitored across the complete RAG lifecycle — retrieval, reranking, context construction, generation, failure detection, evaluation, latency, token usage, cost, and distributed tracing.

---

## 1. What This Project Does

A traditional RAG system looks like:

```text
User Query
    ↓
Retrieve Documents
    ↓
Rerank Documents
    ↓
Build Context
    ↓
LLM Generation
    ↓
Answer
```

This project adds an observability and evaluation layer around that pipeline:

```text
                         ┌──────────────────────┐
                         │      User Query      │
                         └──────────┬───────────┘
                                    ↓
                         ┌──────────────────────┐
                         │      Retrieval       │
                         │  ChromaDB + Embeddings│
                         └──────────┬───────────┘
                                    ↓
                         ┌──────────────────────┐
                         │      Reranking       │
                         │   Cross-Encoder      │
                         └──────────┬───────────┘
                                    ↓
                         ┌──────────────────────┐
                         │   Context Building   │
                         └──────────┬───────────┘
                                    ↓
                         ┌──────────────────────┐
                         │     Generation       │
                         │     OpenAI LLM       │
                         └──────────┬───────────┘
                                    ↓
                         ┌──────────────────────┐
                         │    Final Response    │
                         └──────────┬───────────┘
                                    │
                 ┌──────────────────┼──────────────────┐
                 ↓                  ↓                  ↓
        ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
        │ Failure        │ │ RAG Evaluation │ │  Observability │
        │ Detection      │ │                │ │                │
        └────────────────┘ └────────────────┘ └────────────────┘
                                                    │
                                                    ↓
                                              ┌────────────┐
                                              │  Langfuse  │
                                              └────────────┘
```

The goal is to make a RAG application **measurable, debuggable, and observable**, rather than treating the LLM response as a black box.

---

# 2. Core Capabilities

## RAG Pipeline

The system implements a complete RAG workflow:

* PDF document ingestion
* Document chunking
* Embedding generation
* Vector storage
* Similarity retrieval
* Cross-encoder reranking
* Context construction
* LLM generation

## Failure Detection

The pipeline automatically detects failures at different stages.

Currently supported failure categories include:

* Retrieval failure
* Reranking failure
* Context failure
* Generation/refusal failure

Each failure contains structured information such as:

* Failure type
* Pipeline stage
* Human-readable message
* Evidence
* Failure status

This allows failures to be analyzed programmatically instead of relying on log messages.

## RAG Evaluation

Every pipeline execution can be evaluated across four dimensions:

| Metric              | Purpose                                                      |
| ------------------- | ------------------------------------------------------------ |
| Retrieval Relevance | Measures how relevant the retrieved documents are            |
| Context Relevance   | Measures whether useful context was constructed              |
| Answer Relevance    | Measures whether the generated answer addresses the query    |
| Faithfulness        | Measures whether the answer is supported by the RAG pipeline |

Scores are normalized between `0.0` and `1.0`.

The current evaluator is intentionally **deterministic and lightweight** and does not require an additional LLM call.

## LLM Observability

The complete request is traced through Langfuse.

The system records:

* Retrieval latency
* Reranking latency
* Context-building latency
* LLM generation latency
* Input tokens
* Output tokens
* Total tokens
* Input cost
* Output cost
* Total cost
* Failure information
* Evaluation scores
* Trace ID

This makes it possible to investigate individual requests and identify quality, latency, and cost problems.

---

# 3. End-to-End Workflow

## Step 1 — Document Ingestion

Source documents are loaded from the local document directory.

The ingestion service uses PyMuPDF to extract text from PDF files.

```text
PDF
 ↓
PyMuPDF
 ↓
Extracted Pages
 ↓
Recursive Character Splitter
 ↓
Document Chunks
```

Each chunk contains:

* Document ID
* Chunk ID
* Text content
* Source metadata

The chunking configuration is controlled by the ingestion service.

---

## Step 2 — Embedding Generation

Each document chunk is converted into a vector representation using the embedding service.

```text
Document Chunk
      ↓
Embedding Model
      ↓
Vector Representation
```

The generated embeddings are stored in ChromaDB.

---

## Step 3 — Vector Storage

ChromaDB provides persistent vector storage for the document chunks.

Each stored record contains:

* Chunk ID
* Document content
* Embedding
* Document metadata
* Source information

The collection uses cosine similarity for retrieval.

The local ChromaDB database is intentionally excluded from Git because it is generated runtime data.

---

## Step 4 — Retrieval

When a user submits a query:

```text
User Query
    ↓
Query Embedding
    ↓
ChromaDB Similarity Search
    ↓
Top-K Retrieved Documents
```

The retriever records:

* Query
* Number of documents retrieved
* Retrieval scores
* Retrieved document IDs
* Retrieval latency

For example:

```text
top_k = 5

Retrieved:
    document_1  score=0.87
    document_2  score=0.81
    document_3  score=0.76
```

---

## Step 5 — Reranking

The initially retrieved documents are passed to the reranker.

```text
Top-K Retrieved Documents
          ↓
    Cross-Encoder
          ↓
Relevance Scoring
          ↓
Top-N Documents
```

The reranker records:

* Candidate count
* Selected document count
* Retrieval scores
* Reranking scores
* Reranking latency

This improves the quality of the context passed to the LLM.

---

## Step 6 — Context Construction

The selected documents are converted into the final context supplied to the language model.

```text
Reranked Documents
        ↓
Context Builder
        ↓
Final Context
```

The system records:

* Number of context chunks
* Total context characters
* Whether context was truncated

---

## Step 7 — LLM Generation

The query and constructed context are passed to the configured OpenAI model.

```text
Query + Retrieved Context
          ↓
       OpenAI LLM
          ↓
      Final Answer
```

The generation stage records:

* Model
* Prompt
* Response
* Input tokens
* Output tokens
* Total tokens
* Input cost
* Output cost
* Total cost
* Generation latency

---

# 4. Failure Detection Workflow

Failure detection happens after generation so that the system can evaluate the complete request.

```text
Retrieval
    ↓
Reranking
    ↓
Context
    ↓
Generation
    ↓
Failure Detector
```

The detector checks for conditions such as:

### Retrieval failure

No documents were retrieved.

```text
documents_retrieved = 0
```

### Reranking failure

Documents were retrieved, but the reranker produced no usable results.

### Context failure

Documents exist, but no usable context reaches generation.

### Generation failure

The model produces an explicit refusal or indicates that the supplied information is insufficient.

If no failure is detected:

```text
failure = None
```

This distinction is important because a successful RAG request should not be represented as an empty failure object.

---

# 5. Evaluation Workflow

Evaluation runs after failure detection.

```text
                    RAG Pipeline
                         │
                         ↓
                 Failure Detection
                         │
                         ↓
                   RAG Evaluation
                         │
              ┌──────────┼──────────┐
              ↓          ↓          ↓
        Retrieval     Context     Answer
        Relevance    Relevance   Relevance
                         │
                         ↓
                    Faithfulness
```

The evaluator currently calculates four deterministic metrics.

### Retrieval Relevance

Uses retrieval scores to estimate how relevant the retrieved documents are.

### Context Relevance

Measures whether usable context was produced.

### Answer Relevance

Checks whether the system produced a meaningful answer instead of a refusal.

### Faithfulness

Currently derived from the answer/context evaluation signal.

These scores are stored as structured evaluation results.

Example:

```text
retrieval_relevance: 0.867
context_relevance:   1.000
answer_relevance:    1.000
faithfulness:        1.000

overall_score:       0.967
```

---

# 6. Observability Workflow

Langfuse provides request-level tracing.

A typical trace looks like:

```text
rag-request
│
├── retrieval
│
├── reranking
│
├── context-building
│
└── llm-generation
```

The root trace contains information about the overall request.

Individual spans contain stage-specific information.

The generation span additionally records:

```text
Model
Input Tokens
Output Tokens
Total Tokens
Input Cost
Output Cost
Total Cost
Latency
```

Evaluation metrics are also pushed to Langfuse so that model quality can be analyzed alongside operational metrics.

---

# 7. Example Successful Request

A successful request can produce output similar to:

```text
AI MONITORING & OBSERVABILITY

Query: What is retrieval augmented generation?

Retrieval Augmented Generation (RAG) systems retrieve relevant
information from a knowledge base and provide that information
to a language model as context. The process includes retrieval,
reranking, and generation.

FAILURE DETECTION

Status: No failure detected.

EVALUATION

retrieval_relevance: 0.867
context_relevance:   1.000
answer_relevance:    1.000
faithfulness:        1.000

Overall score: 0.967

MODEL

gpt-4o-mini

TOKENS

Input:  134
Output: 66
Total:  200

COST

Input:  $0.00002010
Output: $0.00003960
Total:  $0.00005970

LATENCY

Generation: ~1970 ms
```

The corresponding Langfuse trace can then be inspected to understand exactly how the request moved through the pipeline.

---

# 8. Project Structure

```text
ai-monitoring-observability/
│
├── app/
│   │
│   ├── api/
│   │   └── routes.py
│   │
│   ├── config/
│   │   └── settings.py
│   │
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   └── failure_detector.py
│   │
│   ├── models/
│   │   ├── evaluation.py
│   │   ├── requests.py
│   │   ├── responses.py
│   │   ├── retrieval.py
│   │   └── telemetry.py
│   │
│   ├── observability/
│   │   ├── costs.py
│   │   ├── metrics.py
│   │   └── tracing.py
│   │
│   └── rag/
│       ├── context.py
│       ├── embeddings.py
│       ├── generator.py
│       ├── ingestion.py
│       ├── pipeline.py
│       ├── reranker.py
│       └── retriever.py
│
├── dashboard/
│   ├── app.py
│   ├── components.py
│   └── queries.py
│
├── data/
│   └── evaluation/
│       └── dataset.json
│
├── scripts/
│   ├── ingest.py
│   └── run_observed_rag.py
│
├── .github/
│   └── workflows/
│       └── regression.yml
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

Local development artifacts such as tests, source PDFs, `.env`, and the local vector database are intentionally excluded from version control.

---

# 9. Installation

## Clone the Repository

```bash
git clone <repository-url>
cd ai-monitoring-observability
```

## Create Virtual Environment

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 10. Environment Configuration

Create a `.env` file in the project root.

The application requires credentials/configuration for the services enabled in the project, including:

```text
OPENAI_API_KEY
LANGFUSE_PUBLIC_KEY
LANGFUSE_SECRET_KEY
LANGFUSE_HOST
```

Use the appropriate values for your environment.

**Never commit `.env` or API keys to Git.**

The repository `.gitignore` excludes environment files and other sensitive credentials.

---

# 11. Running the Pipeline

The observed RAG pipeline can be executed with:

```bash
python -m scripts.run_observed_rag
```

The workflow is:

```text
Start
 ↓
Load configuration
 ↓
Initialize RAG services
 ↓
Index source document
 ↓
Generate embeddings
 ↓
Store vectors in ChromaDB
 ↓
Receive query
 ↓
Retrieve documents
 ↓
Rerank documents
 ↓
Build context
 ↓
Generate answer
 ↓
Detect failures
 ↓
Evaluate response
 ↓
Record Langfuse telemetry
 ↓
Display results
```

The resulting output includes the generated response and operational metrics.

---

# 12. Testing

The project maintains a local regression test suite covering the major components.

Tests cover:

* Retrieval
* Reranking
* Embeddings
* Ingestion
* RAG pipeline
* Failure detection
* Evaluation
* Models
* Cost calculation
* Metrics
* Langfuse integration
* Tracing
* Observability

Run the complete test suite with:

```bash
pytest
```

Current validation baseline:

```text
42 passed
6 warnings
```

The warnings are currently dependency deprecation warnings and do not cause test failures.

Tests are intentionally kept out of the public repository for this project configuration, but remain available locally as the regression safety net.

---

# 13. Regression Workflow

The repository includes a GitHub Actions workflow for regression validation.

The intended development workflow is:

```text
Make Change
    ↓
Run Local Tests
    ↓
pytest
    ↓
Review Git Diff
    ↓
Commit
    ↓
Push
    ↓
GitHub Actions
    ↓
Regression Validation
```

Changes should not be pushed without first verifying that the local test suite passes.

---

# 14. Cost Monitoring

LLM usage is tracked at the generation stage.

For every generation request, the system records:

```text
Input Tokens
Output Tokens
Total Tokens

Input Cost
Output Cost
Total Cost
```

This allows cost to be analyzed at the request level.

For example:

```text
Input:  $0.00002010
Output: $0.00003960
Total:  $0.00005970
```

The cost calculation is kept separate from the generation implementation so that operational metrics can be analyzed independently.

---

# 15. Latency Monitoring

Pipeline stages expose latency information.

The major stages are:

```text
Retrieval
    ↓
Reranking
    ↓
Context Building
    ↓
Generation
```

This makes it possible to identify whether performance problems originate from:

* Embedding generation
* Vector retrieval
* Reranking
* Context construction
* LLM generation

The generation latency is also included in the final request output.

---

# 16. Design Principles

The project follows several principles.

### Observability First

Every important RAG stage should expose measurable information.

### Structured Telemetry

Metrics, costs, failures, and evaluation results are represented as structured models rather than unstructured log strings.

### Deterministic Evaluation

The initial evaluator avoids additional LLM calls so that evaluation is inexpensive and reproducible.

### Failure Awareness

A response is not considered successful simply because the LLM returned text.

Retrieval, context, and generation failures are evaluated separately.

### Separation of Concerns

The system separates:

```text
RAG
│
├── Retrieval
├── Reranking
├── Context
└── Generation

Evaluation
│
├── Failure Detection
└── Quality Evaluation

Observability
│
├── Metrics
├── Costs
└── Tracing
```

This allows individual components to evolve independently.

---

# 17. Future Improvements

Potential future improvements include:

* More sophisticated retrieval evaluation
* Ground-truth based evaluation datasets
* LLM-as-a-judge evaluation
* Semantic faithfulness scoring
* Hallucination detection
* Retrieval threshold monitoring
* Automated quality regression detection
* Production dashboards
* Alerting on cost or latency thresholds
* Query-level analytics
* Evaluation trend analysis
* More comprehensive Langfuse datasets and experiments

These are intentionally separate from the current lightweight implementation.

---

# 18. Security & Local Artifacts

The following resources are intentionally excluded from version control:

```text
.env
tests/
data/documents/
data/embeddings/
__pycache__/
.pytest_cache/
*.log
```

These contain either:

* Secrets
* Local development data
* Generated vector databases
* Test infrastructure
* Runtime artifacts

The repository contains the application source code and reproducible project configuration without exposing local credentials or development artifacts.

---

# 19. Summary

This project demonstrates an observable RAG architecture where a request is monitored from beginning to end:

```text
                     ┌──────────────────┐
                     │    User Query    │
                     └────────┬─────────┘
                              ↓
                     ┌──────────────────┐
                     │    Retrieval     │
                     └────────┬─────────┘
                              ↓
                     ┌──────────────────┐
                     │    Reranking     │
                     └────────┬─────────┘
                              ↓
                     ┌──────────────────┐
                     │     Context      │
                     └────────┬─────────┘
                              ↓
                     ┌──────────────────┐
                     │    Generation    │
                     └────────┬─────────┘
                              ↓
               ┌──────────────┼──────────────┐
               ↓              ↓              ↓
        Failure Detection  Evaluation   Observability
                                             ↓
                                          Langfuse
```

The result is a RAG system where **quality, reliability, latency, token usage, cost, and failures can all be inspected rather than hidden behind a single LLM response.**
