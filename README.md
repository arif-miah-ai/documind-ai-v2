<div align="center">

# DocuMind AI V2

### Multilingual Retrieval-Augmented Generation (RAG) & Document Intelligence

**Ask questions in English or বাংলা · Retrieve relevant evidence · Generate source-grounded answers**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![E5](https://img.shields.io/badge/Embeddings-Multilingual_E5-6366F1?style=flat-square)](https://huggingface.co/intfloat/multilingual-e5-small)
[![Qdrant](https://img.shields.io/badge/Vector_DB-Qdrant-DC244C?style=flat-square)](https://qdrant.tech/)
[![Gemini](https://img.shields.io/badge/LLM-Gemini-4285F4?style=flat-square)](https://ai.google.dev/)
[![Docker](https://img.shields.io/badge/Docker-Deployment-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)

[![Live UI](https://img.shields.io/badge/Open-Streamlit_Demo-0F766E?style=for-the-badge)](https://documind-ai-v2-ai.streamlit.app/)
[![API Docs](https://img.shields.io/badge/Open-Swagger_API-1D4ED8?style=for-the-badge)](https://documind-ai-v2-n7u1.onrender.com/docs)
[![Source Code](https://img.shields.io/badge/View-GitHub_Repository-24292F?style=for-the-badge&logo=github)](https://github.com/arif-miah-ai/documind-ai-v2)

Developed by **[Arif Miah](https://github.com/arif-miah-ai)** · AI Engineering Portfolio Project

</div>

---

## Project overview

DocuMind AI V2 is an end-to-end multilingual document question-answering system that combines semantic search, vector storage, sparse retrieval, a generative language model and an interactive knowledge workspace.

The system addresses a common business problem: finding reliable answers across scattered HR policies, operational manuals, internal procedures and support documents without manually searching every file. Rather than relying only on an LLM's general knowledge, DocuMind retrieves relevant passages from indexed documents and provides answers with inspectable source references.

**Project scope:** a reproducible portfolio prototype using fictional Novera Labs documents. The full E5 + Qdrant + Gemini pipeline was verified locally. The current free-tier cloud deployment can display the UI and connect to the API, but semantic requests may fail with HTTP 502 because the embedding runtime exceeds the 512 MB Render instance memory limit.

> The project is a functional local RAG demonstration, not a production SLA or enterprise security certification. Pretrained models were integrated; no embedding model or LLM was trained or fine-tuned.

## Results at a glance

| Evaluation corpus | Retrieval result | Verification |
| :--- | :--- | :--- |
| **20** fictional documents | **1.0000** semantic Recall@4 | **14/14** local automated tests passed |
| **65** indexed passages | **1.0000** semantic MRR | Local offline and full RAG HTTP smoke tests passed |
| **73** evaluation questions | **5/5** unanswerable test questions without retrieval in dense E5 mode | **6/6** manually reviewed answerable English examples correct and supported |

Results are from the bundled synthetic corpus and local test runs. They must not be interpreted as production accuracy, a guarantee of factual generation, or cloud performance.

## Table of contents

- [Business use cases](#business-use-cases)
- [Key capabilities](#key-capabilities)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Data and retrieval evaluation](#data-and-retrieval-evaluation)
- [Application and API](#application-and-api)
- [Getting started](#getting-started)
- [Full semantic RAG setup](#full-semantic-rag-setup)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Cloud deployment](#cloud-deployment)
- [Project structure](#project-structure)
- [Security and limitations](#security-and-limitations)
- [Engineering decisions and roadmap](#engineering-decisions-and-roadmap)
- [About the developer](#about-the-developer)

## Business use cases

| Potential client use case | What the system demonstrates |
| --- | --- |
| HR knowledge assistant | Search leave, attendance and workplace policies in natural language. |
| Internal knowledge base | Retrieve policy and procedure passages with original document references. |
| Customer support assistant | Locate troubleshooting and response instructions in indexed manuals. |
| Multilingual document search | Support English and Bangla questions using a multilingual embedding model. |
| Document analysis workflow | Upload supported text-based documents, ask questions and summarize retrieved excerpts. |

These are adaptable demonstration scenarios, not claims of production client deployments.

## Key capabilities

- **Multilingual RAG:** English and Bangla question answering with pretrained multilingual E5 embeddings.
- **Three retrieval modes:** dense semantic search, BM25 keyword search and hybrid Reciprocal Rank Fusion (RRF).
- **Document ingestion:** PDF, DOCX, TXT, Markdown and CSV extraction, text chunking, embedding and indexing.
- **Source-grounded generation:** Gemini-generated answers with citations such as `[S1]`, linked to source filenames, locations and passages.
- **Insufficient-context handling:** abstains when there is no qualifying evidence; checks whether generated citation identifiers are valid.
- **Knowledge workspace:** document listing, document-specific search, top-K control, optional built-in corpus, uploads and private-document deletion.
- **Conversation support:** recent user questions can be passed as contextual history; selected document excerpts can be summarized.
- **Two runtime profiles:** a low-dependency offline baseline and a full semantic RAG configuration.
- **Engineering controls:** application API-key authentication, workspace-scoped private records, input validation, request and upload limits, health and diagnostic endpoints.

## System architecture

```mermaid
flowchart LR
    U["User: English / Bangla"] --> UI["Streamlit workspace"]
    UI --> API["FastAPI"]
    API --> SVC["Document / retrieval service"]
    SVC --> ING["Upload: extract and chunk"]
    ING --> EMB["Embedding provider"]
    EMB --> STORE["Vector store: Qdrant / SQLite"]
    SVC --> RET["Dense / BM25 / hybrid retrieval"]
    STORE --> RET
    RET --> EVID["Ranked evidence"]
    DEMO["Bundled 65-passage demo corpus"] --> RET
    EVID --> GEN["Gemini / extractive answer"]
    GEN --> VAL["Citation validation / refusal"]
    VAL --> API
```

### Processing workflow

1. Extract text from documents and split it into overlapping passages.
2. Convert passages and queries into compatible vectors using the configured embedding provider.
3. Store or load the document vectors; scope private uploads to the current workspace.
4. Retrieve relevant passages using semantic, keyword or hybrid ranking.
5. Construct an evidence-based prompt for Gemini, or return extractive evidence in offline mode.
6. Return the answer, citation references, source text, retrieval scores and request latency to the Streamlit interface.

### Runtime profiles

| | Offline baseline | Full semantic RAG | Semantic local alternative |
| --- | --- | --- | --- |
| Embedding | Hash, 768 dimensions | Multilingual E5, 384 dimensions | Multilingual E5, 384 dimensions |
| Vector storage | SQLite | Qdrant Cloud | SQLite |
| Generation | Extractive evidence | Gemini | Extractive or Gemini |
| Credentials | No external provider keys | Qdrant + Gemini keys | Gemini key only when enabled |
| Typical use | Reproducible testing; low-memory demo | Full document RAG | Semantic testing without Qdrant |

The extractive baseline returns relevant excerpts and is **not** an LLM-generated answer.

## Technology stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11 |
| NLP and embeddings | Sentence Transformers, CPU PyTorch, `intfloat/multilingual-e5-small`, NumPy |
| Sparse and hybrid retrieval | BM25, cosine similarity, Reciprocal Rank Fusion |
| Vector storage | Qdrant Cloud, SQLite |
| Generative AI | Google Gemini API; configurable model |
| Document parsing | pypdf, python-docx, supported text and CSV parsing |
| Backend | FastAPI, Uvicorn, HTTPX |
| Frontend | Streamlit |
| Experimentation | Jupyter / Google Colab |
| Quality assurance | unittest, FastAPI TestClient, mocked upstream integrations, HTTP smoke checks |
| Delivery | Docker, GitHub Actions workflow, Render, Streamlit Community Cloud |

## Data and retrieval evaluation

### Dataset and configuration

- Corpus: 20 **fictional** English/Bangla documents, covering HR, security, finance and operational policies.
- Indexed passages: 65; target chunk size: 600 characters; overlap: 100 characters.
- Question set: 73 total. Frozen test split: 54 questions (49 answerable and 5 unanswerable).
- Selection: Top-K = 4 for the recorded benchmark; E5 similarity threshold = 0.80, hash threshold = 0.14.
- Dense model: `intfloat/multilingual-e5-small` (384-dimensional vectors).

<p align="center">
  <img src="artifacts/dataset_overview.png" alt="Fictional corpus and evaluation dataset overview" width="85%">
</p>

### Retrieval benchmark

| Method | Recall@4 | Document precision@4 | MRR | Hit rate | Negative no-retrieval rate | Mean ranking latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hash | 0.8776 | 0.5561 | 0.8061 | 0.8776 | 0.4000 | 0.165 |
| BM25 | 0.9796 | 0.5000 | 0.9694 | 0.9796 | 0.0000 | 0.363 |
| Hybrid hash | 0.9796 | 0.4643 | 0.9014 | 0.9796 | 0.0000 | 0.640 |
| **Dense E5** | **1.0000** | **0.5952** | **1.0000** | **1.0000** | **1.0000** | **0.120** |
| Hybrid E5 | 1.0000 | 0.4456 | 0.9847 | 1.0000 | 0.0000 | 0.446 |

<p align="center">
  <img src="artifacts/retrieval_comparison.png" alt="Comparison of hash, BM25, hybrid and semantic retrieval metrics" width="90%">
</p>

**Interpretation:** Dense E5 was selected as the default semantic method because it provided the strongest combined ranking quality, document precision and rejection of the five unanswerable questions in this test split. Hybrid E5 matched recall but retrieved passages for the negative questions.

The reported latency is **local ranking time with precomputed document vectors and cached semantic query vectors**. It excludes model startup, query encoding, network calls and LLM generation. It is not an end-to-end response-time benchmark.

### LLM answer evaluation

The included manual evaluation contains eight English examples: six answerable and two unanswerable.

| Check | Observed result |
| --- | ---: |
| Answer correctness (answerable sample) | 6/6 |
| All claims supported by cited evidence (answerable sample) | 6/6 |
| Correct refusal (unanswerable sample) | 2/2 |

This small, manually scored sample is evidence of observed behavior, not a statistically representative evaluation of multilingual generation or hallucination rate.

**Reproducible evidence:** [retrieval metrics](artifacts/retrieval_metrics.csv) · [retrieval report](artifacts/retrieval_report.json) · [scored LLM responses](artifacts/llm_manual_evaluation_scored.csv) · [experiment configuration](artifacts/config.json) · [Colab notebook](notebooks/DocuMind_AI_V2_End_to_End.ipynb).

## Application and API

### Example questions

| English | বাংলা |
| --- | --- |
| How many paid annual leave days do permanent employees receive? | কর্মীদের বার্ষিক ছুটি কত দিন? |
| How quickly should a critical security incident be acknowledged? | অনুমোদিত দেশীয় খরচ কত কার্যদিবসের মধ্যে ফেরত দেওয়া হয়? |
| What is required to access internal applications remotely? | কর্মীদের ছুটির নীতি কী? |

Example from the successful local full RAG smoke test:

> **Question:** How many annual leave days do employees receive?  
> **Answer:** Permanent employees receive 20 paid working days of annual leave per calendar year [S1].  
> **Source:** `hr_leave.txt`, Annual leave section.  
> **Answer status:** `generated`.

The answer describes fictional policies in the demo corpus, not a real company's policy.

### REST API reference

Interactive API documentation: [Swagger UI](https://documind-ai-v2-n7u1.onrender.com/docs). For local execution, use `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Process liveness and configured providers |
| GET | `/v1/diagnostics` | Verify embedding and demo index connectivity |
| GET | `/v1/documents` | List built-in and workspace documents |
| POST | `/v1/documents` | Upload a document (multipart field `file`) |
| POST | `/v1/ask` | Ask a question or summarize selected excerpts |
| DELETE | `/v1/documents/{doc_id}` | Delete a private document |
| DELETE | `/v1/documents` | Clear private workspace documents |

Authenticated calls use the configured `X-API-Key` and a random 64-character hexadecimal `X-Workspace` token. Do not put real keys or tokens into public examples.

Sample authenticated request body for `POST /v1/ask`:

```json
{
  "question": "How many paid annual leave days do permanent employees receive?",
  "mode": "dense",
  "top_k": 4,
  "include_demo": true,
  "task": "qa"
}
```

The answer includes generation status, evidence and source references, retrieved passage count, provider details and latency. Retrieval scores are ranking scores, not probabilities. A successful `/health` response alone does not prove that the LLM or semantic retrieval is operational.

## Getting started

### 1. Clone the repository and configure the offline baseline

Windows Anaconda Prompt:

```bash
git clone https://github.com/arif-miah-ai/documind-ai-v2.git
cd documind-ai-v2

conda create -n documind-v2 python=3.11 -y
conda activate documind-v2

python -m pip install -r requirements.txt
python -m pip install -r frontend/requirements.txt

copy .env.example .env
python -m unittest discover -s tests -p "test_*.py" -v
```

On Linux/macOS, replace `copy .env.example .env` with `cp .env.example .env`.

The default configuration runs without external model or vector database API credentials. If you already have an existing `.env`, do not overwrite it.

### 2. Start FastAPI

From the repository root:

```bash
python -m uvicorn documind.api:app --env-file .env --host 127.0.0.1 --port 8000
```

- Health endpoint: http://127.0.0.1:8000/health
- Swagger documentation: http://127.0.0.1:8000/docs

### 3. Start Streamlit in a second terminal

Activate the same conda environment and enter the repository root:

```bash
conda activate documind-v2
python -m scripts.smoke_api --mode bm25

cd frontend
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
python -m streamlit run app.py
```

On Linux/macOS, use `cp .streamlit/secrets.toml.example .streamlit/secrets.toml` instead. If secrets already exist, keep them and edit only the required values.

`frontend/.streamlit/secrets.toml` must point to the API and contain the same application key as the backend, if configured.

```toml
DOCUMIND_API_URL = "http://127.0.0.1:8000"
DOCUMIND_API_KEY = ""
```

Open http://localhost:8501, connect to the backend and ask a sample question. With the default extractive profile, expect relevant evidence excerpts rather than Gemini generation.

## Full semantic RAG setup

Install the optional semantic dependencies in the same environment, from the repository root:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-semantic.txt
python -m scripts.check_e5
```

The pretrained E5 weights download when needed. This requires internet access, sufficient disk space and memory. The compatibility script checks sample vectors against the bundled semantic artifacts.

Edit the existing `.env` with your own values (the following are **placeholders**, not credentials):

```dotenv
EMBED_PROVIDER=e5
VECTOR_BACKEND=qdrant
GENERATION_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_gemini_api_key
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_DEMO_COLLECTION=documind_v2_demo_6669a81c9b
QDRANT_PRIVATE_COLLECTION=documind_v2_private_e5_s1
DOCUMIND_API_KEY=your_random_application_key
MIN_SIMILARITY=0.80
MAX_CHUNKS=250
REQUEST_LIMIT=45
```

The Gemini model name is the recorded project configuration; use a model accessible to your own Gemini account. Generate a fresh application key locally if needed:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Keep provider keys on the backend. Set the matching application key in the frontend secrets file, restart FastAPI and run:

```bash
python -m scripts.smoke_api --mode dense
```

The configured demo collection must contain the 65 original 384-dimensional cosine vectors with matching point IDs. For a new Qdrant account, provision and populate a compatible demo collection from the supplied artifacts or notebook workflow. The app treats the demo collection as read-only; do not overwrite someone else's collection or delete existing data. Use a separate collection for private uploads.

Alternatively, set `VECTOR_BACKEND=sqlite` to use E5 with the bundled semantic artifacts locally. Private uploads are not automatically migrated between storage backends.

## Testing and reproducibility

### Automated verification

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python -m scripts.check_e5
python -m scripts.smoke_api --mode dense
```

Run the smoke script with FastAPI already started and the application key configured. The E5 check requires the semantic dependencies.

**Recorded local result:** 14/14 automated tests passed. Test coverage includes:

- Artifact shape and vector checks, API health and authentication.
- BM25, dense and hybrid retrieval, Bangla tokenization and insufficient context.
- Private-workspace isolation, deduplication and deletion; demo immutability.
- Document format handling, request validation and summarization.
- Mocked Gemini citation validation, mocked Qdrant isolation and rate limiting.

The full local HTTP smoke run verified E5 embeddings (384D), a 65-point Qdrant demo index, a generated Gemini answer and private upload/retrieval. This live integration check is distinct from mocked unit tests.

See [test suite](tests/test_documind.py), [local test results](reports/test_results.txt), [smoke check](scripts/smoke_api.py), and [GitHub Actions workflow](.github/workflows/tests.yml).

## Cloud deployment

| Service | Link | Current status |
| --- | --- | --- |
| Streamlit Community Cloud | [Live document workspace](https://documind-ai-v2-ai.streamlit.app/) | UI deployed; authenticated document listing verified |
| Render FastAPI | [Swagger UI](https://documind-ai-v2-n7u1.onrender.com/docs) | API deployed; startup and health verified |
| Render health | [Health endpoint](https://documind-ai-v2-n7u1.onrender.com/health) | Liveness endpoint; not a full integration test |
| Full semantic cloud inference | E5 + Qdrant + Gemini | **Known issue:** insufficient RAM on 512 MB Render Free instance; semantic query returned HTTP 502 |
| Full semantic local inference | Anaconda + FastAPI + Streamlit | Successful local HTTP smoke test and English/Bangla UI examples |

Deployment configuration:

- `Dockerfile` and `render.yaml`: lightweight offline baseline.
- `Dockerfile.semantic`: CPU PyTorch and E5 runtime for a sufficiently provisioned host.
- `frontend/app.py`: Streamlit Cloud entry point from branch `main`.
- `frontend/requirements.txt`: frontend dependencies; `.streamlit/config.toml`: cloud UI theme.
- `DOCUMIND_API_URL` and `DOCUMIND_API_KEY`: set in Streamlit Cloud Secrets. Store Qdrant and Gemini credentials only in Render backend environment variables.

When deploying, verify authenticated diagnostics and an actual generated answer after checking liveness. Free services may have cold-start delays. The offline blueprint is not equivalent to the full RAG runtime. Render's ephemeral filesystem is not a durable storage guarantee.

**Troubleshooting and planned resolution:** the observed 502 was associated with a Render out-of-memory restart during E5 loading. Future investigation includes a quantized ONNX runtime with embedding-compatibility and retrieval re-evaluation, or deployment on an adequately sized instance. No optimization patch is included in this documented version.

## Project structure

```text
documind-ai-v2/
├── .github/workflows/         # Automated test workflow
├── .streamlit/                # Cloud UI configuration
├── artifacts/                 # Embeddings, chunks, metrics and visualizations
├── data/                      # Fictional corpus and question sets
├── docs/                      # Bangla local-to-deployment guide
├── documind/
│   ├── api.py                 # API endpoints and validation
│   ├── artifacts.py           # Corpus and vector loading/validation
│   ├── documents.py           # Document extraction and chunking
│   ├── embeddings.py          # Hash and E5 embedding providers
│   ├── generation.py          # Evidence prompts and citation handling
│   ├── retrieval.py           # Dense, BM25 and RRF retrieval
│   ├── service.py             # RAG orchestration
│   ├── settings.py            # Provider configuration
│   └── storage.py             # SQLite, Qdrant and workspace scoping
├── frontend/
│   ├── .streamlit/            # Local theme and secrets example
│   ├── app.py                 # Streamlit knowledge workspace
│   └── requirements.txt
├── notebooks/                 # Original starter Colab notebook
├── reports/                   # Recorded local verification reports
├── scripts/                   # E5 compatibility and HTTP smoke checks
├── tests/                     # Unit/integration test suite
├── .env.example               # Safe configuration template
├── Dockerfile
├── Dockerfile.semantic
├── render.yaml
├── requirements.txt
├── requirements-semantic.txt
└── README.md
```

Additional setup notes: [Bangla local-to-deployment guide](docs/LOCAL_TO_DEPLOY_BN.md).

## Security and limitations

- Keep `.env`, `secrets.toml`, runtime files and real credentials out of version control. Rotate any credentials that have been exposed.
- Application keys and random workspace identifiers implement demo-level access controls; this is not complete enterprise identity management, RBAC or a security audit.
- Private-document retrieval and deletion are workspace-scoped; the built-in demo corpus is read-only through the application.
- Upload only authorized, non-confidential demonstration documents. Remote mode sends relevant text to remote providers. The UI does not expose provider credentials.
- Supported PDFs must contain extractable text; scanned-only PDFs may need a separate OCR pipeline.
- The corpus and manual evaluations are small and synthetic. Citation validation checks reference identifiers but cannot guarantee every generated claim is correct. Retrieval quality depends on document quality, model and threshold configuration.
- Production deployments require stronger user identity/authorization, prompt-injection defenses, monitoring, privacy and retention controls, load testing and resource sizing.

## Engineering decisions and roadmap

| Decision | Reason / trade-off |
| --- | --- |
| Pretrained multilingual E5 | Cross-language semantic representation without training a large embedding model from scratch; higher runtime memory than hash. |
| Dense retrieval as default | Best combined recorded ranking and negative rejection on the project test set. BM25/RRF remain selectable for comparison. |
| Separate demo and private stores | Makes the bundled evaluation corpus immutable through the app while allowing workspace-specific uploads. |
| Offline extractive baseline | Reproducible development and testing without paid provider credentials. |
| FastAPI separated from Streamlit | Clear API contract and replaceable UI; backend credentials remain server-side. |
| Source citations and refusal | Improve inspectability of answers; they do not eliminate hallucinations. |

Potential next improvements: quantized embedding inference with parity testing, broader multilingual and adversarial RAG evaluation, OCR, streaming responses, production identity controls, observability and performance/load testing.

## About the developer

**Arif Miah — AI Engineering Portfolio**

I focus on developing end-to-end AI applications that combine machine learning, NLP, retrieval-augmented generation, API engineering, evaluation and practical deployment.

DocuMind demonstrates the ability to integrate pretrained models, design evidence-grounded retrieval workflows, build backend APIs and user-facing applications, compare retrieval strategies, test isolation and handle cloud resource constraints transparently.

Available to discuss remote AI engineering roles and freelance projects involving RAG assistants, multilingual document search, knowledge-base automation, FastAPI integrations and Streamlit dashboards.

[![GitHub](https://img.shields.io/badge/GitHub-arif--miah--ai-24292F?style=flat-square&logo=github)](https://github.com/arif-miah-ai)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Arif_Miah-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/arif-miahai/)
[![Kaggle](https://img.shields.io/badge/Kaggle-miadul-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/miadul)
[![Upwork](https://img.shields.io/badge/Upwork-Freelance_Profile-6FDA44?style=flat-square&logo=upwork&logoColor=white)](https://www.upwork.com/freelancers/~0115594c283469db84)

---

**Project:** DocuMind AI V2 · **Developer:** Arif Miah · [Repository](https://github.com/arif-miah-ai/documind-ai-v2)

