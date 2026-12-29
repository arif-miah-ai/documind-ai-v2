# DocuMind AI V2 — Multilingual RAG Document Assistant

**Developer:** Arif Miah | [GitHub](https://github.com/arif-miah-ai) | [LinkedIn](https://www.linkedin.com/in/arif-miahai/)

A document question-answering system for Bangla and English with document ingestion, retrieval, citations, and optional pretrained E5 / Qdrant Cloud / Gemini integration. The bundled corpus describes fictional Novera Labs. No model was trained or fine-tuned: the notebook generated embeddings, tuned retrieval and evaluated outputs.

## Architecture

```mermaid
flowchart TD
    A[Streamlit chat and upload] --> B[FastAPI]
    B --> C[Document parser and chunker]
    C --> D[Hash or multilingual E5]
    D --> E[SQLite or Qdrant private collection]
    B --> F[Dense / BM25 / hybrid RRF]
    G[Colab demo artifacts / read-only Qdrant] --> F
    E --> F
    F --> H{Evidence found?}
    H -->|Yes| I[Gemini or offline excerpts]
    H -->|No| J[Refusal]
    I --> K[Answer and source references]
    J --> K
```

| Mode | Embedding | Storage | Answer |
|---|---|---|---|
| Default local baseline | Hash 768D | SQLite + saved artifacts | Extractive excerpts, **not generative AI** |
| Full V2 RAG | intfloat/multilingual-e5-small 384D | Qdrant Cloud + saved artifacts | Gemini with source references |
| Optional semantic local | E5 384D | SQLite + saved semantic artifacts | Extractive or Gemini |

Existing demo Qdrant collection: `documind_v2_demo_6669a81c9b` (65 points, read only through this app). Private uploads use `documind_v2_private_e5_s1`, created separately. Remote keys are never needed in the UI.

## Results from the supplied Colab artifacts

20 fictional documents, 73 evaluation questions in total, 65 chunks, chunk size 600 characters and overlap 100. The frozen test set consists of 54 questions, including 49 answerable and 5 unanswerable. Top-K = 4.

| Method | Recall@4 | Document precision@4 | MRR | Negative no-retrieval rate |
|---|---:|---:|---:|---:|
| Hash | .8776 | .5561 | .8061 | .4000 |
| BM25 | .9796 | .5000 | .9694 | .0000 |
| Hybrid hash | .9796 | .4643 | .9014 | .0000 |
| E5 semantic | 1.0000 | .5952 | 1.0000 | 1.0000 |
| Hybrid E5 | 1.0000 | .4456 | .9847 | .0000 |

Source: `artifacts/retrieval_metrics.csv`. Metrics refer to the supplied small synthetic corpus, **not production accuracy**. Dense E5 is the preferred full-mode default; BM25/hybrid can retrieve irrelevant passages for unanswerable queries. Original semantic evaluation measured local retrieval, not the remote API's end-to-end speed.

The supplied 8-query English live-generation sample (`artifacts/llm_manual_evaluation_scored.csv`) has six answerable cases marked correct and supported, and two correct refusals. This is a small manual evaluation, not a statistical guarantee. See raw and scored CSVs for individual results.

![Retrieval comparison](artifacts/retrieval_comparison.png)

## Quick start (Windows Anaconda Prompt)

Extract the ZIP, open the folder containing this README, and run:

```bat
conda create -n documind-v2 python=3.11 -y
conda activate documind-v2
python -m pip install -r requirements.txt
python -m pip install -r frontend/requirements.txt
copy .env.example .env
python -m unittest discover -s tests -v
python -m uvicorn documind.api:app --env-file .env --host 127.0.0.1 --port 8000
```

Check http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs. In a second Anaconda Prompt, activate the environment and go to the project folder:

```bat
python -m scripts.smoke_api --mode bm25
cd frontend
python -m streamlit run app.py
```

Open http://localhost:8501. Click **Connect & load document list**, and ask “How many annual leave days do employees receive?” The baseline shows evidence excerpts including 20 working days, not a Gemini-generated answer. If a custom API key is set in the backend, configure the same key in `frontend/.streamlit/secrets.toml` (copy the example).

## Enable E5 + Qdrant + Gemini

Stop the API. In the project root with the environment active:

```bat
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-semantic.txt
python -m scripts.check_e5
```

The first inference downloads the pretrained model. The weights are deliberately not bundled. CPU torch and the model require significant disk and RAM; test on your local device before deployment. Use a sufficiently provisioned host for semantic mode; the lightweight Render blueprint is not a full semantic deployment.

Edit the existing .env file, replacing placeholders with your own credentials (never share or commit them):

```dotenv
EMBED_PROVIDER=e5
VECTOR_BACKEND=qdrant
GENERATION_PROVIDER=gemini
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_gemini_key
QDRANT_URL=https://your-cluster.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_key
QDRANT_DEMO_COLLECTION=documind_v2_demo_6669a81c9b
QDRANT_PRIVATE_COLLECTION=documind_v2_private_e5_s1
DOCUMIND_API_KEY=your_random_application_key
MIN_SIMILARITY=0.80
```

Generate a random application key locally with `python -c "import secrets; print(secrets.token_hex(32))"`. Copy the frontend secrets example and set its matching key. Restart API with the same uvicorn command. Run `python -m scripts.smoke_api --mode dense` in another prompt in the project root. Expected diagnostics: E5, 384D, 65 demo points, Qdrant, Gemini. A successful generated answer is needed to verify Gemini connectivity. If the original demo collection has expired or changed, re-index the original notebook artifacts; do not overwrite existing collections blindly. To avoid Qdrant, set VECTOR_BACKEND=sqlite with E5 embeddings and restart; private uploads do not migrate automatically.

## API reference

- GET `/health`: process liveness and configured providers (does not check remote providers).
- GET `/v1/diagnostics`: run embedding and demo index checks, may be slow on first invocation.
- GET `/v1/documents`: demo and authorized workspace document listings.
- POST `/v1/documents`: multipart form field `file` (PDF, DOCX, TXT, MD, CSV).
- DELETE `/v1/documents/{doc_id}`: delete private document only.
- DELETE `/v1/documents`: clear private workspace only.
- POST `/v1/ask`: JSON fields `question`, `mode` (dense/bm25/hybrid), `top_k` (1–8), `include_demo`, optional `doc_id`, `history` (last two user questions), `task` (qa/summary).

Protected endpoints require X-Workspace (random 64 hex characters) and X-API-Key if configured. Streamlit creates a random workspace secret in session state. API key is mandatory on Render. Use the API key and a fresh workspace token in Swagger.

## Deployment

1. Locally test and commit the project excluding `.env`, runtime data and secrets. See `.gitignore`. Create a GitHub repo, push the files.
2. For a free-tier baseline use the Render Docker blueprint (`render.yaml`). Copy its generated application API key from environment settings. For actual full RAG choose a Docker Web Service with `Dockerfile.semantic`, adequate CPU/RAM, and the full-mode env variables above. Health check `/health`. No guarantee of semantic workloads on low-memory free plans. SQLite files on an ephemeral host may disappear.
3. Streamlit Community Cloud: select repo / branch main / entry point `frontend/app.py` (dependencies in `frontend/requirements.txt`). In Advanced settings > Secrets add DOCUMIND_API_URL = "https://your-service.onrender.com" and DOCUMIND_API_KEY = "your_application_key". Do not add Gemini or Qdrant keys to Streamlit. Test connect, diagnostics and actual questions.
4. Run tests / examine logs, update README with actual live URLs, and only then create GitHub release v2.0.0.

## Project files

| Path | Purpose |
|---|---|
| data/documents, data/questions.* | Original fictional corpus and evaluation question set |
| artifacts/ | Exact user-supplied vectors, chunks, configuration, evaluation charts/reports |
| notebooks/ | Original starter V2 Colab notebook (not the final cloud-edited notebook) |
| documind/settings.py | Provider settings and env validation |
| documind/documents.py | File extraction, normalization, chunking |
| documind/embeddings.py | Hash and E5 embeddings |
| documind/artifacts.py | Saved corpus/vector loading + validation |
| documind/storage.py | SQLite / Qdrant and workspace-scoped data |
| documind/retrieval.py | BM25, cosine similarity, RRF |
| documind/generation.py | Evidence prompt, citation validation, refusal |
| documind/service.py | Orchestration |
| documind/api.py | FastAPI routes and request validation |
| frontend/app.py | Streamlit UI |
| tests/, scripts/, reports/ | Tests, smoke and model checks, actual local test records |
| docs/LOCAL_TO_DEPLOY_BN.md | Bangla walkthrough |
| Dockerfile*, render.yaml, .github/workflows/ | Deployment and CI |

## Limitations and safe use

Portfolio/demo implementation, not a production multi-tenant security boundary or a factual reliability guarantee. Session-scoped upload isolation is not a user-account system; lost tokens can leave orphaned uploads, so delete private files before closing the session. Process-local rate limiting and single worker are demo controls, not distributed quotas; public UI users may consume your provider quota. Use authored or authorized non-sensitive documents. Remote mode sends extracted text to Qdrant and Gemini, subject to provider terms. No OCR for scanned PDFs, no full-document exhaustive summary, top-K citations are checked for existence rather than independently verifying entailment. Retrieved text is untrusted; prompt injection and hallucinations cannot be eliminated by prompts. Large/adversarial uploads, authentication, retention, data governance, secrets rotation and quota management need hardening before real client use.

14 automated tests passed using the offline baseline and mocked provider calls. Live E5 model compatibility, Qdrant/Gemini connectivity, real Streamlit runtime, Docker build and remote deployment require verification in your environment. Dependencies use compatible ranges, not a frozen lockfile. Model repository: https://huggingface.co/intfloat/multilingual-e5-small
