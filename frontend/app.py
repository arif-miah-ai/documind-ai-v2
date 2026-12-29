"""DocuMind AI V2 — authenticated multilingual document workspace.

UI-only upgrade. All retrieval, generation, indexing and workspace isolation
remain in the existing FastAPI backend.
"""

import html
import os
import secrets

import httpx
import streamlit as st

st.set_page_config(
    page_title="DocuMind AI | Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Native Streamlit widgets for accessibility and responsive behavior.
# Static presentation CSS: no external assets, scripts, or network dependencies.
st.markdown(
    """
<style>
:root {
    --dm-ink: #17283f;
    --dm-muted: #62738a;
    --dm-line: #e1e7ef;
    --dm-accent: #235bda;
    --dm-surface: #ffffff;
}
[data-testid="stAppViewContainer"] {
    background: #f5f7fb;
}
[data-testid="stHeader"] {
    background: rgba(245, 247, 251, .96);
}
.block-container {
    max-width: 1100px;
    padding-top: 4.2rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid var(--dm-line);
}
[data-testid="stSidebarContent"] {
    padding-top: .4rem;
}
.dm-sidebar-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    margin: .25rem 0 1.1rem;
}
.dm-mark {
    width: 43px;
    height: 43px;
    border-radius: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 43px;
    background: #235bda;
    color: white;
    font-size: 15px;
    font-weight: 800;
    letter-spacing: -.7px;
}
.dm-sidebar-brand strong {
    display: block;
    color: var(--dm-ink);
    font-size: 17px;
    line-height: 1.3;
    letter-spacing: -.4px;
}
.dm-sidebar-brand small {
    display: block;
    color: var(--dm-muted);
    font-size: 12px;
}
.dm-hero {
    background: #142744;
    color: #ffffff;
    border: 1px solid #283e5a;
    border-radius: 18px;
    padding: 27px 30px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    flex-wrap: wrap;
    margin-bottom: .25rem;
}
.dm-hero h1 {
    padding: 0 !important;
    margin: 0 0 7px !important;
    line-height: 1.18;
    color: #ffffff !important;
    font-size: clamp(1.6rem, 3.4vw, 2.45rem);
    font-weight: 760;
    letter-spacing: -.9px;
}
.dm-hero p {
    margin: 0;
    color: #b8c8df;
    font-size: .96rem;
}
.dm-status {
    display: inline-flex;
    gap: 8px;
    align-items: center;
    white-space: nowrap;
    border: 1px solid #596a82;
    background: #223957;
    border-radius: 999px;
    color: #e2eaf6;
    padding: 8px 14px;
    font-size: .79rem;
    font-weight: 650;
}
.dm-status i {
    width: 8px;
    height: 8px;
    border-radius: 100%;
    background: #f1bd60;
}
.dm-status.connected {
    border-color: #346b62;
    background: #193f42;
    color: #baf2dc;
}
.dm-status.connected i { background:#54dcaa; }
[data-testid="stMetric"] {
    background: var(--dm-surface);
    border: 1px solid var(--dm-line);
    border-radius: 13px;
    padding: 15px 17px;
    min-height: 94px;
}
[data-testid="stMetricLabel"] p {
    font-size: .82rem;
    color: var(--dm-muted);
}
[data-testid="stMetricValue"] {
    font-size: clamp(1.25rem, 2.7vw, 1.8rem);
    color: var(--dm-ink);
    font-weight: 700;
}
[data-testid="stChatMessage"] {
    border: 1px solid var(--dm-line);
    background: #ffffff;
    border-radius: 15px;
    padding: 18px;
    margin-bottom: .55rem;
}
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    line-height: 1.65;
}
[data-testid="stExpander"] details {
    border: 1px solid var(--dm-line);
    border-radius: 10px;
    background: #ffffff;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 3px 0;
}
[data-testid="stButton"] button {
    border-radius: 9px;
    font-weight: 570;
}
[data-testid="stChatInput"] {
    border-radius: 13px;
}
.dm-section {
    margin: .55rem 0 -.25rem;
    color: var(--dm-ink);
    font-size: 1rem;
    font-weight: 700;
}
.dm-note {
    color: var(--dm-muted);
    font-size: .82rem;
    margin: 0 0 .45rem;
}
@media (max-width: 700px) {
    .block-container { padding-top: 3.8rem; }
    .dm-hero { padding: 20px 18px; gap: 13px; }
    [data-testid="stChatMessage"] { padding: 12px; }
    [data-testid="stMetric"] { padding: 11px 12px; }
}
</style>
""",
    unsafe_allow_html=True,
)


def setting(name, default=""):
    """Read server-side secrets only; never expose the token in the interface."""
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except (FileNotFoundError, st.errors.StreamlitSecretNotFoundError):
        return os.getenv(name, default)


API = str(setting("DOCUMIND_API_URL", "http://127.0.0.1:8000")).strip().rstrip("/")
KEY = str(setting("DOCUMIND_API_KEY", "") or "").strip()
MODES = {
    "dense": "Dense · Semantic",
    "bm25": "Keyword · BM25",
    "hybrid": "Hybrid · RRF",
}
MODE_SHORT = {"dense": "Semantic", "bm25": "BM25", "hybrid": "Hybrid RRF"}
SUPPORTED_FILES = ["pdf", "docx", "txt", "md", "csv"]

# Preserve existing workspace IDs / chat state on a normal Streamlit rerun.
defaults = {
    "messages": [],
    "documents": [],
    "health": None,
    "diagnostics": None,
    "connected": False,
    "docs_loaded": False,
    "notice": None,
    "dm_view": "Assistant",
    "dm_include_demo": True,
    "dm_selected": None,
    "dm_mode": "dense",
    "dm_top_k": 4,
}
if "workspace" not in st.session_state:
    st.session_state.workspace = secrets.token_hex(32)
for name, value in defaults.items():
    if name not in st.session_state:
        st.session_state[name] = value


def request(method, path, **kwargs):
    """Existing API contract: authenticated scope + JSON/multipart requests."""
    try:
        response = httpx.request(
            method,
            API + path,
            headers={
                "X-API-Key": KEY,
                "X-Workspace": st.session_state.workspace,
            },
            timeout=180,
            **kwargs,
        )
        if not response.is_success:
            if response.status_code in (401, 403):
                st.session_state.connected = False
                return None, (
                    "Backend authentication failed. Use the same "
                    "DOCUMIND_API_KEY in the frontend and backend, then restart."
                )
            if response.status_code == 429:
                return None, "Request limit reached. Wait briefly and try again."
            try:
                detail = response.json().get("detail")
            except (ValueError, AttributeError):
                detail = None
            if not isinstance(detail, str):
                detail = f"Request failed (HTTP {response.status_code})."
            return None, detail

        data = response.json()
        if not isinstance(data, dict):
            return None, "Unexpected API response."
        if path.startswith("/v1/"):
            st.session_state.connected = True
        return data, None
    except httpx.HTTPError:
        st.session_state.connected = False
        return None, (
            "Cannot reach the API. Check the server and endpoint; "
            "a cloud backend may be starting."
        )
    except (ValueError, TypeError):
        return None, "The API returned an invalid response."


def refresh_documents():
    data, error = request("GET", "/v1/documents")
    if error:
        st.session_state.docs_loaded = False
        return error
    st.session_state.documents = data.get("documents", [])
    st.session_state.docs_loaded = True
    return None


def connect():
    health, error = request("GET", "/health")
    if error:
        st.session_state.health = None
        st.session_state.diagnostics = None
        st.session_state.connected = False
        return error
    st.session_state.health = health
    return refresh_documents()


def set_notice(kind, message):
    st.session_state.notice = (kind, message)


def show_notice():
    notice = st.session_state.pop("notice", None)
    if notice:
        kind, message = notice
        if kind == "error":
            st.error(message)
        elif kind == "warning":
            st.warning(message)
        else:
            st.success(message)


def private_docs():
    return [
        d for d in st.session_state.documents
        if d.get("kind") == "private"
    ]


def last_result():
    for item in reversed(st.session_state.messages):
        if item.get("role") == "assistant" and item.get("result"):
            return item["result"]
    return None


def display_latency(ms):
    try:
        return f"{float(ms) / 1000:.2f} s"
    except (TypeError, ValueError):
        return "—"


def provider_name(name):
    return {
        "e5": "Multilingual E5",
        "hash": "Hash baseline",
        "qdrant": "Qdrant",
        "sqlite": "SQLite",
        "gemini": "Gemini",
        "extractive": "Extractive baseline",
    }.get(name, str(name or "—"))


def short_status(status):
    return {
        "generated": "Generated answer",
        "extractive": "Extractive answer",
        "insufficient_context": "Insufficient context",
        "invalid_citations": "Citation validation failed",
    }.get(status, str(status or "Response"))


def render_answer(result):
    status = result.get("status", "")
    if status == "insufficient_context":
        st.warning("No sufficient evidence was found for this request.")
    elif status == "invalid_citations":
        st.warning("The response did not pass source citation validation.")

    # No unsafe HTML for model outputs or remote document content.
    st.markdown(str(result.get("answer", "No answer returned.")))
    mode = MODE_SHORT.get(result.get("mode"), result.get("mode", "Retrieval"))
    st.caption(
        f"{short_status(status)} · {mode} · "
        f"{provider_name(result.get('embedding'))} / "
        f"{provider_name(result.get('vector_backend'))} · "
        f"{display_latency(result.get('latency_ms'))} backend response"
    )

    sources = result.get("sources") or []
    if sources:
        st.markdown(f"**Sources · {len(sources)} passages**")
        for source in sources:
            label = (
                f"[{source.get('reference', 'S')}] "
                f"{source.get('filename', 'Document')} — "
                f"{source.get('location', 'Excerpt')}"
            )
            with st.expander(label, expanded=False):
                score = source.get("score")
                score_text = (
                    f"{float(score):.4f}"
                    if isinstance(score, (int, float))
                    else "—"
                )
                st.caption(
                    f"{source.get('kind', 'document').capitalize()} document · "
                    f"Ranking score {score_text} (not a probability)"
                )
                st.text(str(source.get("text", "")))
    elif status not in ("insufficient_context", "invalid_citations"):
        st.caption("No source excerpts were returned.")


def ask_backend(question, mode, top_k, include_demo, selected, task="qa"):
    question = question.strip()
    if not question:
        return
    if len(question) > 2000:
        set_notice("error", "Questions must be no longer than 2,000 characters.")
        st.rerun()

    history = [
        str(item["text"]) for item in st.session_state.messages
        if item.get("role") == "user" and "text" in item
    ][-2:]
    st.session_state.messages.append({"role": "user", "text": question})

    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant evidence and preparing an answer…"):
            result, error = request(
                "POST",
                "/v1/ask",
                json={
                    "question": question,
                    "mode": mode,
                    "top_k": top_k,
                    "include_demo": include_demo,
                    "doc_id": selected,
                    "history": history,
                    "task": task,
                },
            )

        if error:
            st.session_state.messages.append(
                {"role": "assistant", "error": error}
            )
        else:
            st.session_state.messages.append(
                {"role": "assistant", "result": result}
            )
    st.rerun()


# -------- Workspace controls: stable across all three views --------
with st.sidebar:
    st.markdown(
        """
        <div class="dm-sidebar-brand">
          <div class="dm-mark">DM</div>
          <div><strong>DocuMind AI</strong><small>Document workspace · V2</small></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "Connect & refresh", type="primary", use_container_width=True,
        key="connect_backend"
    ):
        with st.spinner("Checking API access and document list…"):
            error = connect()
        if error:
            st.error(error)
        else:
            st.success("Authenticated. Document list loaded.")

    if st.session_state.connected:
        st.caption("● API connected")
    else:
        st.caption("○ API not verified")
    if not KEY:
        st.caption("No frontend API key is configured. Authentication may be required.")

    st.divider()
    view = st.radio(
        "Workspace",
        ["Assistant", "Documents", "System"],
        key="dm_view",
    )

    st.divider()
    st.markdown("**Retrieval settings**")
    include_demo = st.checkbox(
        "Include built-in knowledge base", key="dm_include_demo"
    )

    docs = st.session_state.documents
    available = [
        d for d in docs
        if include_demo or d.get("kind") == "private"
    ]
    labels = {None: "All available documents"}
    labels.update({
        d["doc_id"]: f"{d['filename']} ({d['kind']})"
        for d in available
        if "doc_id" in d and "filename" in d and "kind" in d
    })
    if st.session_state.dm_selected not in labels:
        st.session_state.dm_selected = None

    selected = st.selectbox(
        "Search scope",
        list(labels),
        format_func=labels.get,
        key="dm_selected",
    )
    mode = st.selectbox(
        "Retrieval method",
        list(MODES),
        format_func=MODES.get,
        key="dm_mode",
    )
    top_k = st.slider("Top-K passages", 1, 8, key="dm_top_k")
    st.caption("Semantic retrieval is recommended for the demo benchmark.")

    st.divider()
    if st.button(
        "Clear conversation", use_container_width=True,
        disabled=not st.session_state.messages, key="clear_chat"
    ):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "English / বাংলা · PDF, DOCX, TXT, MD, CSV"
    )


# -------- Main header and honest, live measurements --------
is_connected = st.session_state.connected
status_text = "API connected" if is_connected else "API not verified"
status_class = " connected" if is_connected else ""
titles = {
    "Assistant": ("Document intelligence, with evidence", "Ask questions in English or বাংলা and inspect the original sources."),
    "Documents": ("Knowledge library", "Index authorized files and control your private document workspace."),
    "System": ("System diagnostics", "Verify the API, embedding provider and configured vector index."),
}
heading, subtitle = titles[view]
st.markdown(
    f"""
    <header class="dm-hero">
      <div>
        <h1>{html.escape(heading)}</h1>
        <p>{html.escape(subtitle)}</p>
      </div>
      <span class="dm-status{status_class}"><i></i>{html.escape(status_text)}</span>
    </header>
    """,
    unsafe_allow_html=True,
)

show_notice()
health = st.session_state.health or {}
latest = last_result()
doc_count = len(st.session_state.documents) if st.session_state.docs_loaded else "—"
private_count = len(private_docs()) if st.session_state.docs_loaded else "—"
latest_sources = len(latest.get("sources") or []) if latest else "—"
cols = st.columns(4)
cols[0].metric("Indexed documents", doc_count)
cols[1].metric("Private uploads", private_count)
cols[2].metric("Latest sources", latest_sources)
cols[3].metric(
    "Last backend response",
    display_latency(latest.get("latency_ms")) if latest else "—",
)


# -------- Assistant --------
if view == "Assistant":
    st.subheader("Ask your knowledge base")

    if not st.session_state.connected:
        st.info(
            "Use Connect & refresh to verify access and browse documents. "
            "You can also send a question directly."
        )

    suggested_question = None
    if not st.session_state.messages:
        if include_demo:
            st.caption("Start with a question about the built-in sample policies.")
            examples = [
                ("Annual leave policy", "How many paid annual leave days do permanent employees receive?"),
                ("Security incident response", "What is the initial response target for an urgent outage?"),
                ("বাংলায় ছুটির নীতি", "কর্মীদের বার্ষিক ছুটি কত দিন?"),
                ("Expense reimbursement", "How long does domestic expense reimbursement take?"),
            ]
            example_cols = st.columns(2)
            for i, (label, question) in enumerate(examples):
                with example_cols[i % 2]:
                    if st.button(
                        label, use_container_width=True,
                        key=f"example_{i}"
                    ):
                        suggested_question = question
        elif not private_docs():
            st.info("Open Documents to index a file, then ask about its contents.")

    for item in st.session_state.messages:
        if item.get("role") == "user":
            with st.chat_message("user"):
                st.text(str(item.get("text", "")))
        else:
            with st.chat_message("assistant"):
                if item.get("error"):
                    st.error(item["error"])
                elif item.get("result"):
                    render_answer(item["result"])

    summary = st.button(
        "Summarize selected document excerpts",
        disabled=selected is None,
        key="summarize",
    )
    prompt = st.chat_input(
        "Ask a question in English or বাংলা…",
        max_chars=2000,
        key="dm_chat_input",
    )
    if summary:
        ask_backend(
            "Summarize these document excerpts.",
            mode, top_k, include_demo, selected, task="summary"
        )
    elif suggested_question or prompt:
        ask_backend(
            suggested_question or prompt,
            mode, top_k, include_demo, selected
        )


# -------- Document management --------
elif view == "Documents":
    st.subheader("Upload & index")
    st.caption(
        "Use fictional or authorized non-confidential files. Remote mode sends "
        "document content to Qdrant/Gemini. Delete private uploads before ending the session."
    )
    files = st.file_uploader(
        "Choose documents",
        type=SUPPORTED_FILES,
        accept_multiple_files=True,
        help="PDF, DOCX, TXT, Markdown or CSV. Maximum 8 MB per file.",
        key="dm_upload",
    )

    if st.button(
        "Index selected files",
        type="primary",
        disabled=not files,
        use_container_width=True,
        key="index_files",
    ):
        indexed = []
        failures = []
        with st.spinner("Extracting document text, creating embeddings and indexing…"):
            for uploaded in files:
                if uploaded.size > 8 * 1024 * 1024:
                    failures.append(f"{uploaded.name}: exceeds 8 MiB.")
                    continue
                data, error = request(
                    "POST",
                    "/v1/documents",
                    files={
                        "file": (
                            uploaded.name,
                            uploaded.getvalue(),
                            uploaded.type or "application/octet-stream",
                        )
                    },
                )
                if error:
                    failures.append(f"{uploaded.name}: {error}")
                else:
                    indexed.append(
                        f"{data.get('filename', uploaded.name)}: "
                        f"{data.get('new_chunks', 0)} new passages"
                    )
            refresh_error = refresh_documents()
            if refresh_error:
                failures.append(f"Document list: {refresh_error}")

        report = "; ".join(indexed + failures)
        set_notice("warning" if failures else "success", report or "No files indexed.")
        st.rerun()

    st.divider()
    title_col, refresh_col = st.columns([3, 1])
    title_col.subheader("Indexed documents")
    with refresh_col:
        if st.button("Refresh list", use_container_width=True, key="refresh_docs"):
            with st.spinner("Loading the workspace inventory…"):
                error = refresh_documents()
            set_notice("error" if error else "success", error or "Document list refreshed.")
            st.rerun()

    filter_col, search_col = st.columns([1, 2])
    with filter_col:
        library_filter = st.selectbox(
            "Document type", ["All", "Built-in", "Private"],
            key="library_filter"
        )
    with search_col:
        search_text = st.text_input(
            "Find a document", placeholder="Search filename…", key="library_search"
        ).strip().casefold()

    visible = []
    for doc in st.session_state.documents:
        kind = doc.get("kind")
        if library_filter == "Built-in" and kind != "demo":
            continue
        if library_filter == "Private" and kind != "private":
            continue
        if search_text and search_text not in str(doc.get("filename", "")).casefold():
            continue
        visible.append({
            "Filename": doc.get("filename", "—"),
            "Collection": "Private" if kind == "private" else "Built-in",
            "Passages": doc.get("chunks", 0),
        })

    if not st.session_state.docs_loaded:
        st.info("Connect or refresh to load your document list.")
    elif not visible:
        st.info("No documents match this view.")
    else:
        st.dataframe(
            visible, hide_index=True, use_container_width=True
        )

    st.divider()
    with st.expander("Manage private uploads", expanded=False):
        private = private_docs()
        if not private:
            st.caption("No private files in the current document list.")
        else:
            private_labels = {d["doc_id"]: d["filename"] for d in private}
            targets = list(private_labels)
            if st.session_state.get("dm_delete_doc") not in targets:
                st.session_state.dm_delete_doc = targets[0]
            target = st.selectbox(
                "Private document",
                targets,
                format_func=private_labels.get,
                key="dm_delete_doc",
            )
            if st.session_state.pop("dm_reset_delete_confirm", False):
                st.session_state.dm_confirm_delete = False
            confirm = st.checkbox(
                "I confirm deletion of private files. This also clears the conversation.",
                key="dm_confirm_delete",
            )
            left, right = st.columns(2)
            with left:
                delete_selected = st.button(
                    "Delete selected file",
                    disabled=not confirm,
                    use_container_width=True,
                    key="delete_one",
                )
            with right:
                delete_all = st.button(
                    "Delete all private files",
                    disabled=not confirm,
                    use_container_width=True,
                    key="delete_all",
                )

            if delete_selected or delete_all:
                path = "/v1/documents" if delete_all else f"/v1/documents/{target}"
                with st.spinner("Deleting private content…"):
                    _, error = request("DELETE", path)
                    if not error:
                        # Do not retain deleted-document excerpts in local chat.
                        st.session_state.messages = []
                        st.session_state.dm_reset_delete_confirm = True
                        error = refresh_documents()
                set_notice("error" if error else "success", error or "Private content deleted.")
                st.rerun()


# -------- System diagnostics --------
else:
    st.subheader("Backend status")
    st.caption("Authenticated diagnostics check the embedding model and vector index; they do not generate an LLM answer.")

    if st.button("Run backend diagnostics", key="run_diagnostics", type="primary"):
        with st.spinner("Checking model and configured vector index…"):
            current_health, health_error = request("GET", "/health")
            if health_error:
                st.error(health_error)
            else:
                st.session_state.health = current_health
                diagnostic, error = request("GET", "/v1/diagnostics")
                if error:
                    st.session_state.diagnostics = None
                    st.error(error)
                else:
                    st.session_state.diagnostics = diagnostic
                    st.success("Authenticated embedding and index diagnostic passed.")

    health = st.session_state.health or {}
    diagnostic = st.session_state.diagnostics
    if health:
        st.caption("Current backend configuration")
        a, b, c = st.columns(3)
        a.metric("Embedding", provider_name(health.get("embedding")))
        b.metric("Vector backend", provider_name(health.get("vector_backend")))
        c.metric("Generation", provider_name(health.get("generation")))
        a, b, c = st.columns(3)
        a.metric("Dimensions", health.get("dimension", "—"))
        b.metric("Demo documents", health.get("demo_docs", "—"))
        c.metric("Demo passages", health.get("demo_chunks", "—"))
        st.caption(str(health.get("note", "Health is a liveness check.")))
    else:
        st.info("Run diagnostics to load the backend configuration.")

    if diagnostic:
        st.divider()
        st.markdown("**Latest authenticated diagnostic**")
        a, b = st.columns(2)
        a.metric("Verified dimension", diagnostic.get("dimension", "—"))
        b.metric("Verified demo points", diagnostic.get("demo_points", "—"))
        st.caption(str(diagnostic.get("note", "")))

    if latest:
        st.divider()
        st.markdown("**Latest answer result**")
        st.caption(
            f"{short_status(latest.get('status'))} · "
            f"{provider_name(latest.get('generation'))} · "
            f"{display_latency(latest.get('latency_ms'))}"
        )
