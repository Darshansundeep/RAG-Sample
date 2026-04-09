import logging
import os
import sys
import streamlit as st

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 50
MAX_PROMPT_LENGTH = 4000

sys.path.insert(0, os.path.dirname(__file__))

from src.config import (
    AppConfig,
    LLMSettings,
    EmbeddingSettings,
    RAGSettings,
    load_settings,
    save_settings,
    UPLOAD_DIR,
)
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStore
from src.rag_engine import RAGEngine
from src.embedding_manager import get_default_models, validate_embedding_model
from src.llm_manager import validate_llm

PRESET_ENDPOINTS = {
    "OpenAI": "https://api.openai.com/v1",
    "Ollama (local)": "http://localhost:11434/v1",
    "LM Studio (local)": "http://localhost:1234/v1",
    "Azure OpenAI": "https://YOUR_RESOURCE.openai.azure.com/openai/deployments/YOUR_DEPLOYMENT",
    "Groq": "https://api.groq.com/openai/v1",
    "Together AI": "https://api.together.xyz/v1",
    "Custom": "",
}


def init_session_state():
    defaults = {
        "config": None,
        "vector_store": None,
        "rag_engine": None,
        "doc_processor": None,
        "chat_history": [],
        "initialized": False,
        "confirm_clear_all": False,
        "confirm_clear_chat": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def init_backend():
    config = load_settings()
    st.session_state.config = config

    doc_processor = DocumentProcessor(
        chunk_size=config.rag.chunk_size,
        chunk_overlap=config.rag.chunk_overlap,
    )
    st.session_state.doc_processor = doc_processor

    vector_store = VectorStore()
    try:
        vector_store.initialize(
            embedding_provider=config.embedding.provider,
            embedding_model=config.embedding.model_name,
            embedding_api_key=config.embedding.api_key,
            embedding_endpoint=config.embedding.endpoint,
        )
    except Exception as e:
        logger.warning("Could not initialize embedding model on startup: %s", e)
    st.session_state.vector_store = vector_store

    rag_engine = RAGEngine(vector_store)
    if config.llm.api_key:
        rag_engine.configure_llm(
            api_key=config.llm.api_key,
            model_endpoint=config.llm.model_endpoint,
            model_name=config.llm.model_name,
            temperature=config.llm.temperature,
            max_tokens=config.llm.max_tokens,
        )
    st.session_state.rag_engine = rag_engine
    st.session_state.initialized = True


def reinit_vector_store(provider, model, api_key, endpoint):
    vs = st.session_state.vector_store
    try:
        _, model_changed = vs.initialize(provider, model, api_key, endpoint)
        if model_changed:
            st.session_state.chat_history = []
            st.warning(
                "Embedding model changed. All previously indexed documents "
                "have been cleared. Please re-upload your documents."
            )
    except Exception as e:
        st.error(f"Error initializing embeddings: {e}")


def get_setup_status():
    config = st.session_state.config
    vs = st.session_state.vector_store
    llm_ready = bool(config.llm.api_key)
    emb_ready = vs._langchain_embeddings is not None
    docs_ready = vs.get_document_count() > 0
    all_ready = llm_ready and emb_ready and docs_ready
    return llm_ready, emb_ready, docs_ready, all_ready


def get_icon(score: float) -> str:
    if score >= 0.8:
        return "🟢"
    elif score >= 0.6:
        return "🟡"
    else:
        return "🟠"


def render_status_bar():
    llm_ready, emb_ready, docs_ready, all_ready = get_setup_status()

    if all_ready:
        st.success("All systems ready. Ask questions about your documents!")
        return

    steps = []
    if not llm_ready:
        steps.append("**1. Configure LLM** — Set your API key in the sidebar")
    if not emb_ready:
        steps.append(
            "**2. Set up Embeddings** — Configure embedding model in the sidebar"
        )
    if not docs_ready:
        steps.append(
            "**3. Upload Documents** — Go to the Documents tab to upload files"
        )

    with st.container(border=True):
        st.markdown("### Getting Started")
        for step in steps:
            st.markdown(f" {step}")
        remaining = sum([not llm_ready, not emb_ready, not docs_ready])
        progress_val = (3 - remaining) / 3
        st.progress(progress_val, text=f"Setup: {3 - remaining}/3 complete")


def render_sidebar():
    with st.sidebar:
        st.title("⚙️ Settings")

        config = st.session_state.config

        llm_ready, emb_ready, docs_ready, all_ready = get_setup_status()

        status_cols = st.columns(3)
        status_cols[0].metric(
            "LLM",
            "Ready" if llm_ready else "Not Set",
            delta=None if llm_ready else "Needs API key",
            delta_color="off" if llm_ready else "inverse",
        )
        status_cols[1].metric(
            "Embeddings",
            "Ready" if emb_ready else "Not Set",
            delta=None if emb_ready else "Needs config",
            delta_color="off" if emb_ready else "inverse",
        )
        status_cols[2].metric(
            "Docs",
            str(st.session_state.vector_store.get_document_count()),
            delta="indexed chunks",
            delta_color="off",
        )

        if st.session_state.vector_store._current_emb_model:
            st.caption(
                f"Embedding model: `{st.session_state.vector_store._current_emb_provider}"
                f"/{st.session_state.vector_store._current_emb_model}`"
            )

        # --- LLM Settings ---
        with st.expander("🤖 LLM Settings", expanded=not llm_ready):
            preset = st.selectbox(
                "Quick Setup",
                options=list(PRESET_ENDPOINTS.keys()),
                index=0,
                help="Select a provider to auto-fill the endpoint URL",
                key="llm_preset",
            )
            preset_url = PRESET_ENDPOINTS.get(preset, "")

            current_endpoint = config.llm.model_endpoint
            default_endpoint = preset_url if preset_url else current_endpoint

            api_key = st.text_input(
                "API Key",
                value=config.llm.api_key,
                type="password",
                help="Your OpenAI-compatible API key",
                key="llm_api_key",
            )
            model_endpoint = st.text_input(
                "Model Endpoint (Base URL)",
                value=default_endpoint,
                help="The base URL for your LLM API",
                key="llm_endpoint",
            )
            model_name = st.text_input(
                "Model Name",
                value=config.llm.model_name,
                help="e.g. gpt-4, gpt-3.5-turbo, llama3, mistral, mixtral",
                key="llm_model_name",
            )

            with st.expander("Advanced Options"):
                temperature = st.slider(
                    "Temperature",
                    min_value=0.0,
                    max_value=2.0,
                    value=config.llm.temperature,
                    step=0.1,
                    help="Lower = more deterministic, Higher = more creative",
                    key="llm_temperature",
                )
                max_tokens = st.number_input(
                    "Max Tokens",
                    min_value=100,
                    max_value=32000,
                    value=config.llm.max_tokens,
                    step=100,
                    help="Maximum length of the response",
                    key="llm_max_tokens",
                )

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button("🔗 Test", use_container_width=True, key="test_llm_btn"):
                    with st.spinner("Testing LLM connection..."):
                        result = validate_llm(api_key, model_endpoint, model_name)
                        if result["valid"]:
                            st.success(f"Connected!")
                        else:
                            st.error(f"Failed: {result['error'][:150]}")
            with btn_col2:
                if st.button(
                    "💾 Save",
                    use_container_width=True,
                    key="save_llm_btn",
                    type="primary",
                ):
                    config.llm = LLMSettings(
                        api_key=api_key,
                        model_endpoint=model_endpoint,
                        model_name=model_name,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    save_settings(config)
                    if api_key:
                        st.session_state.rag_engine.configure_llm(
                            api_key=api_key,
                            model_endpoint=model_endpoint,
                            model_name=model_name,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    st.success("LLM settings saved!")
                    st.rerun()

        # --- Embedding Settings ---
        with st.expander("📐 Embedding Settings", expanded=not emb_ready):
            emb_provider = st.selectbox(
                "Embedding Provider",
                options=["huggingface", "openai", "custom"],
                index=["huggingface", "openai", "custom"].index(
                    config.embedding.provider
                    if config.embedding.provider in ["huggingface", "openai", "custom"]
                    else "huggingface"
                ),
                help="HuggingFace runs locally (free). OpenAI requires an API key. Custom uses any OpenAI-compatible endpoint.",
                key="emb_provider",
            )

            if emb_provider == "huggingface":
                st.info(
                    "HuggingFace models run locally and are free. First download may take a minute."
                )
            elif emb_provider == "openai":
                st.warning("OpenAI embeddings require an API key and will incur costs.")
            elif emb_provider == "custom":
                st.info(
                    "Use any OpenAI-compatible embedding API (e.g., Azure, Ollama, vLLM, NIM, Jina, Cohere). "
                    "Provide the endpoint URL, model name, and API key."
                )

            default_models = get_default_models(emb_provider)
            current_model = config.embedding.model_name

            if default_models:
                model_options = list(set(default_models + [current_model]))
                if current_model in default_models:
                    model_options = default_models
                elif current_model:
                    model_options = [current_model] + default_models

                selected_model_idx = 0
                if current_model in model_options:
                    selected_model_idx = model_options.index(current_model)

                emb_model = st.selectbox(
                    "Embedding Model",
                    options=model_options,
                    index=selected_model_idx,
                    key="emb_model_select",
                )
                custom_model = st.text_input(
                    "Or enter custom model name",
                    value="",
                    placeholder=f"Leave empty to use: {emb_model}",
                    key="emb_custom_model",
                )
                final_model = custom_model if custom_model else emb_model
            else:
                final_model = st.text_input(
                    "Model Name",
                    value=current_model,
                    placeholder="e.g., BAAI/bge-small-en-v1.5, nomic-embed-text",
                    key="emb_custom_only",
                )

            emb_endpoint = ""
            if emb_provider == "custom":
                emb_endpoint = st.text_input(
                    "Embedding Endpoint (Base URL)",
                    value=config.embedding.endpoint,
                    placeholder="e.g., http://localhost:11434/v1, https://api.jina.ai/v1",
                    help="The base URL of your custom embedding API (OpenAI-compatible)",
                    key="emb_endpoint",
                )

            emb_api_key = st.text_input(
                "Embedding API Key",
                value=config.embedding.api_key,
                type="password",
                help="API key for the embedding service (not needed for local/HuggingFace)",
                key="emb_api_key",
            )

            emb_btn1, emb_btn2 = st.columns(2)
            with emb_btn1:
                if st.button("🔗 Test", use_container_width=True, key="test_emb_btn"):
                    with st.spinner(
                        "Testing embedding model (may download on first use)..."
                    ):
                        result = validate_embedding_model(
                            emb_provider, final_model, emb_api_key, emb_endpoint
                        )
                        if result["valid"]:
                            st.success(f"Valid! Dimension: {result['dimension']}")
                        else:
                            st.error(f"Failed: {result['error'][:200]}")
            with emb_btn2:
                if st.button(
                    "💾 Save",
                    use_container_width=True,
                    key="save_emb_btn",
                    type="primary",
                ):
                    if not final_model:
                        st.error("Please enter a model name.")
                    else:
                        config.embedding = EmbeddingSettings(
                            provider=emb_provider,
                            model_name=final_model,
                            api_key=emb_api_key,
                            endpoint=emb_endpoint,
                        )
                        save_settings(config)
                        reinit_vector_store(
                            emb_provider, final_model, emb_api_key, emb_endpoint
                        )
                        st.rerun()

        # --- RAG Settings ---
        with st.expander("🔧 RAG Settings", expanded=False):
            st.caption("These settings control how documents are split and searched.")

            chunk_size = st.number_input(
                "Chunk Size",
                min_value=100,
                max_value=10000,
                value=config.rag.chunk_size,
                step=100,
                help="Larger = more context per chunk, Smaller = more precise retrieval",
                key="rag_chunk_size",
            )
            chunk_overlap = st.number_input(
                "Chunk Overlap",
                min_value=0,
                max_value=chunk_size // 2,
                value=config.rag.chunk_overlap,
                step=50,
                help="Overlap between chunks to avoid losing context at boundaries",
                key="rag_chunk_overlap",
            )
            top_k = st.number_input(
                "Top K Results",
                min_value=1,
                max_value=20,
                value=config.rag.top_k,
                help="How many document chunks to retrieve for each question",
                key="rag_top_k",
            )
            score_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.0,
                max_value=1.0,
                value=config.rag.score_threshold,
                step=0.05,
                help="Minimum relevance score. Lower = more results but less relevant.",
                key="rag_score_threshold",
            )

            if st.button(
                "💾 Save RAG Settings", use_container_width=True, key="save_rag_btn"
            ):
                config.rag = RAGSettings(
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    top_k=top_k,
                    score_threshold=score_threshold,
                )
                save_settings(config)
                st.session_state.doc_processor.update_settings(
                    chunk_size, chunk_overlap
                )
                st.success("RAG settings saved!")
                st.rerun()

        st.divider()
        if st.button("🗑️ Clear All Data", use_container_width=True, type="secondary"):
            st.session_state.confirm_clear_all = True
            st.rerun()


def render_clear_all_confirmation():
    if st.session_state.get("confirm_clear_all"):
        with st.container(border=True):
            st.warning(
                "This will permanently delete all uploaded documents, indexed data, and chat history."
            )
            col1, col2 = st.columns(2)
            with col1:
                if st.button(
                    "Yes, delete everything",
                    type="primary",
                    use_container_width=True,
                    key="confirm_clear_yes",
                ):
                    st.session_state.vector_store.clear_all()
                    st.session_state.chat_history = []
                    for f in os.listdir(UPLOAD_DIR):
                        fp = os.path.join(UPLOAD_DIR, f)
                        if os.path.isfile(fp):
                            try:
                                os.remove(fp)
                            except OSError as e:
                                logger.warning("Could not delete file %s: %s", fp, e)
                                st.warning(f"Could not delete {f}: {e}")
                    st.session_state.confirm_clear_all = False
                    st.success("All data cleared!")
                    st.rerun()
            with col2:
                if st.button(
                    "Cancel", use_container_width=True, key="confirm_clear_no"
                ):
                    st.session_state.confirm_clear_all = False
                    st.rerun()


def render_upload_tab():
    vector_store = st.session_state.vector_store
    doc_processor = st.session_state.doc_processor

    doc_list = vector_store.get_document_list()
    total_chunks = vector_store.get_document_count()

    if not doc_list:
        st.subheader("📤 Upload Documents")
        st.markdown(
            "Upload PDF, DOCX, TXT, or CSV files. "
            "Documents will be split into chunks and indexed for semantic search."
        )
    else:
        col_info, col_upload = st.columns([1, 1])
        with col_info:
            render_document_library()
        with col_upload:
            st.subheader("📤 Upload More")
            render_uploader(doc_processor, vector_store)
        return

    render_uploader(doc_processor, vector_store)

    st.divider()
    render_document_library()


def render_uploader(doc_processor, vector_store):
    uploaded_files = st.file_uploader(
        "Choose documents",
        type=["pdf", "docx", "doc", "txt", "csv"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, DOC, TXT, CSV",
        label_visibility="collapsed",
    )

    if uploaded_files:
        file_names = [f.name for f in uploaded_files]
        file_sizes = [f"{f.size / 1024:.1f} KB" for f in uploaded_files]

        with st.expander(f"Selected {len(uploaded_files)} file(s)", expanded=True):
            for name, size in zip(file_names, file_sizes):
                ext = os.path.splitext(name)[1].lower()
                icon_map = {
                    ".pdf": "📕",
                    ".docx": "📘",
                    ".doc": "📘",
                    ".txt": "📄",
                    ".csv": "📊",
                }
                icon = icon_map.get(ext, "📄")
                st.text(f"  {icon} {name} ({size})")

        if st.button(
            "⬆️ Process & Index Documents", type="primary", use_container_width=True
        ):
            oversized = [f for f in uploaded_files if f.size > MAX_FILE_SIZE_MB * 1024 * 1024]
            for f in oversized:
                st.error(
                    f"{f.name} exceeds the {MAX_FILE_SIZE_MB}MB limit "
                    f"({f.size / 1024 / 1024:.1f}MB). Skipping."
                )
            uploaded_files = [f for f in uploaded_files if f not in oversized]
            if not uploaded_files:
                st.warning("No valid files to process.")
                return

            saved_paths = []
            for uploaded_file in uploaded_files:
                safe_name = os.path.basename(uploaded_file.name)
                save_path = os.path.join(UPLOAD_DIR, safe_name)
                with open(save_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                saved_paths.append(save_path)

            progress = st.progress(0, text="Starting...")
            total_chunks = 0
            errors = []

            for i, fp in enumerate(saved_paths):
                fname = os.path.basename(fp)
                try:
                    progress.progress(
                        (i) / len(saved_paths),
                        text=f"Reading: {fname}...",
                    )
                    chunks = doc_processor.process_document(fp)
                    progress.progress(
                        (i + 0.5) / len(saved_paths),
                        text=f"Indexing: {fname} ({len(chunks)} chunks)...",
                    )
                    vector_store.add_chunks(chunks)
                    total_chunks += len(chunks)
                except Exception as e:
                    errors.append(f"{fname}: {str(e)}")

            progress.progress(1.0, text="Done!")
            progress.empty()

            if total_chunks > 0:
                st.success(
                    f"Indexed **{total_chunks} chunks** from "
                    f"**{len(saved_paths) - len(errors)} file(s)** successfully!"
                )
            if errors:
                for err in errors:
                    st.error(f"Error: {err}")
            if total_chunks == 0 and not errors:
                st.warning("No content found in the uploaded files.")


def render_document_library():
    vector_store = st.session_state.vector_store

    doc_list = vector_store.get_document_list()
    total_chunks = vector_store.get_document_count()

    st.subheader("📚 Document Library")

    col1, col2 = st.columns(2)
    col1.metric("Documents", len(doc_list))
    col2.metric("Indexed Chunks", total_chunks)

    if doc_list:
        for doc_name in doc_list:
            with st.container(border=True):
                col_name, col_del = st.columns([5, 1])
                with col_name:
                    ext = os.path.splitext(doc_name)[1].lower()
                    icon_map = {
                        ".pdf": "📕",
                        ".docx": "📘",
                        ".doc": "📘",
                        ".txt": "📄",
                        ".csv": "📊",
                    }
                    icon = icon_map.get(ext, "📄")
                    st.markdown(f"**{icon} {doc_name}**")

                    fp = os.path.join(UPLOAD_DIR, doc_name)
                    if os.path.exists(fp):
                        fsize = os.path.getsize(fp)
                        if fsize > 1024 * 1024:
                            size_str = f"{fsize / (1024 * 1024):.1f} MB"
                        else:
                            size_str = f"{fsize / 1024:.1f} KB"
                        st.caption(f"Size: {size_str}")

                with col_del:
                    if st.button(
                        "Delete",
                        key=f"del_{doc_name}",
                        help=f"Delete {doc_name}",
                        type="secondary",
                    ):
                        deleted = vector_store.delete_document(doc_name)
                        fp = os.path.join(UPLOAD_DIR, doc_name)
                        if os.path.exists(fp):
                            os.remove(fp)
                        st.success(f"Deleted {doc_name} ({deleted} chunks removed)")
                        st.rerun()
    else:
        st.info("No documents indexed yet. Upload documents to get started.")


def render_example_questions():
    examples = [
        "What are the main topics covered in the documents?",
        "Summarize the key findings.",
        "What are the recommendations mentioned?",
    ]
    st.caption("Try asking:")
    cols = st.columns(len(examples))
    for i, example in enumerate(examples):
        if cols[i].button(example, key=f"example_{i}"):
            return example
    return None


def render_chat_tab():
    st.subheader("💬 Chat with Your Documents")

    config = st.session_state.config
    llm_ready, emb_ready, docs_ready, all_ready = get_setup_status()

    if not all_ready:
        missing = []
        if not llm_ready:
            missing.append("LLM API key")
        if not emb_ready:
            missing.append("Embedding model")
        if not docs_ready:
            missing.append("uploaded documents")
        st.warning(
            f"Setup incomplete. Missing: {', '.join(missing)}. Configure in the sidebar and upload documents."
        )
        return

    # Clear chat button at top
    col_header, col_clear = st.columns([5, 1])
    with col_clear:
        if st.button("🗑️ New Chat", type="secondary", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    # Chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=False)
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander(
                    f"📎 Source References ({len(msg['sources'])} sources)"
                ):
                    for src in msg["sources"]:
                        score_icon = get_icon(src["score"])
                        score_pct = int(src["score"] * 100)
                        st.markdown(
                            f"{score_icon} **{src['document']}**  \n"
                            f"Section: *{src['section']}*  \n"
                            f"Relevance: `{score_pct}%`"
                        )

    # Example questions when chat is empty
    if not st.session_state.chat_history:
        example = render_example_questions()
        if example:
            st.session_state.chat_history.append({"role": "user", "content": example})
            _process_chat_message(example, config)
            st.rerun()

    # Input
    if prompt := st.chat_input(f"Ask a question about your documents... (max {MAX_PROMPT_LENGTH} chars)"):
        if len(prompt) > MAX_PROMPT_LENGTH:
            st.warning(f"Query truncated to {MAX_PROMPT_LENGTH} characters.")
            prompt = prompt[:MAX_PROMPT_LENGTH]
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        _process_chat_message(prompt, config)


def _process_chat_message(prompt, config):
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                rag_engine = st.session_state.rag_engine
                result = rag_engine.query(
                    question=prompt,
                    top_k=config.rag.top_k,
                    score_threshold=config.rag.score_threshold,
                )

                st.markdown(result.answer)

                if result.sources:
                    with st.expander(
                        f"📎 Source References ({len(result.sources)} sources)"
                    ):
                        for src in result.sources:
                            score_icon = get_icon(src["score"])
                            score_pct = int(src["score"] * 100)
                            st.markdown(
                                f"{score_icon} **{src['document']}**  \n"
                                f"Section: *{src['section']}*  \n"
                                f"Relevance: `{score_pct}%`"
                            )

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": result.answer,
                        "sources": result.sources,
                    }
                )
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append(
                    {"role": "assistant", "content": error_msg}
                )


def main():
    st.set_page_config(
        page_title="RAG Document Assistant",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    if not st.session_state.initialized:
        init_backend()

    render_sidebar()
    render_clear_all_confirmation()

    st.title("📄 RAG Document Assistant")
    st.caption(
        "Upload documents and ask questions — answers include source references."
    )

    render_status_bar()

    tab1, tab2 = st.tabs(["Documents", "Chat"])

    with tab1:
        render_upload_tab()

    with tab2:
        render_chat_tab()


if __name__ == "__main__":
    main()
