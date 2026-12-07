"""Streamlit interface for the PDF question-answering app."""

from __future__ import annotations

import hashlib
import os
from time import perf_counter

import streamlit as st
from dotenv import load_dotenv

from rag import build_vector_store, retrieve_sources, stream_answer


load_dotenv()

st.set_page_config(
    page_title="Document Q&A",
    page_icon="📚",
    layout="wide",
)


def get_secret(name: str) -> str | None:
    """Read a credential from Streamlit secrets or the environment."""
    try:
        secret_key = st.secrets.get(name)
    except Exception:
        secret_key = None
    value = secret_key or os.getenv(name)
    if not value or value.lower().startswith("your_"):
        return None
    return value


def uploaded_files_fingerprint(files) -> str:
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode("utf-8"))
        digest.update(file.getvalue())
    return digest.hexdigest()


if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "indexed_fingerprint" not in st.session_state:
    st.session_state.indexed_fingerprint = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


with st.sidebar:
    st.title("📚 Document Q&A")
    st.caption("Ask questions about the content of your PDF files.")

    provider = st.selectbox("Chat provider", ["Gemini", "Groq"])
    gemini_api_key = get_secret("GEMINI_API_KEY")
    if not gemini_api_key:
        gemini_api_key = st.text_input(
            "Gemini API key (for embeddings)",
            type="password",
            help="Required for PDF embeddings. It also powers chat when Gemini is selected.",
        )

    groq_api_key = None
    if provider == "Groq":
        groq_api_key = get_secret("GROQ_API_KEY")
        if not groq_api_key:
            groq_api_key = st.text_input("Groq API key", type="password")
        model_name = st.text_input("Groq chat model", value="openai/gpt-oss-120b")
    else:
        model_name = st.text_input("Gemini chat model", value="gemini-3.8-flash")
    chunk_size = st.slider("Chunk size", min_value=300, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider(
        "Chunk overlap",
        min_value=0,
        max_value=min(500, chunk_size // 2),
        value=min(150, chunk_size // 4),
        step=25,
    )
    top_k = st.slider("Passages to retrieve", min_value=1, max_value=8, value=4)

    pdfs = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Files are processed in memory for this session and are not saved by the app.",
    )
    current_fingerprint = uploaded_files_fingerprint(pdfs) if pdfs else None

    if st.button("Process documents", type="primary", use_container_width=True):
        if not gemini_api_key:
            st.error("Add a Gemini API key to create the PDF embeddings.")
        elif not pdfs:
            st.error("Upload at least one PDF first.")
        else:
            try:
                with st.spinner("Reading PDFs and building the search index…"):
                    st.session_state.vector_store = build_vector_store(
                        pdfs,
                        gemini_api_key=gemini_api_key,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                st.session_state.indexed_fingerprint = current_fingerprint
                st.session_state.indexed_files = [file.name for file in pdfs]
                st.session_state.messages = []
                st.success(f"Indexed {len(pdfs)} PDF file(s).")
            except Exception as exc:
                st.session_state.vector_store = None
                st.session_state.indexed_fingerprint = None
                st.error(f"Could not process the PDFs: {exc}")

    if st.session_state.vector_store:
        if current_fingerprint != st.session_state.indexed_fingerprint:
            st.warning("The uploaded files changed. Process documents again to update the index.")
        else:
            st.success("Ready to answer questions")
        st.caption("Indexed: " + ", ".join(st.session_state.indexed_files))

    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []


st.title("Ask your documents")
st.write("Upload one or more PDFs in the sidebar, process them, then ask a question.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("View source passages"):
                for source in message["sources"]:
                    st.markdown(f"**{source['label']}** · {source['file']} · page {source['page']}")
                    st.caption(source["text"])
        if message.get("elapsed_seconds") is not None:
            st.caption(f"Answered in {message['elapsed_seconds']:.2f} seconds")

question = st.chat_input("Ask a question about your PDFs")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if not st.session_state.vector_store:
        with st.chat_message("assistant"):
            st.info("Upload and process at least one PDF before asking a question.")
    elif current_fingerprint != st.session_state.indexed_fingerprint:
        with st.chat_message("assistant"):
            st.info("Your uploaded files changed. Process documents again before asking about them.")
    elif not gemini_api_key:
        with st.chat_message("assistant"):
            st.error("Add a Gemini API key in the sidebar for PDF embeddings.")
    elif provider == "Groq" and not groq_api_key:
        with st.chat_message("assistant"):
            st.error("Add a Groq API key in the sidebar to generate an answer.")
    else:
        with st.chat_message("assistant"):
            started_at = perf_counter()
            try:
                with st.status("Searching your documents…", expanded=False) as progress:
                    retrieved = retrieve_sources(
                        question,
                        vector_store=st.session_state.vector_store,
                        top_k=top_k,
                    )
                    progress.update(label="Generating answer…", state="running")
                prior_messages = st.session_state.messages[:-1]
                answer = st.write_stream(
                    stream_answer(
                        question,
                        context=retrieved["context"],
                        provider=provider,
                        model_name=model_name,
                        gemini_api_key=gemini_api_key,
                        groq_api_key=groq_api_key,
                        history=prior_messages,
                    )
                )
                progress.update(label="Answer complete", state="complete")

                elapsed_seconds = perf_counter() - started_at
                st.caption(f"Answered in {elapsed_seconds:.2f} seconds")
                if retrieved["sources"]:
                    with st.expander("View source passages", expanded=True):
                        for source in retrieved["sources"]:
                            st.markdown(
                                f"**{source['label']}** · {source['file']} · page {source['page']}"
                            )
                            st.caption(source["text"])
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved["sources"],
                        "elapsed_seconds": elapsed_seconds,
                    }
                )
            except Exception as exc:
                st.error(f"Could not answer the question: {exc}")
