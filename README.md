# PDF RAG Chatbot

Developer documentation for the Streamlit PDF question-answering application. The application uses Gemini embeddings for document indexing and query embedding, FAISS for in-memory vector retrieval, and Gemini or Groq as the chat-completion provider.

## Technical stack

- Python 3.12–3.14; Python 3.14 is recommended for Windows FAISS installation.
- Streamlit for the UI and per-session state.
- LangChain document loaders, text splitters, prompts, model integrations, and vector store wrapper.
- PyPDF for PDF text extraction through `PyPDFLoader`.
- Google Gemini `gemini-embedding-001` for embeddings.
- FAISS CPU for local similarity search.
- `ChatGoogleGenerativeAI` or `ChatGroq` for answer generation.

## Repository layout

```text
.
├── app.py             # Streamlit UI, credentials, session state, request lifecycle
├── rag.py             # PDF ingestion, chunking, embeddings, retrieval, prompt/model stream
├── requirements.txt   # Runtime dependencies
├── .env.example       # Credential variable names and placeholders
├── .gitignore         # Excludes local environment and Python artifacts
└── README.md
```

## Runtime architecture

```mermaid
flowchart TD
    subgraph Index["Indexing: app.py -> rag.py:build_vector_store"]
        U["UploadedFile objects"] --> TMP["Temporary PDF file"]
        TMP --> LOAD["PyPDFLoader.load()\nPage Documents + metadata"]
        LOAD --> SPLIT["RecursiveCharacterTextSplitter\nchunk_size / chunk_overlap"]
        SPLIT --> EMBED["GoogleGenerativeAIEmbeddings\nmodels/gemini-embedding-001"]
        EMBED --> FAISS["FAISS.from_documents()"]
        FAISS --> STATE["st.session_state.vector_store"]
    end

    subgraph Query["Query: app.py -> rag.py:retrieve_sources / stream_answer"]
        Q["Question"] --> QUERYEMBED["Gemini embed_query()"]
        STATE --> SEARCH["FAISS similarity_search(k=top_k)"]
        QUERYEMBED --> SEARCH
        SEARCH --> SOURCE["Context + source records"]
        Q --> PROMPT["ChatPromptTemplate"]
        SOURCE --> PROMPT
        HISTORY["Prior session messages"] --> PROMPT
        PROMPT --> SELECT{"provider"}
        SELECT --> GEMINI["ChatGoogleGenerativeAI"]
        SELECT --> GROQ["ChatGroq"]
        GEMINI --> STREAM["chain.stream() -> Iterator[str]"]
        GROQ --> STREAM
        STREAM --> UI["st.write_stream()"]
        UI --> RESULT["Assistant message + sources + elapsed_seconds"]
    end
```

## Request lifecycle and data contracts

### Index creation

`app.py` passes Streamlit `UploadedFile` objects to `rag.build_vector_store(...)` when the user selects **Process documents**.

`build_vector_store(uploaded_files, *, gemini_api_key, chunk_size=1000, chunk_overlap=150) -> FAISS`:

1. Reads each file with `getvalue()` and writes bytes to a named temporary file because `PyPDFLoader` reads a path.
2. Loads one LangChain `Document` per page. The uploaded filename is stored in `metadata["source"]`; PyPDFLoader supplies zero-based `metadata["page"]`.
3. Deletes the temporary file in a `finally` block.
4. Splits page documents with `RecursiveCharacterTextSplitter`, preserving metadata and adding `start_index` metadata.
5. Filters empty chunks, embeds the remaining chunks with `GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")`, and creates a FAISS store.

The return value is assigned to `st.session_state.vector_store`. The app also stores an upload fingerprint and the filenames currently indexed. The fingerprint is SHA-256 over each filename and file byte sequence; it is used to warn when uploaded files differ from the indexed files.

### Retrieval

`rag.retrieve_sources(question, *, vector_store, top_k=4) -> dict` calls `vector_store.similarity_search(question, k=top_k)`. The FAISS wrapper uses its configured embedding object to embed the query through Gemini.

Its return shape is:

```python
{
    "context": "[1] (report.pdf, page 2)\\n...\\n\\n[2] (notes.pdf, page 1)\\n...",
    "sources": [
        {
            "label": "[1]",
            "file": "report.pdf",
            "page": 2,          # converted from zero-based PDF metadata
            "text": "retrieved chunk text",
        },
    ],
}
```

The source labels are assigned in retrieval order. The source records are rendered by `app.py`; the context string is sent to the chat model.

### Answer generation and streaming

`rag.stream_answer(question, *, context, provider, model_name, gemini_api_key, groq_api_key=None, history=()) -> Iterator[str>`:

- Converts message dictionaries (`{"role": ..., "content": ...}`) into LangChain `HumanMessage` and `AIMessage` instances.
- Builds a `ChatPromptTemplate` containing the system instruction, conversation history, current question, and retrieved context.
- Constructs `ChatGoogleGenerativeAI` when `provider == "Gemini"`, or `ChatGroq` when `provider == "Groq"`.
- Composes the prompt, chat model, and `StrOutputParser`, then yields strings from `chain.stream(...)`.
- If retrieval returns no context, yields a fixed no-results response without calling the chat model.

`app.py` passes the iterator to `st.write_stream()`. The completed string returned by `st.write_stream()` is stored in session history alongside `sources` and `elapsed_seconds`. The timer starts before retrieval and stops after answer streaming completes; it includes Gemini query embedding and model generation, but excludes PDF indexing and source-panel rendering.

## Configuration

Credentials are resolved in this order: Streamlit secrets, then process environment (including values loaded from `.env`). If a credential is unavailable, the UI displays a password input.

| Variable | Required for | Notes |
| --- | --- | --- |
| `GEMINI_API_KEY` | Indexing and every query | Used by Gemini embeddings in both chat-provider modes; also used for chat when Gemini is selected. |
| `GROQ_API_KEY` | Groq chat only | Required when the chat provider selector is set to Groq. |

Create a local `.env` from the template if needed:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Example file contents:

```dotenv
GEMINI_API_KEY=replace_with_your_gemini_key
GROQ_API_KEY=replace_with_your_groq_key
```

The `.env` file is ignored by Git. An existing `.env` is not overwritten by the command above. Streamlit secrets can alternatively be configured in `.streamlit/secrets.toml` using the same variable names; that file is also ignored by Git.

### Model defaults

- Embeddings: `models/gemini-embedding-001` (fixed in `rag.py`).
- Gemini chat: `gemini-3.8-flash` (editable text input in `app.py`).
- Groq chat: `openai/gpt-oss-120b` (editable text input in `app.py`).

The chat model inputs are passed directly to the provider integration. A provider error may indicate an invalid model ID or that the model is unavailable to the configured account.

## Local development setup (Windows / PowerShell)

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. For example:

```powershell
winget install --id=astral-sh.uv -e
```

Open a new PowerShell window, change directory to the project root, and create an isolated Python 3.14 environment:

```powershell
uv python install 3.14
uv venv --python 3.14 .venv314
uv pip install --python .venv314\Scripts\python.exe -r requirements.txt
```

Create/edit `.env` as described above, then launch Streamlit:

```powershell
.\.venv314\Scripts\python.exe -m streamlit run app.py
```

Run commands from the project root. Use the environment's interpreter explicitly to avoid installing into or running from another active virtual environment. PowerShell commands should be entered without trailing `\` continuation characters.

To sync dependency changes into an existing environment:

```powershell
uv pip install --python .venv314\Scripts\python.exe -r requirements.txt
```

## UI state model

`app.py` initializes these keys in `st.session_state`:

| Key | Value |
| --- | --- |
| `messages` | Chat message dictionaries. Assistant entries also contain `sources` and `elapsed_seconds`. |
| `vector_store` | Active LangChain FAISS store or `None`. |
| `indexed_fingerprint` | SHA-256 fingerprint of the files used to build the active store. |
| `indexed_files` | Filenames represented by the active store. |

`Clear conversation` removes chat messages only. It does not clear the FAISS store. Changing uploaded files causes a warning; it does not automatically rebuild the store. Selecting **Process documents** replaces the active index and clears the current conversation.

## Dependency overview

Runtime dependencies are declared in `requirements.txt`:

- `streamlit`: interface, widgets, `st.session_state`, and streamed output.
- `langchain`, `langchain-community`, `langchain-text-splitters`: prompt/runtime abstractions, `PyPDFLoader`, FAISS integration, and splitting.
- `langchain-google-genai`: Gemini chat and embedding integrations.
- `langchain-groq`: Groq chat integration.
- `faiss-cpu`: local vector index and nearest-neighbor search.
- `pypdf`: PDF parsing backend used by `PyPDFLoader`.
- `python-dotenv`: load local `.env` configuration.

## Operational constraints

- **No persistent index:** The FAISS object is stored in Streamlit session state and is not serialized. Reprocessing PDFs is required after a new session or app restart.
- **Memory-bound ingestion:** All extracted pages, chunks, embeddings, and the FAISS index are created for the active session. There is no app-level file-count or corpus-size cap; practical capacity depends on RAM, upload limits, provider quotas, and embedding latency.
- **Upload size:** With no per-widget override, Streamlit's default upload limit is 200 MB per file. See [Streamlit `st.file_uploader`](https://docs.streamlit.io/develop/api-reference/widgets/st.file_uploader).
- **Text-based PDFs only:** Image-only scans have no searchable text unless OCR is run before upload.
- **All prior chat turns are passed:** The complete session conversation is included in each answer prompt. Long sessions grow prompt size and latency; no truncation or summarization is implemented.
- **Provider data flow:** Document chunks and query text are sent to Gemini for embeddings. Retrieved context and conversation history are sent to the selected chat provider. Review each provider's data and retention terms for the intended deployment.
- **No application authentication:** API keys are used for provider requests, but this prototype does not implement user accounts, authorization, tenant isolation, or request-level quotas.
- **Citation validation:** Citation labels are requested in the model prompt but are not parsed or checked against retrieved source IDs. The UI displays retrieved sources so users can verify the cited evidence.
- **Timing scope:** `elapsed_seconds` includes retrieval and model streaming. It does not include indexing or user-perceived browser/network rendering overhead.

## Extension points

- **Add an embedding provider:** Update the embedding construction in `build_vector_store` and ensure the same embedding model and dimensionality are used for indexing and query embedding. Existing vectors must be rebuilt after changing embedding models.
- **Add a chat provider:** Add the provider dependency, model construction branch in `stream_answer`, provider selector and key resolution in `app.py`, plus its configuration documentation.
- **Persist indexes:** Serialize FAISS with a controlled storage lifecycle or move to a managed vector store. Define ownership, deletion, and tenant-isolation behavior before serving multiple users.
- **Improve retrieval:** Add score thresholds, metadata filters, MMR, reranking, or query rewriting. Update source records and answer context consistently when changing retrieval behavior.
- **Bound chat context:** Add a configurable history window or summarization before passing `history` into the prompt.
- **Add tests and evaluation:** Useful targets include chunk metadata preservation, source page numbering, retrieval relevance, provider selection, missing-key handling, stream accumulation, and citation correctness.

## Troubleshooting

### `No matching distribution found for faiss-cpu`

Use a Python version and platform for which a compatible FAISS wheel is available. On Windows, use the Python 3.14 environment described above instead of Python 3.15.

### `No module named streamlit`

Dependencies may not have completed installation, or a different interpreter may be running the app. Install and run using the explicit project interpreter:

```powershell
uv pip install --python .venv314\Scripts\python.exe -r requirements.txt
.\.venv314\Scripts\python.exe -m streamlit run app.py
```

### Groq mode still asks for a Gemini key

Expected behavior. Gemini creates embeddings for both PDF chunks and each question; Groq is only the answer-generation provider.

### Empty or low-quality retrieval

Confirm the PDF has an embedded text layer, then inspect the retrieved source excerpts. Tune chunk size, overlap, and top-k based on the document format and query type. Reprocess documents after changing chunk settings because those settings affect index construction.
