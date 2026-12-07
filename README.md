# RAG-Based Document Question-Answering Chatbot

A Streamlit app that indexes uploaded PDFs with Gemini embeddings and FAISS, then answers questions using Gemini or Groq. Answers stream into the chat as they are generated, with the total retrieval and generation time shown when complete. Each answer includes source labels and expandable page excerpts for verification.

## Requirements

- Python 3.12–3.14 (Python 3.14 is recommended for Windows FAISS wheels)
- A Gemini API key for PDF embeddings and, optionally, Gemini chat
- A Groq API key if you choose Groq for chat

## Run locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed, then run:

```powershell
uv python install 3.14
uv venv --python 3.14 .venv314
uv pip install --python .venv314\Scripts\python.exe -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Set `GEMINI_API_KEY` in `.env`. Add `GROQ_API_KEY` if you plan to select Groq. Start the app:

```powershell
.\.venv314\Scripts\python.exe -m streamlit run app.py
```

You can also paste keys into the sidebar for the current app session. Gemini embeddings are always used for indexing, so a Gemini API key is required even when Groq is selected for chat. Uploaded documents and the FAISS index stay in memory for that session; the app does not persist them to disk.

## How it works

1. Upload one or more text-based PDF files.
2. The app extracts pages, splits text into overlapping chunks, embeds the chunks, and builds an in-memory FAISS index.
3. Each question retrieves the most similar chunks and sends them, with the conversation history, to the selected Gemini or Groq chat model.
4. The answer cites retrieved passages with labels such as `[1]`; expand the source section to inspect the corresponding file, page, and text.

Scanned PDFs without an embedded text layer need OCR before they can be searched. API usage is billed by the model provider.
