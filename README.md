# Decisio

Lightweight AI Decision Intelligence platform: upload CSV data, ask questions, get structured insights with RAG (FAISS + OpenAI).

## Features

- **Upload CSV** – Parse and index structured business data
- **Vector search** – FAISS embeddings (OpenAI `text-embedding-3-small`)
- **RAG** – Retrieve relevant rows, augment prompt, structured JSON response
- **Structured output** – Explanation, key insight, suggested action, confidence (0–100)
- **Anomaly hint** – Simple large-drop detection on numeric columns after upload
- **Fallback** – Clear response when no relevant context is found

## Prerequisites

- Python 3.10+
- Node.js 18+
- [OpenAI API key](https://platform.openai.com/api-keys)

## Setup

### 1. Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env` in `backend/` (or export in shell):

```env
OPENAI_API_KEY=sk-your-key-here
```

Run the API:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

API docs: http://localhost:8000/docs

### 2. Frontend

```bash
cd frontend
npm install
```

Optional: create `.env.local` if the API is not on localhost:3000:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

Run the app:

```bash
npm run dev
```

Open http://localhost:3000

## Usage

1. **Upload** – Drag & drop or select a CSV file. Rows are embedded and stored in FAISS.
2. **Query** – Type a question about your data and click **Ask**.
3. **Insight** – View explanation, key insight, suggested action, and confidence score.

## Project structure

```
Decisio/
├── backend/
│   ├── main.py          # FastAPI app, /upload, /query
│   ├── rag.py           # RAG engine, FAISS, LLM, anomaly detection
│   ├── embeddings.py    # OpenAI embedding service
│   ├── requirements.txt
│   └── .env             # OPENAI_API_KEY (not committed)
├── frontend/
│   ├── app/
│   │   ├── layout.tsx
│   │   ├── page.tsx     # Dashboard
│   │   └── globals.css
│   ├── components/
│   │   ├── FileUpload.tsx
│   │   ├── QueryPanel.tsx
│   │   └── InsightCard.tsx
│   └── package.json
└── README.md
```

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/upload` | Upload CSV (multipart), returns row count and optional anomalies |
| POST | `/query` | JSON body `{"query": "..."}`, returns structured insight |

## Using Ollama (no API key)

Run fully local with [Ollama](https://ollama.com). No OpenAI key or quota needed.

1. Install Ollama and pull the required models:
   ```bash
   ollama pull nomic-embed-text   # embeddings
   ollama pull llama3.2           # chat (or: mistral, llama3.1, etc.)
   ```
2. In `backend/.env` set:
   ```env
   USE_OLLAMA=true
   ```
   Optional: `OLLAMA_BASE_URL`, `OLLAMA_EMBED_MODEL`, `OLLAMA_CHAT_MODEL` (defaults: `http://localhost:11434/v1`, `nomic-embed-text`, `llama3.2`).
3. Start the backend as usual. Upload and query use your local models.

## Environment variables

| Variable | Where | Description |
|----------|--------|-------------|
| `OPENAI_API_KEY` | Backend | Required for OpenAI (omit when `USE_OLLAMA=true`) |
| `USE_OLLAMA` | Backend | Set to `true` to use local Ollama instead of OpenAI |
| `OLLAMA_BASE_URL` | Backend | Ollama API URL (default: `http://localhost:11434/v1`) |
| `OLLAMA_EMBED_MODEL` | Backend | Embedding model (default: `nomic-embed-text`) |
| `OLLAMA_CHAT_MODEL` | Backend | Chat model (default: `llama3.2`) |
| `NEXT_PUBLIC_API_URL` | Frontend | Backend base URL (default: `http://localhost:8000`) |

## License

MIT
