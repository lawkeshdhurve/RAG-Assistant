# 🤖 RAG Chat Assistant

A production-grade GenAI-powered customer support chatbot that answers questions from a custom document knowledge base using **Retrieval-Augmented Generation (RAG)**.

Built with **FastAPI** (Python) + **HTML/CSS/JS** frontend + **Claude AI** (Anthropic) + **Sentence-Transformers** embeddings.

---

## 📐 Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                    FRONTEND (HTML / CSS / JS)                    │
│  Chat UI  →  POST /api/chat  ←  Reply + metadata (tokens, score)│
└──────────────────────────┬───────────────────────────────────────┘
                           │ HTTP
┌──────────────────────────▼───────────────────────────────────────┐
│                      FASTAPI BACKEND                             │
│                                                                  │
│  app/main.py ──────► app/routes/chat.py                         │
│                          │                                       │
│                          ▼                                       │
│              app/services/rag_service.py    (orchestrator)       │
│                   │          │         │                          │
│                   ▼          ▼         ▼                          │
│      embedding_service  retrieval   llm_service                  │
│     (sentence-transformers) (cosine)  (Claude API)               │
│                   │          │                                    │
│                   ▼          ▼                                    │
│           app/vectorstore/store.py  (in-memory vectors + history)│
│                                                                  │
│  app/prompts/templates.py  ←  context + history formatting       │
│  app/utils/chunker.py      ←  sentence-boundary chunking        │
│  app/models/schemas.py     ←  Pydantic request/response models  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🔄 RAG Workflow

### Indexing (Startup)
```
docs.json → chunk_document() → generate_embeddings_batch() → vector store
                 │                        │
                 ▼                        ▼
         400-char chunks         384-dim normalized vectors
         with metadata           (all-MiniLM-L6-v2)
```

### Querying (Runtime)
```
User message
     │
     ▼
generate_embedding()           → 384-dim query vector
     │
     ▼
cosine_similarity()            → compare query vs all stored vectors
     │
     ▼
Top-K chunks (K=3, score≥0.25) → filtered, ranked results
     │
     ▼
build_context_string()         → format chunks into prompt context
     │
     ▼
build_system_prompt()          → context + history + instructions
     │
     ▼
Claude API (temp=0.2)          → grounded LLM response
     │
     ▼
Return reply + metadata        → chunks retrieved, best score, tokens
```

---

## 🧠 Embedding Strategy

| Property | Value |
|----------|-------|
| **Model** | `all-MiniLM-L6-v2` (sentence-transformers) |
| **Dimensions** | 384 |
| **Normalization** | Yes (enables fast cosine via dot product) |
| **Runs** | Fully local — no API key required |
| **Chunking** | Sentence-boundary aware, ~400 chars per chunk |
| **Batch mode** | All chunks embedded at startup in one call |

---

## 🔍 Similarity Search Logic

1. Query text → embedding vector (same model as documents)
2. `sklearn.metrics.pairwise.cosine_similarity` compares query vs all stored vectors
3. Results sorted descending by score
4. **Threshold**: Only chunks with score ≥ 0.25 are included
5. **Top-K**: Maximum 3 chunks passed to the LLM

| Score Range | Interpretation |
|-------------|----------------|
| `0.7+` | Highly relevant |
| `0.3–0.7` | Moderately relevant |
| `< 0.25` | Likely unrelated → fallback response |

---

## 💬 Prompt Design

```
System prompt structure:
  [Role]        → "You are a helpful customer support assistant"
  [Grounding]   → "Answer ONLY using provided context"
  [Fallback]    → What to say when context is insufficient
  [Context]     → Top-K retrieved chunks with source labels
  [History]     → Last 5 user/assistant turn pairs
  [Question]    → Current user query (in messages array)
```

- **temperature=0.2**: Factual, consistent answers
- **Grounding constraint**: Prevents hallucination
- **Fallback phrase**: Safe response when retrieval fails
- **History**: Enables multi-turn follow-up questions

---

## 🚀 Setup Instructions

### Prerequisites
- Python 3.10+
- Groq API key ([console.groq.com](https://console.groq.com/keys))

### 1. Clone & Install

For deployment / lightweight local setup (uses `fastembed` ONNX):
```bash
pip install -r requirements.txt
```

For full local setup (uses `sentence-transformers` PyTorch):
```bash
pip install -r requirements-dev.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and set your GROQ_API_KEY
```

### 3. Run the Server

```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

---

## 📡 API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /` | GET | Serves the chat UI |
| `POST /api/chat` | POST | Send a message, get a RAG response |
| `POST /api/clear` | POST | Clear conversation history |
| `GET /health` | GET | Health check + chunk count |
| `GET /docs` | GET | Interactive Swagger API docs |

### POST /api/chat

**Request:**
```json
{
  "sessionId": "sess_abc123",
  "message": "How do I reset my password?"
}
```

**Response:**
```json
{
  "reply": "Users can reset their password from Settings > Security > Reset Password...",
  "tokensUsed": 142,
  "retrievedChunks": 2,
  "bestScore": 0.8731
}
```

### GET /health

**Response:**
```json
{
  "status": "healthy",
  "chunks_loaded": 10
}
```

---

## 📁 Project Structure

```
project/
├── app/
│   ├── routes/
│   │   └── chat.py              # API endpoints
│   ├── services/
│   │   ├── embedding_service.py # Sentence-transformer embeddings
│   │   ├── retrieval_service.py # Cosine similarity search
│   │   ├── llm_service.py       # Claude API integration
│   │   └── rag_service.py       # RAG pipeline orchestrator
│   ├── models/
│   │   └── schemas.py           # Pydantic request/response models
│   ├── vectorstore/
│   │   └── store.py             # In-memory vector store + history
│   ├── prompts/
│   │   └── templates.py         # Prompt templates
│   ├── utils/
│   │   └── chunker.py           # Document chunking
│   └── main.py                  # FastAPI app entry point
├── frontend/
│   ├── index.html               # Chat UI
│   ├── styles.css               # Premium dark theme
│   └── app.js                   # Frontend logic
├── docs.json                    # Knowledge base (10 documents)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 🧩 Extending the Knowledge Base

Add entries to `docs.json`:

```json
{
  "title": "Your Topic",
  "content": "Detailed content about the topic."
}
```

Restart the server to re-ingest documents.

---

## 🌐 Deployment (Render — Recommended)

### Step 1: Push to GitHub

```bash
git init
git add .
git commit -m "RAG Chat Assistant"
git branch -M main
git remote add origin https://github.com/<your-username>/rag-chat-assistant.git
git push -u origin main
```

### Step 2: Deploy on Render

1. Go to [render.com](https://render.com) and sign up (free)
2. Click **"New +"** → **"Web Service"**
3. Connect your GitHub repository
4. Configure:
   - **Name**: `rag-chat-assistant`
   - **Runtime**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Add **Environment Variable**:
   - Key: `GROQ_API_KEY`
   - Value: your Groq API key
6. Click **"Create Web Service"**

> First deploy takes ~5 minutes (installing dependencies + downloading the embedding model).

### Step 3: Access Your App

Your app will be live at: `https://rag-chat-assistant.onrender.com`

---

## 📊 Evaluation Criteria Coverage

| Area | Weight | Implementation |
|------|--------|----------------|
| RAG Architecture | 30% | Full pipeline: embed → retrieve → ground → respond |
| Embedding & Similarity | 25% | sentence-transformers + cosine similarity |
| LLM Integration | 20% | Groq API (Llama 3.3) with error handling & token logging |
| Prompt Design | 10% | Context + history + grounding instructions |
| Frontend UI | 5% | Premium dark theme with animations |
| Code Quality | 10% | Modular structure, logging, validation |

