# 🕉️ Sanskrit RAG Chatbot

**End-to-End Sanskrit Question Answering with Hybrid Retrieval + LLaMA 3.1**

---

## Architecture

![arch](./report/images/mermaid-diagram.png)

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your API key

```bash
cp .env.example .env
# Edit .env and add your Groq API key
# Get one free at https://console.groq.com
```

### 3. Add Sanskrit documents

Place `.txt`, `.pdf`, or `.docx` files in the `data/` folder.
A sample file (`data/ramayana_mahabharat.txt`) is included.

### 4. Run the ingestion pipeline

```bash
python ingest.py
```

This creates:

- `embeddings/faiss_index` — semantic vector index
- `embeddings/bm25_index.pkl` — keyword index
- `embeddings/chunks.pkl` — chunk store

### 5. Start the server

```bash
python main.py
# or
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser.

---

## API Endpoints

| Method | Path        | Description               |
| ------ | ----------- | ------------------------- |
| `GET`  | `/`         | Web UI                    |
| `POST` | `/ask`      | Answer a question         |
| `POST` | `/upload`   | Upload & index a document |
| `POST` | `/evaluate` | Run evaluation            |
| `GET`  | `/health`   | System health check       |

### POST /ask

```json
// Request
{ "question": "रामस्य पिता कः?" }

// Response
{
  "question": "रामस्य पिता कः?",
  "answer_devanagari": "रामस्य पिता दशरथः आसीत् ।",
  "answer_display": "rāmasya pitā daśarathaḥ āsīt ।",
  "was_transliterated": false,
  "sources": [
    { "source": "ramayana.txt", "chunk_id": 3, "score": 0.84, "snippet": "…" }
  ]
}
```

### POST /evaluate

```json
{
  "samples": [
    {
      "question": "रामस्य पिता कः?",
      "ground_truth": "रामस्य पिता दशरथः आसीत् ।"
    }
  ]
}
```

---

## Configuration (`config.py`)

| Parameter         | Default                         | Description                |
| ----------------- | ------------------------------- | -------------------------- |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | Sentence embedding model   |
| `CHUNK_SIZE`      | `800`                           | Characters per chunk       |
| `CHUNK_OVERLAP`   | `150`                           | Overlap between chunks     |
| `TOP_K_FAISS`     | `5`                             | FAISS candidates           |
| `TOP_K_BM25`      | `5`                             | BM25 candidates            |
| `TOP_K_FINAL`     | `5`                             | Final chunks passed to LLM |
| `FAISS_WEIGHT`    | `0.6`                           | Semantic retrieval weight  |
| `BM25_WEIGHT`     | `0.4`                           | Keyword retrieval weight   |
| `LLM_MODEL`       | `llama-3.1-8b-instant`          | Groq model                 |

---

## Evaluation

```bash
# Run CLI evaluation on eval_dataset.json
python run_eval.py --dataset eval_dataset.json --output eval_results.json
```

Metrics computed:

- **Exact Match (EM)** — binary exact string match
- **F1 Score** — token-level overlap with ground truth
- **Context Recall** — ground-truth tokens found in retrieved context
- **LLM-as-Judge** — Correctness, Groundedness, Hallucination-Free (0–5 scale)

---

## Project Structure

```
sanskrit_rag/
├── main.py               # FastAPI server + Web UI
├── ingest.py             # Offline ingestion pipeline
├── config.py             # All configuration
├── document_loader.py    # .txt/.pdf/.docx loaders
├── chunker.py            # Overlapping text chunker
├── embedder.py           # multilingual-e5 + FAISS
├── bm25_index.py         # BM25 keyword index
├── retriever.py          # Hybrid retriever
├── generator.py          # Groq/LLaMA answer generation
├── transliteration.py    # Latin ↔ Devanagari
├── evaluator.py          # Evaluation metrics
├── run_eval.py           # CLI evaluation runner
├── requirements.txt
├── .env.example
├── data/                 # Your Sanskrit documents go here
├── embeddings/           # Auto-created by ingest.py
└── eval_dataset.json     # Sample evaluation set
```

---

## Technology Stack

| Component        | Technology                    |
| ---------------- | ----------------------------- |
| Backend API      | FastAPI                       |
| Embedding Model  | intfloat/multilingual-e5-base |
| Vector DB        | FAISS (IndexFlatIP)           |
| Keyword Search   | BM25Okapi (rank-bm25)         |
| LLM              | LLaMA 3.1 via Groq API        |
| Transliteration  | indic-transliteration         |
| Document Parsing | PyPDF, python-docx            |
