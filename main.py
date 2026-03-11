"""
main.py - FastAPI server for Sanskrit RAG Chatbot

Endpoints:
  GET  /              → Web UI
  POST /ask           → Answer a Sanskrit question
  POST /upload        → Upload a new document and re-index
  POST /evaluate      → Run evaluation on a JSON dataset
  GET  /health        → Health check
"""
import os
import pickle
import logging
import sys
import json
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

import aiofiles
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    DATA_DIR, FAISS_INDEX_PATH, BM25_INDEX_PATH, CHUNKS_PATH,
    EMBEDDINGS_DIR,
)
from transliteration import normalize_query, devanagari_to_latin
from embedder import load_faiss_index
from bm25_index import load_bm25_index
from retriever import HybridRetriever, build_context
from generator import generate_answer
from evaluator import evaluate_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Global state
retriever: HybridRetriever = None


def load_indexes() -> HybridRetriever:
    """Load FAISS, BM25 and chunks from disk."""
    for path in (FAISS_INDEX_PATH, BM25_INDEX_PATH, CHUNKS_PATH):
        if not Path(str(path)).exists():
            raise FileNotFoundError(
                f"Index file not found: {path}\n"
                "Please run `python ingest.py` first."
            )

    faiss_index = load_faiss_index(str(FAISS_INDEX_PATH))
    bm25_index  = load_bm25_index(str(BM25_INDEX_PATH))
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    logger.info(f"Loaded {len(chunks)} chunks from indexes.")
    return HybridRetriever(faiss_index, bm25_index, chunks)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever
    try:
        retriever = load_indexes()
        logger.info("✓ RAG system ready.")
    except FileNotFoundError as e:
        logger.warning(f"Indexes not found at startup: {e}")
        logger.warning("Server started without indexes. Run /upload or ingest.py.")
    yield


# ─── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Sanskrit RAG Chatbot",
    description="End-to-end Sanskrit Question Answering with Hybrid Retrieval + LLaMA 3.1",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Schemas ──────────────────────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str


class EvalSample(BaseModel):
    question:     str
    ground_truth: str


class EvalRequest(BaseModel):
    samples: list[EvalSample]


# ─── Helper ───────────────────────────────────────────────────────────────────
def rag_pipeline(question: str):
    """Core RAG flow: question → answer + retrieved chunks."""
    global retriever
    if retriever is None:
        raise HTTPException(
            status_code=503,
            detail="Indexes not loaded. Please run `python ingest.py` or upload documents.",
        )

    # Normalize query (transliterate if Latin)
    deva_query, was_latin = normalize_query(question)

    # Retrieve
    chunks  = retriever.retrieve(deva_query)
    context = build_context(chunks)

    # Generate
    answer = generate_answer(deva_query, context)

    # Convert answer back to Latin if query was Latin
    display_answer = devanagari_to_latin(answer) if was_latin else answer

    return answer, display_answer, chunks, context, was_latin


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status":        "ok",
        "indexes_loaded": retriever is not None,
        "num_chunks":     len(retriever.chunks) if retriever else 0,
    }


@app.post("/ask")
async def ask(req: QuestionRequest):
    """Answer a Sanskrit question using hybrid RAG."""
    q = req.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        answer, display_answer, chunks, context, was_latin = rag_pipeline(q)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"/ask error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "question":        q,
        "answer_devanagari": answer,
        "answer_display":  display_answer,
        "was_transliterated": was_latin,
        "sources": [
            {
                "source":   c.get("source"),
                "chunk_id": c.get("chunk_id"),
                "score":    c.get("score"),
                "snippet":  c.get("text", "")[:200] + "…",
            }
            for c in chunks
        ],
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a Sanskrit document (.txt/.pdf/.docx) and re-index."""
    allowed = {".txt", ".pdf", ".docx"}
    suffix  = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {allowed}",
        )

    dest = DATA_DIR / file.filename
    async with aiofiles.open(dest, "wb") as out:
        content = await file.read()
        await out.write(content)
    logger.info(f"Uploaded: {dest}")

    # Re-run ingestion
    try:
        from ingest import ingest
        ingest()
        global retriever
        retriever = load_indexes()
        return {"message": f"File '{file.filename}' uploaded and indexed successfully."}
    except Exception as e:
        logger.error(f"Re-indexing error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Indexing error: {e}")


@app.post("/evaluate")
async def evaluate(req: EvalRequest):
    """Run evaluation on a set of question/answer pairs."""
    samples = [s.model_dump() for s in req.samples]

    def pipeline_wrapper(question: str):
        _, _, chunks, _, _ = rag_pipeline(question)
        answer_deva, _, _, _, _ = rag_pipeline(question)
        return answer_deva, chunks

    try:
        results = evaluate_dataset(samples, pipeline_wrapper)
        return results
    except Exception as e:
        logger.error(f"/evaluate error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ─── Web UI ───────────────────────────────────────────────────────────────────
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Sanskrit RAG Assistant</title>

<style>

:root{
--bg:#343541;
--assistant:#444654;
--text:#ececf1;
--border:#565869;
--input:#40414f;
--button:#19c37d;
}

*{
box-sizing:border-box;
margin:0;
padding:0;
font-family:system-ui,-apple-system,Segoe UI,Roboto;
}

body{
background:var(--bg);
color:var(--text);
height:100vh;
display:flex;
flex-direction:column;
}

/* HEADER */

.header{
height:55px;
border-bottom:1px solid var(--border);
display:flex;
align-items:center;
justify-content:space-between;
padding:0 20px;
}

.header h1{
font-size:16px;
font-weight:600;
}

.newchat{
background:#444654;
border:none;
padding:6px 14px;
border-radius:6px;
color:white;
cursor:pointer;
}

/* CHAT AREA */

.messages{
flex:1;
overflow-y:auto;
}

/* USER MESSAGE */

.user-row{
padding:20px;
background:#343541;
display:flex;
justify-content:center;
}

.assistant-row{
padding:20px;
background:#444654;
display:flex;
justify-content:center;
}

.message{
max-width:800px;
width:100%;
line-height:1.7;
font-size:16px;
}

/* STATUS */

.status{
text-align:center;
font-size:12px;
color:#4caf50;
padding:6px;
}

/* INPUT BAR */

.input-area{
border-top:1px solid var(--border);
padding:18px;
display:flex;
justify-content:center;
}

.input-container{
width:100%;
max-width:800px;
display:flex;
gap:10px;
}

textarea{
flex:1;
resize:none;
height:52px;
background:var(--input);
border:1px solid var(--border);
border-radius:8px;
color:white;
padding:12px;
font-size:15px;
}

textarea:focus{
outline:none;
}

.send{
background:var(--button);
border:none;
padding:0 20px;
border-radius:8px;
color:white;
font-weight:600;
cursor:pointer;
}

/* FILE UPLOAD */

.upload{
background:#444654;
border:none;
padding:0 16px;
border-radius:8px;
color:white;
cursor:pointer;
}

.loading{
text-align:center;
padding:10px;
color:#aaa;
}

</style>
<link
      rel="shortcut icon"
      href="https://play-lh.googleusercontent.com/6ed1v9cQok-GP1t2xCImIwC_p0jFfxRFJrNO0KW6cH4-d5ZTGyJguHVXJRwKAJ4mLA=w240-h480-rw"
      type="image/x-icon"
    />
</head>

<body>

<div class="header">
<h1>🕉 Sanskrit RAG Assistant</h1>
<button class="newchat" onclick="newChat()">New Chat</button>
</div>

<div id="statusBar" class="status">Checking system status…</div>

<div id="messages" class="messages"></div>

<div id="loading" class="loading" style="display:none">
Retrieving answer...
</div>

<div class="input-area">

<div class="input-container">

<input type="file" id="fileInput" style="display:none">

<button class="upload" onclick="document.getElementById('fileInput').click()">
Upload
</button>

<textarea id="questionInput"
placeholder="Ask in Sanskrit (Devanagari) or IAST...">
</textarea>

<button class="send" onclick="askQuestion()">Send</button>

</div>

</div>

<script>

/* ADD MESSAGE */

function addMessage(text,role){

const container=document.getElementById("messages")

const row=document.createElement("div")
row.className=role==="user"?"user-row":"assistant-row"

const msg=document.createElement("div")
msg.className="message"
msg.textContent=text

row.appendChild(msg)
container.appendChild(row)

container.scrollTop=container.scrollHeight
}

/* NEW CHAT */

function newChat(){
document.getElementById("messages").innerHTML=""
}

/* HEALTH */

async function checkHealth(){

try{

const r=await fetch('/health')
const d=await r.json()

const bar=document.getElementById('statusBar')

if(d.indexes_loaded){
bar.textContent=`✓ System ready · ${d.num_chunks} chunks indexed`
bar.style.color="#4caf50"
}else{
bar.textContent='Indexes not loaded'
bar.style.color="#ff9800"
}

}catch(e){

document.getElementById('statusBar').textContent='Server unreachable'

}

}

/* ASK */

async function askQuestion(){

const q=document.getElementById("questionInput").value.trim()
if(!q) return

addMessage(q,"user")

document.getElementById("questionInput").value=""

document.getElementById("loading").style.display="block"

try{

const resp=await fetch('/ask',{
method:'POST',
headers:{'Content-Type':'application/json'},
body:JSON.stringify({question:q})
})

const data=await resp.json()

addMessage(data.answer_devanagari,"assistant")

}catch(err){

addMessage("Error retrieving answer","assistant")

}

document.getElementById("loading").style.display="none"

}

/* FILE UPLOAD */

document.getElementById("fileInput").addEventListener("change",uploadFile)

async function uploadFile(){

const file=document.getElementById("fileInput").files[0]

if(!file) return

const fd=new FormData()
fd.append("file",file)

try{

const r=await fetch("/upload",{method:"POST",body:fd})
const d=await r.json()

alert(d.message)

checkHealth()

}catch(e){

alert("Upload failed")

}

}

/* ENTER KEY */

document.addEventListener("DOMContentLoaded",()=>{

checkHealth()

document.getElementById("questionInput")
.addEventListener("keydown",e=>{

if(e.key==="Enter" && !e.shiftKey){

e.preventDefault()
askQuestion()

}

})

})

</script>

</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def web_ui():
    return HTMLResponse(content=HTML_PAGE)


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
