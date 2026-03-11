"""
chunker.py - Split documents into overlapping chunks for indexing
"""
from typing import List, Dict
from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, source: str) -> List[Dict]:
    """
    Split text into overlapping chunks.
    Returns list of {"text": chunk, "source": source, "chunk_id": idx}.
    """
    chunks = []
    start  = 0
    idx    = 0
    text   = text.strip()

    while start < len(text):
        end   = min(start + CHUNK_SIZE, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append({
                "text":     chunk,
                "source":   source,
                "chunk_id": idx,
            })
            idx += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP  # slide with overlap

    return chunks


def chunk_documents(docs: List[Dict]) -> List[Dict]:
    """Chunk all documents and return flat list of chunks."""
    all_chunks = []
    for doc in docs:
        chunks = chunk_text(doc["text"], doc["source"])
        all_chunks.extend(chunks)
    return all_chunks
