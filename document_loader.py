"""
document_loader.py - Load Sanskrit documents from .txt, .pdf, .docx
"""
import logging
from pathlib import Path
from typing import List, Dict

logger = logging.getLogger(__name__)


def load_txt(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        text = ""
        for page in reader.pages:
            text += (page.extract_text() or "") + "\n"
        return text
    except Exception as e:
        logger.error(f"PDF load error {path}: {e}")
        return ""


def load_docx(path: Path) -> str:
    try:
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        logger.error(f"DOCX load error {path}: {e}")
        return ""


LOADERS = {
    ".txt":  load_txt,
    ".pdf":  load_pdf,
    ".docx": load_docx,
}


def load_documents(data_dir: Path) -> List[Dict]:
    """
    Load all supported documents from data_dir.
    Returns list of {"source": filename, "text": content}.
    """
    docs = []
    for file_path in sorted(data_dir.iterdir()):
        suffix = file_path.suffix.lower()
        if suffix not in LOADERS:
            continue
        logger.info(f"Loading: {file_path.name}")
        text = LOADERS[suffix](file_path)
        if text.strip():
            docs.append({"source": file_path.name, "text": text})
            logger.info(f"  → {len(text)} chars loaded.")
        else:
            logger.warning(f"  → Empty content, skipped.")
    return docs
