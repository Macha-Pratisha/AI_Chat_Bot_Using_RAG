"""
ingest.py — Document ingestion, chunking, embedding, and vector store indexing.
Run this once (or whenever you add new documents) to build the vector index.
"""

import os
import re
import json
import time
import hashlib
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple

# ── Third-party ──────────────────────────────────────────────────────────────
import fitz                          # PyMuPDF  — PDF parsing
import chromadb                      # Vector store
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from docx import Document as DocxDocument
from tqdm import tqdm
from dotenv import load_dotenv
import nltk

load_dotenv()

# Download NLTK sentence tokenizer data (silent if already present)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

# ── Constants ────────────────────────────────────────────────────────────────
DATA_DIR      = Path(__file__).parent.parent / "data"
CHROMA_DIR    = Path(__file__).parent.parent / "chroma_store"
COLLECTION    = "rag_documents"
EMBED_MODEL   = "all-MiniLM-L6-v2"   # fast, good quality, free — no API key
CHUNK_SIZE    = 400                    # words per chunk
CHUNK_OVERLAP = 80                     # words of overlap between chunks
BATCH_SIZE    = 64                     # how many chunks to embed at once


# ─────────────────────────────────────────────────────────────────────────────
# 1. TEXT EXTRACTION
# ─────────────────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Remove excessive whitespace and common header/footer noise."""
    text = re.sub(r"\n{3,}", "\n\n", text)           # collapse blank lines
    text = re.sub(r"[ \t]+", " ", text)               # collapse spaces
    text = re.sub(r"\bPage \d+\b", "", text)          # strip "Page N"
    text = re.sub(r"\bConfidential.*?\n", "", text)   # strip confidentiality lines
    return text.strip()


def extract_pdf(path: Path) -> List[Tuple[str, int]]:
    """Return list of (page_text, page_number) tuples from a PDF."""
    pages = []
    doc = fitz.open(str(path))
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text")
        text = _clean(text)
        if text:
            pages.append((text, i))
    doc.close()
    return pages


def extract_txt(path: Path) -> List[Tuple[str, int]]:
    """Read a plain-text file; treat the whole file as 'page 1'."""
    text = _clean(path.read_text(encoding="utf-8", errors="ignore"))
    # Split into pseudo-pages of ~3 000 characters
    pseudo_pages = []
    size = 3000
    for i, start in enumerate(range(0, len(text), size), start=1):
        chunk = text[start : start + size].strip()
        if chunk:
            pseudo_pages.append((chunk, i))
    return pseudo_pages


def extract_docx(path: Path) -> List[Tuple[str, int]]:
    """Extract text from a DOCX file paragraph by paragraph."""
    doc = DocxDocument(str(path))
    full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    full_text = _clean(full_text)
    pseudo_pages = []
    size = 3000
    for i, start in enumerate(range(0, len(full_text), size), start=1):
        chunk = full_text[start : start + size].strip()
        if chunk:
            pseudo_pages.append((chunk, i))
    return pseudo_pages


def load_documents(data_dir: Path) -> List[Dict[str, Any]]:
    """Load all supported documents from the data directory."""
    supported = {".pdf": extract_pdf, ".txt": extract_txt, ".docx": extract_docx}
    docs = []
    files = sorted(data_dir.glob("*"))
    for f in files:
        if f.suffix.lower() not in supported:
            continue
        print(f"  📄 Loading: {f.name}")
        extractor = supported[f.suffix.lower()]
        pages = extractor(f)
        for text, page_num in pages:
            docs.append({
                "filename": f.name,
                "page":     page_num,
                "text":     text,
            })
    return docs


# ─────────────────────────────────────────────────────────────────────────────
# 2. CHUNKING  (sentence-aware, word-count-based overlap)
# ─────────────────────────────────────────────────────────────────────────────

def _sentences(text: str) -> List[str]:
    """Split text into sentences using NLTK."""
    from nltk.tokenize import sent_tokenize
    return sent_tokenize(text)


def chunk_page(page: Dict[str, Any], size: int = CHUNK_SIZE,
               overlap: int = CHUNK_OVERLAP) -> List[Dict[str, Any]]:
    """
    Sentence-aware chunking strategy
    ─────────────────────────────────
    We collect complete sentences until the running word-count exceeds `size`,
    then start a new chunk that re-includes the last `overlap` words worth of
    sentences.  This avoids cutting mid-sentence (which would confuse the LLM)
    while still controlling chunk size predictably.

    Why sentence-aware?
    • Fixed-size character splits often break mid-sentence.
    • Paragraph splits produce chunks that are too variable in size.
    • Sentence-aware gives consistent, semantically complete chunks.
    """
    sentences  = _sentences(page["text"])
    chunks     = []
    buf        = []       # list of sentences in current chunk
    buf_words  = 0
    chunk_idx  = 0

    for sent in sentences:
        w = len(sent.split())
        buf.append(sent)
        buf_words += w

        if buf_words >= size:
            chunk_text = " ".join(buf).strip()
            if chunk_text:
                chunks.append({
                    "text":       chunk_text,
                    "filename":   page["filename"],
                    "page":       page["page"],
                    "chunk_idx":  chunk_idx,
                })
                chunk_idx += 1

            # roll back overlap: keep sentences until we have ≈ overlap words
            rollback = []
            rollback_words = 0
            for s in reversed(buf):
                sw = len(s.split())
                if rollback_words + sw <= overlap:
                    rollback.insert(0, s)
                    rollback_words += sw
                else:
                    break
            buf       = rollback
            buf_words = rollback_words

    # flush remainder
    if buf:
        chunk_text = " ".join(buf).strip()
        if chunk_text:
            chunks.append({
                "text":      chunk_text,
                "filename":  page["filename"],
                "page":      page["page"],
                "chunk_idx": chunk_idx,
            })
    return chunks


def chunk_documents(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_page(doc))
    return all_chunks


# ─────────────────────────────────────────────────────────────────────────────
# 3. EMBEDDING  (batched)
# ─────────────────────────────────────────────────────────────────────────────

def embed_chunks(chunks: List[Dict[str, Any]],
                 model_name: str = EMBED_MODEL) -> List[Dict[str, Any]]:
    """Embed all chunk texts in batches. Returns chunks with 'embedding' added."""
    print(f"\n🔢 Embedding {len(chunks)} chunks with '{model_name}' …")
    model  = SentenceTransformer(model_name)
    texts  = [c["text"] for c in chunks]

    all_embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding batches"):
        batch = texts[i : i + BATCH_SIZE]
        vecs  = model.encode(batch, show_progress_bar=False, normalize_embeddings=True)
        all_embeddings.extend(vecs.tolist())

    for chunk, emb in zip(chunks, all_embeddings):
        chunk["embedding"] = emb
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 4. VECTOR STORE  (ChromaDB, persistent)
# ─────────────────────────────────────────────────────────────────────────────

def get_chroma_collection(chroma_dir: Path, collection_name: str):
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


def build_chunk_id(chunk: Dict[str, Any]) -> str:
    """Deterministic ID so re-indexing is idempotent."""
    raw = f"{chunk['filename']}::{chunk['page']}::{chunk['chunk_idx']}"
    return hashlib.md5(raw.encode()).hexdigest()


def store_chunks(chunks: List[Dict[str, Any]], chroma_dir: Path,
                 collection_name: str) -> None:
    _, collection = get_chroma_collection(chroma_dir, collection_name)

    ids        = [build_chunk_id(c) for c in chunks]
    embeddings = [c["embedding"] for c in chunks]
    documents  = [c["text"] for c in chunks]
    metadatas  = [
        {"filename": c["filename"], "page": c["page"], "chunk_idx": c["chunk_idx"]}
        for c in chunks
    ]

    # Upsert in batches (ChromaDB has a default batch limit)
    STORE_BATCH = 500
    print(f"\n💾 Storing {len(chunks)} chunks in ChromaDB …")
    for i in tqdm(range(0, len(chunks), STORE_BATCH), desc="Storing"):
        collection.upsert(
            ids        = ids[i : i + STORE_BATCH],
            embeddings = embeddings[i : i + STORE_BATCH],
            documents  = documents[i : i + STORE_BATCH],
            metadatas  = metadatas[i : i + STORE_BATCH],
        )

    # Persist metadata for the query module
    meta = {
        "embed_model": EMBED_MODEL,
        "chunk_size":  CHUNK_SIZE,
        "overlap":     CHUNK_OVERLAP,
        "total_chunks": len(chunks),
        "indexed_at":  time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (chroma_dir / "index_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\n✅ Index built: {len(chunks)} chunks stored.")


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(data_dir: Path = DATA_DIR, chroma_dir: Path = CHROMA_DIR,
         force: bool = False) -> None:
    print("=" * 60)
    print("  RAG Indexing Pipeline")
    print("=" * 60)

    if chroma_dir.exists() and not force:
        meta_path = chroma_dir / "index_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            print(f"\n⚠️  Index already exists ({meta['total_chunks']} chunks, "
                  f"built at {meta['indexed_at']}).")
            print("   Use --force to re-index.\n")
            return

    print(f"\n📂 Loading documents from: {data_dir}")
    docs   = load_documents(data_dir)
    if not docs:
        print("❌ No supported documents found in data/. Add PDF/TXT/DOCX files.")
        return
    print(f"   Loaded {len(docs)} page-level entries from {len(set(d['filename'] for d in docs))} files.")

    print("\n✂️  Chunking documents …")
    chunks = chunk_documents(docs)
    print(f"   Created {len(chunks)} chunks.")

    chunks = embed_chunks(chunks)

    store_chunks(chunks, chroma_dir, COLLECTION)

    print("\n🎉 Indexing complete! Run  python src/query.py  to start the Q&A bot.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index documents into ChromaDB")
    parser.add_argument("--data-dir",   default=str(DATA_DIR),   help="Folder with documents")
    parser.add_argument("--chroma-dir", default=str(CHROMA_DIR), help="ChromaDB storage path")
    parser.add_argument("--force", action="store_true",           help="Force re-indexing")
    args = parser.parse_args()
    main(Path(args.data_dir), Path(args.chroma_dir), args.force)
