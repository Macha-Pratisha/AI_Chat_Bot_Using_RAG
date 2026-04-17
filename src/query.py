"""
query.py — Interactive Q&A bot: retrieve relevant chunks → generate grounded answer.
Usage:
    python src/query.py                      # interactive loop
    python src/query.py -q "Your question"   # single-shot query
"""

import os
import sys
import json
import argparse
import textwrap
from pathlib import Path
from typing import List, Dict, Any, Optional

import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── Paths & settings ─────────────────────────────────────────────────────────
CHROMA_DIR      = Path(__file__).parent.parent / "chroma_store"
COLLECTION      = "rag_documents"
TOP_K           = 5          # number of chunks to retrieve (configurable via --top-k)
EMBED_MODEL     = "all-MiniLM-L6-v2"

# ── Prompt template ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a precise document Q&A assistant. Answer questions ONLY using the provided \
context excerpts. Follow these rules strictly:

1. If the answer is clearly present in the context, provide a concise, accurate answer \
and cite your sources using [Source: filename, page N].
2. If the context contains partial information, use only what is there and note any gaps.
3. If the answer is NOT present in the provided context, respond with exactly:
   "I could not find an answer to this question in the provided documents."
   Do NOT speculate, hallucinate, or draw on outside knowledge.
4. Always end your response with a "Sources used:" section listing the filenames and \
page numbers of every chunk you referenced.
"""


def build_user_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    context_parts = []
    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        context_parts.append(
            f"[Excerpt {i} | File: {meta['filename']} | Page: {meta['page']}]\n"
            f"{c['document']}"
        )
    context_block = "\n\n---\n\n".join(context_parts)
    return (
        f"Context excerpts from the document collection:\n\n"
        f"{context_block}\n\n"
        f"---\n\n"
        f"Question: {question}\n\n"
        f"Answer based strictly on the excerpts above:"
    )


# ─────────────────────────────────────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────

class Retriever:
    def __init__(self, chroma_dir: Path, collection_name: str,
                 embed_model: str = EMBED_MODEL):
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"Vector store not found at '{chroma_dir}'.\n"
                "Run  python src/ingest.py  first to build the index."
            )
        self.model      = SentenceTransformer(embed_model)
        client          = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(collection_name)

    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
        query_vec = self.model.encode(
            query, normalize_embeddings=True
        ).tolist()
        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "document": doc,
                "metadata": meta,
                "score":    round(1 - dist, 4),   # cosine similarity
            })
        return chunks


# ─────────────────────────────────────────────────────────────────────────────
# GENERATION
# ─────────────────────────────────────────────────────────────────────────────

class Generator:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not set. "
                "Get a FREE key at https://console.groq.com → API Keys\n"
                "Then add it to your .env file: GROQ_API_KEY=gsk_..."
            )
        self.client = Groq(api_key=api_key)
        self.model  = "llama-3.1-8b-instant"   # free, fast, great quality

    def generate(self, question: str, chunks: List[Dict[str, Any]]) -> str:
        user_prompt = build_user_prompt(question, chunks)
        response = self.client.chat.completions.create(
            model      = self.model,
            max_tokens = 1024,
            messages   = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()


# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

WIDTH = 70

def print_divider(char: str = "─", n: int = WIDTH):
    print(char * n)

def print_header():
    print_divider("═")
    print("  📚  Document Q&A Bot  |  RAG Pipeline")
    print_divider("═")
    print("  Type your question and press Enter.")
    print("  Commands:  exit | quit  → close the bot")
    print("             chunks       → toggle chunk display")
    print_divider("─")
    print()

def format_chunks(chunks: List[Dict[str, Any]]) -> str:
    lines = ["\n  📌 Retrieved chunks:"]
    for i, c in enumerate(chunks, 1):
        m = c["metadata"]
        lines.append(f"\n  [{i}] {m['filename']}  |  Page {m['page']}  "
                     f"|  Similarity: {c['score']:.3f}")
        excerpt = c["document"][:300].replace("\n", " ")
        lines.append(textwrap.fill(f'      "{excerpt}..."', width=WIDTH,
                                   subsequent_indent="      "))
    return "\n".join(lines)

def print_answer(answer: str, chunks: List[Dict[str, Any]],
                 show_chunks: bool = True):
    print_divider()
    print("\n  🤖  Answer:\n")
    for line in answer.splitlines():
        print(textwrap.fill("  " + line, width=WIDTH) if line.strip() else "")
    print()
    if show_chunks:
        print(format_chunks(chunks))
    print()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_query(question: str, retriever: Retriever, generator: Generator,
              top_k: int = TOP_K, show_chunks: bool = True):
    chunks = retriever.retrieve(question, top_k=top_k)
    answer = generator.generate(question, chunks)
    print_answer(answer, chunks, show_chunks=show_chunks)
    return answer, chunks


def interactive_loop(retriever: Retriever, generator: Generator,
                     top_k: int = TOP_K):
    print_header()
    show_chunks = True
    while True:
        try:
            question = input("  ❓ Question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye! 👋\n")
            break

        if not question:
            continue

        lower = question.lower()
        if lower in {"exit", "quit", "q"}:
            print("\n  Goodbye! 👋\n")
            break
        if lower == "chunks":
            show_chunks = not show_chunks
            state = "ON" if show_chunks else "OFF"
            print(f"  ℹ️  Chunk display turned {state}.\n")
            continue

        print("\n  ⏳ Searching …\n")
        try:
            run_query(question, retriever, generator,
                      top_k=top_k, show_chunks=show_chunks)
        except Exception as exc:
            print(f"\n  ❌ Error: {exc}\n")


def main():
    parser = argparse.ArgumentParser(description="RAG Document Q&A Bot")
    parser.add_argument("-q", "--question", help="Ask a single question and exit")
    parser.add_argument("--top-k",  type=int, default=TOP_K,
                        help=f"Number of chunks to retrieve (default: {TOP_K})")
    parser.add_argument("--no-chunks", action="store_true",
                        help="Hide retrieved chunk details in output")
    parser.add_argument("--chroma-dir", default=str(CHROMA_DIR))
    args = parser.parse_args()

    print("  🔧 Loading retriever …")
    retriever = Retriever(Path(args.chroma_dir), COLLECTION)
    print("  🔧 Loading generator …")
    generator = Generator()

    if args.question:
        print_divider("═")
        print(f"  Question: {args.question}")
        print_divider("─")
        run_query(args.question, retriever, generator,
                  top_k=args.top_k, show_chunks=not args.no_chunks)
    else:
        interactive_loop(retriever, generator, top_k=args.top_k)


if __name__ == "__main__":
    main()
