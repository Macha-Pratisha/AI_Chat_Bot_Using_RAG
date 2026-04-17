# 📚 DocQA — RAG Document Q&A Bot

A Retrieval-Augmented Generation (RAG) pipeline that lets you ask natural language questions against a collection of documents and receive **grounded, cited answers**. Built from scratch in Python as part of the Bookxpert AI Intern Technical Assignment.

---

## 🗂️ Table of Contents
1. [Project Overview](#project-overview)
2. [Tech Stack](#tech-stack)
3. [Architecture Overview](#architecture-overview)
4. [Chunking Strategy](#chunking-strategy)
5. [Embedding Model & Vector Database](#embedding-model--vector-database)
6. [Project Structure](#project-structure)
7. [Setup Instructions](#setup-instructions)
8. [Environment Variables](#environment-variables)
9. [Running the Bot](#running-the-bot)
10. [Example Queries](#example-queries)
11. [Known Limitations](#known-limitations)

---

## Project Overview

DocQA ingests 4–5 documents (PDF, TXT, DOCX), chunks and embeds them into a persistent ChromaDB vector store, and answers questions by retrieving the most relevant chunks and feeding them to Claude (Anthropic) for answer generation. Answers are strictly grounded in the provided documents — the LLM is instructed never to use outside knowledge.

Two interfaces are available:
- **CLI** (`python src/query.py`) — interactive terminal loop
- **Web UI** (`streamlit run src/app.py`) — browser-based Q&A with a dark theme

---

## Tech Stack

| Component | Library / Tool | Version |
|---|---|---|
| Language | Python | 3.11+ |
| PDF Parsing | PyMuPDF (`fitz`) | 1.25.1 |
| DOCX Parsing | python-docx | 1.1.2 |
| Sentence Tokenisation | NLTK | 3.9.1 |
| Embedding Model | sentence-transformers | 3.3.1 |
| Embedding Model Used | `all-MiniLM-L6-v2` | — |
| Vector Database | ChromaDB | 0.6.3 |
| LLM | Anthropic Claude (`claude-3-5-haiku-20241022`) | 0.40.0 |
| Web UI | Streamlit | 1.41.1 |
| Progress Bars | tqdm | 4.67.1 |
| Env Management | python-dotenv | 1.0.1 |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     INDEXING PIPELINE                        │
│                    (run once: ingest.py)                     │
│                                                              │
│  /data/*.pdf/txt/docx                                        │
│       │                                                      │
│       ▼                                                      │
│  [1. Document Loading]  ← PyMuPDF / python-docx / open()    │
│       │  Extract clean text per page                        │
│       ▼                                                      │
│  [2. Sentence-Aware Chunking]  ← NLTK sent_tokenize         │
│       │  400-word chunks, 80-word overlap                   │
│       │  Metadata: filename + page number                   │
│       ▼                                                      │
│  [3. Batched Embedding]  ← sentence-transformers            │
│       │  all-MiniLM-L6-v2, batch size 64                    │
│       │  L2-normalised vectors (cosine space)               │
│       ▼                                                      │
│  [4. Vector Store (ChromaDB)]  ← persistent on disk         │
│       │  Upsert with deterministic IDs (idempotent)         │
│       └──────────────────────────────────────────────────┐  │
│                                                          │  │
└─────────────────────────────────────────────────────────-│──┘
                                                           │
┌──────────────────────────────────────────────────────────│──┐
│                    QUERYING PIPELINE                      │  │
│                  (query.py / app.py)                      ▼  │
│                                                              │
│  User Question                                               │
│       │                                                      │
│       ▼                                                      │
│  [5. Query Embedding]  ← same model as indexing             │
│       │                                                      │
│       ▼                                                      │
│  [6. Similarity Search]  ← ChromaDB cosine search           │
│       │  Retrieve top-k chunks (default k=5)               │
│       ▼                                                      │
│  [7. Prompt Construction]                                    │
│       │  System prompt (grounding rules) +                  │
│       │  Context chunks with metadata +                     │
│       │  User question                                       │
│       ▼                                                      │
│  [8. LLM Generation]  ← Anthropic Claude                    │
│       │  Grounded answer + source citations                 │
│       ▼                                                      │
│  Answer + Sources displayed to user                         │
└─────────────────────────────────────────────────────────────┘
```

---

## Chunking Strategy

**Strategy chosen: Sentence-aware, word-count-bounded chunking**

### How it works
1. The page text is first split into individual sentences using NLTK's `sent_tokenize`.
2. Sentences are accumulated into a buffer until the total word count reaches **400 words** (configurable via `CHUNK_SIZE`).
3. When the limit is reached, the buffer is saved as a chunk, and the next chunk begins with the last **80 words** worth of sentences carried over (the overlap).
4. Each chunk stores its source `filename` and `page` number as metadata.

### Why sentence-aware over alternatives?

| Strategy | Problem |
|---|---|
| Fixed-size character split | Cuts mid-sentence → incomplete semantic units → confuses LLM |
| Fixed-size word split | Same issue, slightly better but still breaks sentences |
| Paragraph split | Paragraph lengths are wildly variable; some are too short, some too long |
| **Sentence-aware (chosen)** | Preserves semantic completeness, predictable size, configurable overlap |

The overlap (80 words ≈ 2–4 sentences) ensures that context around chunk boundaries is not lost — a concept discussed at the end of one chunk is also present at the start of the next.

---

## Embedding Model & Vector Database

### Embedding Model: `all-MiniLM-L6-v2`

- **Why:** A widely benchmarked sentence-transformer model that produces 384-dimensional vectors. It runs entirely locally (no API key, no cost, no latency to an external service) and achieves strong semantic retrieval quality for its size.
- **Batch processing:** All chunks are embedded in batches of 64, never one at a time.
- **Normalisation:** Vectors are L2-normalised so cosine similarity equals dot product — ChromaDB's HNSW index operates in cosine space for best accuracy.

### Vector Database: ChromaDB

- **Why:** ChromaDB is an embedded, file-backed vector store with a clean Python API, no server setup required, and native support for metadata filtering. It persists to disk automatically (`PersistentClient`) so the index survives restarts without re-indexing.
- **Alternatives considered:** FAISS requires manual serialisation; Qdrant and Weaviate require a running server — overkill for a local project.
- **Separation of concerns:** `ingest.py` (indexing) and `query.py` (retrieval) are completely separate entry points. The index is built once; the query loop reads it without modifying it.

---

## Project Structure

```
rag-qa-bot/
├── data/                   ← Your document collection (PDF, TXT, DOCX)
│   ├── document1.pdf
│   ├── document2.txt
│   └── ...
├── src/
│   ├── ingest.py           ← Indexing pipeline (run once)
│   ├── query.py            ← CLI Q&A bot
│   └── app.py              ← Streamlit web UI (bonus)
├── chroma_store/           ← Auto-generated by ingest.py (git-ignored)
├── .env.example            ← Template for environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/rag-qa-bot.git
cd rag-qa-bot
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your documents
Place 4–5 documents (PDF, TXT, or DOCX) inside the `data/` folder.

### 5. Set up environment variables
```bash
cp .env.example .env
# Open .env and add your Anthropic API key
```

### 6. Build the index (run once)
```bash
python src/ingest.py
```
You should see progress bars for chunking, embedding, and storing. This creates the `chroma_store/` directory.

To force a full re-index (e.g. after adding new documents):
```bash
python src/ingest.py --force
```

### 7. Start the Q&A bot

**Option A — CLI (required):**
```bash
python src/query.py
```

**Option B — Web UI (bonus):**
```bash
streamlit run src/app.py
```
Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | ✅ Yes | Your Anthropic API key from [console.anthropic.com](https://console.anthropic.com) |

⚠️ **Never commit your actual `.env` file.** It is listed in `.gitignore`. Only `.env.example` (with a placeholder) is committed.

---

## Example Queries

| # | Question | Expected Answer Theme |
|---|---|---|
| 1 | "What is the main topic of [document name]?" | High-level summary of that document |
| 2 | "What are the key steps in the process described?" | Step-by-step explanation with citations |
| 3 | "What does the author say about [specific concept]?" | Direct reference to relevant section |
| 4 | "Compare the approaches mentioned in the documents." | Cross-document synthesis with sources |
| 5 | "What limitations or challenges are discussed?" | Specific limitations from source material |
| 6 | "What is the capital of Mars?" *(unanswerable)* | "I could not find an answer in the provided documents." |

*(Update with questions specific to your actual documents.)*

---

## Known Limitations

| Limitation | Reason |
|---|---|
| **Scanned PDFs not supported** | PyMuPDF extracts text layer only; scanned images require OCR (e.g. Tesseract). |
| **Very large documents slow to index** | Embedding is CPU-bound on `all-MiniLM-L6-v2`; a GPU would significantly speed this up. |
| **No conversation memory** | Each question is answered independently; there is no multi-turn context carried between queries. |
| **Table and figure data lost** | PDF tables are often extracted as unformatted text; structured data may not retrieve well. |
| **Retrieval quality degrades for vague queries** | Short or ambiguous questions may not match the right chunks; providing more detail in the question helps. |
| **Top-k is a fixed heuristic** | Retrieving too few chunks may miss relevant content; too many introduces noise. The default of 5 is a reasonable trade-off. |

---

*Built with ❤️ for the Bookxpert AI Intern Technical Evaluation.*
