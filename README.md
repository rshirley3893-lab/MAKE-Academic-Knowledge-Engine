# MAKE — My Academic Knowledge Engine

[![Python 3.11](https://img.shields.io/badge/Python-3.11-0a0a0a?style=flat-square)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20SSE-0a0a0a?style=flat-square)](https://fastapi.tiangolo.com/)
[![PostgreSQL pgvector](https://img.shields.io/badge/PostgreSQL-pgvector%200.8-0a0a0a?style=flat-square)](https://github.com/pgvector/pgvector)
[![Docker Compose](https://img.shields.io/badge/Docker-Containerized-0a0a0a?style=flat-square)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-4b5563?style=flat-square)](LICENSE)

**MAKE** is a containerized Hybrid RAG service for technical and academic documents built with **FastAPI**, **PostgreSQL (`pgvector`)**, **Docling**, and **Docker**. It ingests multi-format course materials without duplicates, runs single-query SQL **Reciprocal Rank Fusion (RRF)** with local cross-encoder reranking, and compiles cited multi-page answers—complete with rendered **Mermaid** diagrams, **KaTeX** equations, and tables—into **PDF** and **DOCX** files at **$0 infrastructure cost**.

[Project Showcase](https://rshirley3893-lab.github.io/MAKE-Academic-Knowledge-Engine/) · [Sample Exported PDF](docs/sample_output.pdf) · [Benchmark Report](eval/results/benchmark_report.json)

---

## Live Walkthrough

<!-- After pushing, open README.md on GitHub -> Edit -> drag-and-drop docs/demo.mp4 here to replace this line with GitHub's native inline video player. -->
> Demo walkthrough video: [`docs/demo.mp4`](docs/demo.mp4)

![MAKE Workspace Interface](docs/ui-main.png)

---

## Key Engineering Highlights

- **Idempotent Multi-Format Ingestion:** Streaming **SHA-256** content hashing guarantees `0%` duplicate writes across re-uploads (`PDF`, `DOCX`, `PPTX`, `XLSX`, images, `MD`, `TXT`).
- **Layout-Aware Parsing & Parent-Child Packing:** Uses **Docling** (`PyPdfiumDocumentBackend`, non-OCR fast path with automatic scanned-PDF fallback) and section packing to merge fragmented headings into dense parent context windows (`~1:5` parent-to-child ratio).
- **Unified PostgreSQL Hybrid Retrieval (`pgvector` + SQL RRF):** Stores 16-bit quantized **`halfvec(1024)`** embeddings (`BAAI/bge-m3`, cutting vector index RAM by 50%) alongside native PostgreSQL `tsvector` GIN full-text search, fused in one SQL CTE transaction using `hnsw.iterative_scan = relaxed_order`.
- **37x Faster CPU Reranking:** Scores compact child spans with `cross-encoder/ms-marco-MiniLM-L-6-v2` while returning full parent sections for synthesis—reducing reranked end-to-end p50 latency from `19.2 s` to `512.9 ms`.
- **Resilient Cost-Zero LLM Routing & Exports:** Streams via SSE with automatic transient retry and failover (**Gemini Flash** -> **Groq** -> **Ollama**), atomic PostgreSQL session persistence, rendered Mermaid diagrams, KaTeX math, and 1-click **PDF / DOCX** export.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Async Ingestion Pipeline"]
        A["Multi-Format Upload<br/>PDF · DOCX · PPTX · Img"] --> B["SHA-256 Gate<br/>0% Duplicate Writes"]
        B --> C["Docling Parser<br/>Non-OCR Fast Path"]
        C --> D["Parent-Child Chunker<br/>Packed Sections"]
        D --> E["BGE-M3 Local Encoder<br/>halfvec(1024)"]
    end

    subgraph Storage["PostgreSQL 17 + pgvector 0.8"]
        F[("parent_chunks<br/>Full Sections + Provenance")]
        G[("child_chunks<br/>halfvec HNSW + tsvector GIN")]
    end

    subgraph Retrieval["Online Hybrid Retrieval & Synthesis"]
        H["User Query + Mode<br/>Auto · Summary · Q&A · 3-4 Page"] --> I["Single-Query SQL RRF<br/>HNSW Cosine + GIN Lexical"]
        I --> J["MiniLM Cross-Encoder<br/>Child-Level Rerank"]
        J --> K["Parent Context Expansion"]
        K --> L["LLM Router<br/>Gemini -> Groq -> Ollama"]
        L --> M["SSE UI + Mermaid + KaTeX<br/>Export PDF / DOCX"]
    end

    E --> F
    E --> G
    G --> I
    F --> K
```

---

## Quick Start (Docker Compose)

```bash
# 1. Clone the repository and configure free-tier API keys
git clone https://github.com/rshirley3893-lab/MAKE-Academic-Knowledge-Engine.git
cd MAKE-Academic-Knowledge-Engine
cp .env.example .env
# Add GEMINI_API_KEY and/or GROQ_API_KEY in .env (or point OLLAMA_BASE_URL to local Ollama)

# 2. Build and launch PostgreSQL (pgvector) + FastAPI
docker compose up -d --build

# 3. Access the UI and OpenAPI docs
# Workspace UI: http://localhost:8000
# Swagger Docs: http://localhost:8000/docs
```

---

## Reproduce the Retrieval Benchmark

```bash
docker compose exec api python eval/benchmark.py \
  --dataset eval/golden_qa.jsonl \
  --project-id 1 \
  --rerank-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --rerank-field child_text \
  --rerank-max-len 512 \
  --rerank-pool 12 \
  --repeats 3
```

---

## Project Structure

```text
├── app/
│   ├── api/            # Async FastAPI routes (health, sessions, background ingest, SSE query, export)
│   ├── generation/     # Multi-provider LLM router (Gemini/Groq/Ollama) + PDF/DOCX diagram exporter
│   ├── ingestion/      # SHA-256 hasher, Docling fast multi-format parser, parent-packing chunker
│   ├── retrieval/      # Local BGE-M3 halfvec embedder, single-query SQL RRF, MiniLM reranker
│   ├── static/         # Minimalist workspace UI (SSE streaming, Mermaid rendering, KaTeX math)
│   └── main.py         # Application lifespan and router registration
├── db/init.sql         # PostgreSQL schema (halfvec HNSW, GIN tsvector, sessions, graph tables)
├── eval/               # Golden dataset generator, ablation benchmark script, and JSON report
├── docs/               # GitHub Pages showcase, demo video, UI screenshot, and sample PDF export
├── Dockerfile
└── docker-compose.yml
```

---

## License

Released under the [MIT License](LICENSE).
