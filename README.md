# Newsgroups Semantic Search Engine

> A production-grade semantic search system over the **20 Newsgroups** corpus (~20k posts), built with FastAPI, ChromaDB, sentence-transformers, and Gaussian Mixture Model fuzzy clustering — featuring a hand-written in-memory semantic cache.

**Author:** Yashvardhan Singh · [@dkrdante](https://github.com/dkrdante)

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Core Design Decisions](#core-design-decisions)
   - [Why GMM over K-Means?](#why-gmm-over-k-means)
   - [Why K = 15?](#why-k--15)
   - [The Similarity Threshold τ](#the-similarity-threshold-τ)
   - [The Fuzzy Boundary](#the-fuzzy-boundary)
5. [API Reference](#api-reference)
6. [Getting Started](#getting-started)
   - [Local Setup](#local-setup)
   - [Docker](#docker)
7. [Request & Response Examples](#request--response-examples)

---

## Overview

This system indexes the 20 Newsgroups dataset into a **ChromaDB ephemeral vector store** using [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings. Queries travel through a five-stage pipeline:

```
Raw query
   │
   ▼
[1] Embed (MiniLM-L6-v2, L2-normalised)
   │
   ▼
[2] GMM cluster assignment (dominant_cluster + full posterior)
   │
   ▼
[3] SemanticCache lookup (cluster-narrowed cosine similarity vs τ)
   ├── HIT  → return cached result immediately
   │
   └── MISS ▼
[4] ChromaDB vector search (ANN over HNSW index)
   │
   ▼
[5] Cache insert → JSON response
```

All state — model, collection, GMM, cache — lives entirely in Python process memory. **No Redis. No external middleware. Zero external dependencies at runtime beyond pip packages.**

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                     FastAPI (main.py)                    │
│                                                          │
│  POST /query  ─────────────────────────────────────────┐ │
│  GET  /cache/stats                                     │ │
│  DELETE /cache                                         │ │
│  GET  /fuzzy-boundary                                  │ │
└────────────────────────────────────────────────────────┼─┘
                                                         │
                                                         ▼
┌──────────────────────────────────────────────────────────┐
│                    SearchEngine (engine.py)              │
│                                                          │
│  ┌─────────────────┐   ┌──────────────┐                 │
│  │ SentenceTransf. │   │  ChromaDB    │                 │
│  │ all-MiniLM-L6-v2│   │  (ephemeral) │                 │
│  └────────┬────────┘   └──────┬───────┘                 │
│           │                   │                         │
│  ┌────────▼────────┐   ┌──────▼───────┐                 │
│  │  GaussianMixture│   │ SemanticCache│                 │
│  │   K=15, diag    │   │  (in-memory) │                 │
│  └─────────────────┘   └──────────────┘                 │
└──────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
pipeline/
├── engine.py              
├── main.py                
├── requirements.txt       
├── Dockerfile             
└── twenty+newsgroups/
    └── 20_newsgroups/     
        ├── alt.atheism/
        ├── comp.graphics/
        ├── sci.space/
        ├── talk.politics.guns/
        └── ...            
```

**Separation of concerns:**

| File | Responsibility |
|---|---|
| `engine.py` | Data loading, embedding, GMM fitting, `SemanticCache` class, `SearchEngine` class |
| `main.py` | HTTP layer only — routes, Pydantic schemas, lifespan startup/shutdown |

---

## Core Design Decisions

### Why GMM over K-Means?

K-Means performs **hard assignment** — every document belongs to exactly one cluster. Newsgroup posts frequently straddle multiple topics. A post discussing *"the ethics of arming space stations"* is simultaneously about `sci.space` and `talk.politics.guns`. K-Means forces a binary decision; GMM gives it a **probability distribution across all clusters**, capturing that natural ambiguity.

GMM models:

```
P(cluster_k | document_i) = π_k · N(embedding_i | μ_k, Σ_k)
                            ─────────────────────────────────
                                  Σ_j π_j · N(...)
```

Every document gets a vector `[p₀, p₁, ..., p₁₄]` summing to 1.

### Why K = 15?

The dataset has 20 nominal newsgroup labels, but several are semantically near-twin pairs:

| Overlapping pair | Justification for merging |
|---|---|
| `comp.sys.ibm.pc.hardware` + `comp.sys.mac.hardware` | Nearly identical hardware discussion vocabulary |
| `talk.politics.guns` + `talk.politics.mideast` + `talk.politics.misc` | High lexical overlap on "government", "rights", "war" |
| `rec.sport.baseball` + `rec.sport.hockey` | Sports vocabulary bleeds across |
| `sci.electronics` + `comp.graphics` | Technical/engineering overlap |
| `soc.religion.christian` + `talk.religion.misc` | Religion vocabulary overlap |

Collapsing these natural overlaps into 15 GMM components yields **more stable cluster boundaries** than forcing 20 components to artificially separate nearly-identical topics.

### The Similarity Threshold τ

`τ` is the single most important tunable in the `SemanticCache`. It controls when a cached result is returned instead of a fresh vector search.

```
Cosine Similarity (new query vs cached query)
         ┌──────────────────────────────────────────────────────────────┐
         │                                              τ               │
  0.0 ───┼──────────────────────────────────────────── │ ──────────── 1.0
         │  Always MISS                                 │  Always HIT  │
         └──────────────────────────────────────────────┴──────────────┘
```

| τ Value | Mode | Behaviour | Risk |
|---|---|---|---|
| **0.95** | Conservative | Only near-identical phrasing reuses a cached answer | Low hit rate, maximum precision |
| **0.82** | Balanced *(default)* | Paraphrase-style queries share a cached result | Good tradeoff |
| **0.75** | Aggressive | "How to fix a flat tire" === "Bike repair tips" | **Semantic drift** — user gets a result that is *close but not correct* |

Default: **τ = 0.82**, set in `SIMILARITY_THRESHOLD` at the top of `engine.py`. Change it for your use case — no other code needs to change.

### The Fuzzy Boundary

The `/fuzzy-boundary` endpoint surfaces the most ambiguous documents — posts where the GMM's top-2 posteriors are within a configurable `margin` of each other.

**Example of a true boundary document:**

> *"Re: Should space stations be equipped with defensive weapons?"*
>
> - `cluster_a = 9` (sci.space) — `prob_a = 0.4421`
> - `cluster_b = 3` (talk.politics.guns) — `prob_b = 0.4318`
> - Gap = 0.0103 → strongly ambiguous

This proves the GMM is doing real semantic work, not just memorising labels. An equivalent K-Means run would hard-assign this post to one cluster and silently discard the political dimension.

---

## API Reference

### `POST /query`

Execute a semantic search query.

**Request body:**
```json
{
  "query": "atheism and the existence of god",
  "top_k": 5
}
```

**Response:**
```json
{
  "query": "atheism and the existence of god",
  "cache_hit": false,
  "dominant_cluster": 7,
  "cluster_probabilities": {
    "0": 0.0012, "1": 0.0031, "7": 0.6814, "...":" ..."
  },
  "results": [
    {
      "rank": 1,
      "snippet": "I find the ontological argument for God's existence ...",
      "distance": 0.187432,
      "similarity": 0.812568
    }
  ]
}
```

---

### `GET /cache/stats`

Return cache performance metrics.

**Response:**
```json
{
  "hits": 42,
  "misses": 118,
  "total": 160,
  "hit_rate": 0.2625,
  "threshold_tau": 0.82,
  "total_entries": 118
}
```

---

### `DELETE /cache`

Wipe all cached entries and reset counters.

**Response:**
```json
{ "message": "Semantic cache cleared successfully." }
```

---

### `GET /fuzzy-boundary`

Return documents near a GMM cluster boundary.

**Query params:** `top_n` (default `5`), `margin` (default `0.10`)

**Response:**
```json
[
  {
    "doc_index": 8312,
    "snippet": "Re: Should space stations be equipped with defensive weapons ...",
    "cluster_a": 9,
    "prob_a": 0.4421,
    "cluster_b": 3,
    "prob_b": 0.4318
  }
]
```

---

## Getting Started

### Local Setup

**Prerequisites:** Python 3.11+

```bash
# 1. Clone / navigate to the project
cd pipeline

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the server
uvicorn main:app --host 0.0.0.0 --port 8000
```

> ⏱ **Startup time:** The server runs a one-time build on launch — loading ~20k posts, encoding them with MiniLM-L6-v2, indexing into ChromaDB, and fitting the GMM. Expect **5–10 minutes** on CPU. Subsequent requests are fast.

Browse the interactive docs at `http://localhost:8000/docs`.

---

### Docker

```bash
# Build
docker build -t newsgroups-search .

# Run
docker run -p 8000:8000 newsgroups-search
```

The dataset folder (`twenty+newsgroups/`) is baked into the image at build time via the `COPY` instruction — no volume mounts required.

---

## Request & Response Examples

**First query — cache miss:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "How do I configure X Window System?"}'
```

**Same query rephrased — cache hit (τ = 0.82):**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Setting up XWindows display on Linux"}'
# Response will include: "cache_hit": true
```

**Check cache stats:**
```bash
curl http://localhost:8000/cache/stats
```

**Find the most ambiguous documents:**
```bash
curl "http://localhost:8000/fuzzy-boundary?top_n=3&margin=0.05"
```

**Reset the cache:**
```bash
curl -X DELETE http://localhost:8000/cache
```

---

*Built by [Yashvardhan Singh](https://github.com/dkrdante) · 2026*
# Semantic_Search_sys
