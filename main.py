"""main.py — FastAPI application for 20 Newsgroups semantic search.

Endpoints:
    POST /query            — Embed query → cache check → (miss) vector search
                             → cluster assign → cache update → return JSON.
    GET  /cache/stats      — Return hit/miss counts and hit_rate.
    DELETE /cache          — Reset the in-memory cache and stats.
    GET  /fuzzy-boundary   — Return documents near a GMM cluster boundary.

The :class:`engine.SearchEngine` instance is created once at startup and
stored on ``app.state.engine`` so all requests share the same object.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from engine import SIMILARITY_THRESHOLD, TOP_K_RESULTS, SearchEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI lifespan context manager.

    Builds the :class:`~engine.SearchEngine` before the server starts
    accepting requests and cleans up on shutdown.

    Args:
        app: The FastAPI application instance.

    Yields:
        Nothing — brackets the server's active lifetime.
    """
    logger.info("Startup: initialising SearchEngine …")
    engine = SearchEngine(threshold=SIMILARITY_THRESHOLD)
    engine.build()
    app.state.engine = engine  # type: ignore[attr-defined]
    logger.info("Startup complete. Server is ready.")
    yield
    logger.info("Shutdown: releasing resources.")


app = FastAPI(
    title="20 Newsgroups Semantic Search",
    description=(
        "Semantic search over the 20 Newsgroups corpus using "
        "sentence-transformers embeddings, ChromaDB vector store, "
        "GMM fuzzy clustering and a cosine-similarity semantic cache."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    """Request body for POST /query.

    Attributes:
        query: The raw natural-language query string.
        top_k: Number of results to return.
    """

    query: str = Field(..., min_length=1, description="Natural-language search query.")
    top_k: int = Field(
        default=TOP_K_RESULTS,
        ge=1,
        le=20,
        description="Number of top documents to retrieve.",
    )


class QueryResult(BaseModel):
    """A single ranked document hit.

    Attributes:
        rank: 1-based rank position.
        snippet: First 300 characters of the document.
        distance: ChromaDB cosine distance (lower = more similar).
        similarity: 1 − distance.
    """

    rank: int
    snippet: str
    distance: float
    similarity: float


class QueryResponse(BaseModel):
    """Full response from POST /query.

    Attributes:
        query: The original query string echoed back.
        cache_hit: Whether the result was served from the semantic cache.
        matched_query: The previously cached query that triggered the hit.
            ``None`` on a cache miss.
        similarity_score: Cosine similarity between the incoming query and
            the matched cached query. ``None`` on a cache miss.
        result: Snippet of the top-ranked document.
        dominant_cluster: Index of the GMM component with highest posterior.
        cluster_probabilities: Full GMM posterior distribution over clusters.
        results: Full ranked list of matching documents.
    """

    query: str
    cache_hit: bool
    matched_query: Optional[str]
    similarity_score: Optional[float]
    result: str
    dominant_cluster: int
    cluster_probabilities: dict[str, float]
    results: list[QueryResult]


class CacheStatsResponse(BaseModel):
    """Response from GET /cache/stats.

    Attributes:
        total_entries: Total (query, result) pairs stored in the cache.
        hit_count: Total cache hits since last reset.
        miss_count: Total cache misses since last reset.
        hit_rate: hit_count / (hit_count + miss_count). 0.0 if no requests.
    """

    total_entries: int
    hit_count: int
    miss_count: int
    hit_rate: float


class FuzzyBoundaryDoc(BaseModel):
    """A single boundary-document record.

    Attributes:
        doc_index: Original row index in the document list.
        snippet: First 200 characters of the document text.
        cluster_a: Index of the highest-posterior GMM component.
        prob_a: Posterior probability for cluster_a.
        cluster_b: Index of the second-highest-posterior GMM component.
        prob_b: Posterior probability for cluster_b.
    """

    doc_index: int
    snippet: str
    cluster_a: int
    prob_a: float
    cluster_b: int
    prob_b: float


def _get_engine(request: Request) -> SearchEngine:
    """Extract the SearchEngine from app state.

    Args:
        request: The incoming HTTP request.

    Returns:
        The :class:`~engine.SearchEngine` instance stored on ``app.state``.

    Raises:
        HTTPException: 503 if the engine is not yet ready.
    """
    engine: SearchEngine | None = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not initialised.")
    return engine


@app.post("/query", response_model=QueryResponse, summary="Semantic search query")
async def query_endpoint(body: QueryRequest, request: Request) -> Any:
    """Execute a semantic search query.

    Embed the query → check the SemanticCache (cluster-narrowed cosine
    similarity) → on cache miss, run vector search in ChromaDB and assign
    GMM cluster → insert into cache → return response.

    On a **cache hit** the response includes ``matched_query`` (the original
    cached phrasing) and ``similarity_score`` (cosine distance to it).
    On a **cache miss** both fields are ``null``.

    Args:
        body: Parsed :class:`QueryRequest` with the query string and ``top_k``.
        request: The raw FastAPI request (used to access ``app.state``).

    Returns:
        A :class:`QueryResponse` with ranked results and cache metadata.

    Raises:
        HTTPException: 500 on any internal engine error.
    """
    engine = _get_engine(request)
    try:
        result: dict[str, Any] = engine.query(body.query, top_k=body.top_k)
    except Exception as exc:
        logger.exception("Query pipeline failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return result


@app.get(
    "/cache/stats",
    response_model=CacheStatsResponse,
    summary="Semantic cache statistics",
)
async def cache_stats(request: Request) -> Any:
    """Return current hit/miss counts and the effective hit rate.

    Args:
        request: The raw FastAPI request (used to access ``app.state``).

    Returns:
        A :class:`CacheStatsResponse` with cache performance metrics.
    """
    engine = _get_engine(request)
    return engine.cache.stats


@app.delete("/cache", summary="Reset semantic cache")
async def reset_cache(request: Request) -> JSONResponse:
    """Reset the in-memory semantic cache and all statistics.

    Clears every stored ``(query_text, query_embedding, result, dominant_cluster)``
    tuple and resets hit/miss counters to zero.

    Args:
        request: The raw FastAPI request (used to access ``app.state``).

    Returns:
        JSON confirmation message.
    """
    engine = _get_engine(request)
    engine.cache.reset()
    return JSONResponse(content={"message": "Semantic cache cleared successfully."})


@app.get(
    "/fuzzy-boundary",
    response_model=list[FuzzyBoundaryDoc],
    summary="Retrieve fuzzy cluster boundary documents",
)
async def fuzzy_boundary(
    request: Request, top_n: int = 5, margin: float = 0.10
) -> Any:
    """Return documents that sit near a GMM cluster boundary.

    These are posts whose top-2 GMM posteriors are within ``margin`` of each
    other — the model cannot confidently assign them to a single cluster.

    Args:
        request: The raw FastAPI request (used to access ``app.state``).
        top_n: Maximum number of boundary documents to return.
        margin: Maximum allowed gap between the top-2 GMM posteriors.

    Returns:
        A list of :class:`FuzzyBoundaryDoc` records ordered by ambiguity.

    Raises:
        HTTPException: 500 on any internal engine error.
    """
    engine = _get_engine(request)
    try:
        docs = engine.get_fuzzy_boundary_documents(top_n=top_n, margin=margin)
    except Exception as exc:
        logger.exception("Fuzzy boundary search failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return docs
