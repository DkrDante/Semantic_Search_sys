"""engine.py — Core ML/search/cache logic for the 20 Newsgroups semantic search system.

This module is responsible for:
- Loading and preprocessing the 20 Newsgroups dataset.
- Computing document embeddings via sentence-transformers.
- Indexing documents into a ChromaDB ephemeral vector store.
- Fitting a Gaussian Mixture Model (GMM) for fuzzy cluster assignment.
- Providing the SemanticCache class for in-memory query caching.
- Exposing a search pipeline function used by FastAPI routes.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import chromadb
import numpy as np
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)

MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

K_CLUSTERS: int = 15

SIMILARITY_THRESHOLD: float = 0.82

TOP_K_RESULTS: int = 5

COLLECTION_NAME: str = "newsgroups"


def _strip_post(raw: str) -> str:
    """Strip headers, quoted lines, and footers from a raw newsgroup post.

    This replicates the ``remove=("headers", "footers", "quotes")`` behaviour
    of ``fetch_20newsgroups`` but operates on raw text files from the local
    dataset archive.

    Processing steps:
    1. **Header removal** — Skip everything up to (and including) the first
       blank line (the RFC-2822 header/body separator).
    2. **Quote removal** — Drop lines that are attributed quotations, i.e.
       lines starting with ``>``, ``->`` or ``In article``.
    3. **Footer removal** — Stop at common signature delimiters such as
       ``-- ``, ``---``, or ``___``.

    Args:
        raw: Full raw text of a single newsgroup post.

    Returns:
        Cleaned body text with headers, footers, and quoted blocks removed.
    """
    parts = raw.split("\n\n", 1)
    body = parts[1] if len(parts) > 1 else parts[0]

    QUOTE_PREFIXES = (">", "->", "In article", "wrote:", "writes:")
    SIG_DELIMITERS = ("-- ", "---", "___", "= = =")

    cleaned_lines: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped in SIG_DELIMITERS or stripped.startswith("-- "):
            break
        if any(stripped.startswith(p) for p in QUOTE_PREFIXES):
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def load_newsgroups(
    dataset_root: str | None = None,
) -> tuple[list[str], list[str]]:
    """Load and preprocess the 20 Newsgroups dataset from the local archive.

    Reads the extracted ``20_newsgroups/`` folder tree (one sub-folder per
    newsgroup, each containing numbered post files). Falls back to
    ``sklearn.datasets.fetch_20newsgroups`` if the local folder is not found.

    Applies :func:`_strip_post` to remove headers, quoted reply lines, and
    signature footers so embeddings capture post *content* only.

    Args:
        dataset_root: Absolute path to the ``20_newsgroups`` parent directory.
            Defaults to ``<this file's parent>/twenty+newsgroups/20_newsgroups``.

    Returns:
        A tuple of ``(documents, ids)`` where ``documents`` is a list of
        cleaned post strings and ``ids`` is a list of unique string ids.
    """
    import os

    if dataset_root is None:
        dataset_root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "twenty+newsgroups",
            "20_newsgroups",
        )

    if not os.path.isdir(dataset_root):
        logger.warning(
            "Local dataset not found at %s — falling back to sklearn downloader.",
            dataset_root,
        )
        from sklearn.datasets import fetch_20newsgroups as _fetch
        dataset = _fetch(subset="all", remove=("headers", "footers", "quotes"), shuffle=False)
        documents: list[str] = []
        ids: list[str] = []
        for idx, text in enumerate(dataset.data):  # type: ignore[attr-defined]
            cleaned = text.strip()
            if len(cleaned) >= 20:
                documents.append(cleaned)
                ids.append(str(idx))
        logger.info("Loaded %d documents (sklearn fallback).", len(documents))
        return documents, ids

    logger.info("Loading 20 Newsgroups from local path: %s", dataset_root)
    documents = []
    ids = []
    global_idx = 0

    for group_name in sorted(os.listdir(dataset_root)):
        group_path = os.path.join(dataset_root, group_name)
        if not os.path.isdir(group_path):
            continue
        for fname in sorted(os.listdir(group_path)):
            fpath = os.path.join(group_path, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
            except OSError:
                continue

            cleaned = _strip_post(raw)
            if len(cleaned) < 20:
                global_idx += 1
                continue

            documents.append(cleaned)
            ids.append(str(global_idx))
            global_idx += 1

    logger.info(
        "Loaded %d documents from local newsgroups folder (%d total files scanned).",
        len(documents),
        global_idx,
    )
    return documents, ids


def get_embeddings(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 128,
    show_progress: bool = False,
) -> np.ndarray:
    """Encode a list of texts into L2-normalised embedding vectors.

    Args:
        texts: List of strings to encode.
        model: A loaded SentenceTransformer instance.
        batch_size: Number of texts per encoding batch.
        show_progress: Whether to display a progress bar.

    Returns:
        Float32 numpy array of shape ``(len(texts), embedding_dim)``.
        Rows are L2-normalised so that dot-product == cosine similarity.
    """
    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


def fit_gmm(embeddings: np.ndarray, n_components: int = K_CLUSTERS) -> GaussianMixture:
    """Fit a Gaussian Mixture Model on document embeddings.

    Args:
        embeddings: Float32 array of shape ``(n_docs, dim)``.
        n_components: Number of Gaussian components (clusters).

    Returns:
        A fitted ``GaussianMixture`` instance.
    """
    logger.info("Fitting GMM with %d components …", n_components)
    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="diag",
        max_iter=200,
        n_init=3,
        random_state=42,
    )
    gmm.fit(embeddings)
    logger.info("GMM converged: %s", gmm.converged_)
    return gmm


def assign_clusters(
    gmm: GaussianMixture, embeddings: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute soft cluster assignments for a batch of embeddings.

    Args:
        gmm: A fitted GaussianMixture model.
        embeddings: Float32 array of shape ``(n, dim)``.

    Returns:
        A tuple ``(dominant_clusters, probabilities)`` where
        ``dominant_clusters`` is an int array of shape ``(n,)`` holding
        the argmax cluster per row, and ``probabilities`` is a float array
        of shape ``(n, K)`` with the full posterior distribution.
    """
    probabilities: np.ndarray = gmm.predict_proba(embeddings)
    dominant_clusters: np.ndarray = probabilities.argmax(axis=1)
    return dominant_clusters, probabilities


def find_fuzzy_boundary_documents(
    documents: list[str],
    probabilities: np.ndarray,
    top_n: int = 5,
    margin: float = 0.10,
) -> list[dict[str, Any]]:
    """Identify documents that sit near a fuzzy cluster boundary.

    A boundary document is one where the top-2 GMM posteriors are within
    ``margin`` of each other — the model is nearly torn between two clusters.

    Args:
        documents: List of original post strings.
        probabilities: Float32 array of shape ``(n_docs, K)`` from GMM.
        top_n: Number of boundary documents to return.
        margin: Maximum allowed gap between the top-2 posteriors.

    Returns:
        A list of dicts, each containing:
        ``{"doc_index", "snippet", "cluster_a", "prob_a", "cluster_b", "prob_b"}``.
    """
    results: list[dict[str, Any]] = []
    for i, row in enumerate(probabilities):
        sorted_idx = np.argsort(row)[::-1]
        top_a, top_b = int(sorted_idx[0]), int(sorted_idx[1])
        prob_a, prob_b = float(row[top_a]), float(row[top_b])
        if (prob_a - prob_b) <= margin:
            results.append(
                {
                    "doc_index": i,
                    "snippet": documents[i][:200],
                    "cluster_a": top_a,
                    "prob_a": round(prob_a, 4),
                    "cluster_b": top_b,
                    "prob_b": round(prob_b, 4),
                }
            )
    results.sort(key=lambda x: x["prob_a"] - x["prob_b"])
    return results[:top_n]


@dataclass
class _CacheEntry:
    """Internal representation of a single cached query/result pair.

    Attributes:
        query_text: The original natural-language query string.
        query_embedding: L2-normalised query vector.
        result: The search result payload returned to the client.
        dominant_cluster: The GMM argmax cluster for this query.
        timestamp: UNIX timestamp of when this entry was inserted.
    """

    query_text: str
    query_embedding: np.ndarray
    result: dict[str, Any]
    dominant_cluster: int
    timestamp: float = field(default_factory=time.time)


class SemanticCache:
    """In-memory semantic cache backed by cosine similarity lookup.

    The cache stores ``(query_text, query_embedding, result, dominant_cluster)``
    tuples partitioned by dominant cluster. On lookup, it:

    1. Filters candidate entries to those sharing the *same dominant cluster*
       as the incoming query (reducing the search space).
    2. Computes cosine similarity between the incoming query embedding and
       each candidate entry's embedding. Because all embeddings are already
       L2-normalised, cosine similarity equals the dot product.
    3. Returns a hit dict containing the cached result, the original query
       text, and the similarity score if the best match exceeds threshold τ.

    Attributes:
        threshold: Similarity threshold τ for cache hits.
        hit_count: Total cache hits since last reset.
        miss_count: Total cache misses since last reset.
    """

    def __init__(self, threshold: float = SIMILARITY_THRESHOLD) -> None:
        """Initialise the cache.

        Args:
            threshold: Cosine-similarity threshold τ. Queries whose best
                match exceeds this value are considered cache hits.
        """
        self.threshold: float = threshold
        self.hit_count: int = 0
        self.miss_count: int = 0
        self._store: dict[int, list[_CacheEntry]] = {}

    def lookup(
        self,
        query_embedding: np.ndarray,
        dominant_cluster: int,
    ) -> dict[str, Any] | None:
        """Search the cache for a semantically similar previous query.

        Args:
            query_embedding: L2-normalised float32 vector for the new query.
            dominant_cluster: The GMM argmax cluster for the new query,
                used to narrow the search space.

        Returns:
            A dict with keys ``cached_result``, ``matched_query``, and
            ``similarity_score`` if a hit is found, else ``None``.
        """
        candidates = self._store.get(dominant_cluster, [])
        if not candidates:
            self.miss_count += 1
            return None

        embeddings_matrix = np.stack(
            [entry.query_embedding for entry in candidates], axis=0
        )
        similarities: np.ndarray = embeddings_matrix @ query_embedding

        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])

        if best_sim >= self.threshold:
            self.hit_count += 1
            logger.debug("Cache HIT (sim=%.4f, cluster=%d)", best_sim, dominant_cluster)
            return {
                "cached_result": candidates[best_idx].result,
                "matched_query": candidates[best_idx].query_text,
                "similarity_score": round(best_sim, 6),
            }

        self.miss_count += 1
        logger.debug(
            "Cache MISS (best_sim=%.4f < τ=%.4f, cluster=%d)",
            best_sim,
            self.threshold,
            dominant_cluster,
        )
        return None

    def insert(
        self,
        query_text: str,
        query_embedding: np.ndarray,
        result: dict[str, Any],
        dominant_cluster: int,
    ) -> None:
        """Insert a new entry into the cache.

        Args:
            query_text: The original natural-language query string.
            query_embedding: L2-normalised float32 vector.
            result: The search result payload to cache.
            dominant_cluster: GMM argmax cluster for this query.
        """
        entry = _CacheEntry(
            query_text=query_text,
            query_embedding=query_embedding,
            result=result,
            dominant_cluster=dominant_cluster,
        )
        bucket = self._store.setdefault(dominant_cluster, [])
        bucket.append(entry)
        logger.debug("Cache INSERT (cluster=%d, bucket_size=%d)", dominant_cluster, len(bucket))

    def reset(self) -> None:
        """Clear all cached entries and reset statistics."""
        self._store.clear()
        self.hit_count = 0
        self.miss_count = 0
        logger.info("SemanticCache reset.")

    @property
    def stats(self) -> dict[str, Any]:
        """Return current cache statistics.

        Returns:
            Dict with keys ``total_entries``, ``hit_count``, ``miss_count``,
            and ``hit_rate``.
        """
        total = self.hit_count + self.miss_count
        hit_rate = self.hit_count / total if total > 0 else 0.0
        total_entries = sum(len(v) for v in self._store.values())
        return {
            "total_entries": total_entries,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": round(hit_rate, 4),
        }


class SearchEngine:
    """Orchestrates data loading, indexing, clustering, and search.

    This class owns the ChromaDB collection, the SentenceTransformer model,
    the fitted GMM, and the SemanticCache. It is instantiated once at
    application startup and attached to ``app.state``.

    Attributes:
        model: The SentenceTransformer embedding model.
        collection: ChromaDB collection holding all document embeddings.
        gmm: The fitted GaussianMixture model.
        cache: The SemanticCache instance.
        documents: Full list of preprocessed document texts.
        doc_probabilities: Float32 array ``(n_docs, K)`` of GMM posteriors.
    """

    def __init__(self, threshold: float = SIMILARITY_THRESHOLD) -> None:
        """Initialise placeholders; call :meth:`build` to populate them.

        Args:
            threshold: Similarity threshold τ forwarded to SemanticCache.
        """
        self.model: SentenceTransformer | None = None
        self.collection: chromadb.Collection | None = None
        self.gmm: GaussianMixture | None = None
        self.cache: SemanticCache = SemanticCache(threshold=threshold)
        self.documents: list[str] = []
        self.doc_probabilities: np.ndarray | None = None

    def build(self) -> None:
        """Load data, compute embeddings, index into ChromaDB, fit GMM.

        This is the expensive initialisation step. On typical hardware it
        takes 3–10 minutes for the full ~18k-doc corpus. Call this once
        during application startup.
        """
        documents, ids = load_newsgroups()
        self.documents = documents

        logger.info("Loading embedding model '%s' …", MODEL_NAME)
        self.model = SentenceTransformer(MODEL_NAME)

        logger.info("Encoding %d documents …", len(documents))
        embeddings = get_embeddings(documents, self.model, show_progress=True)

        logger.info("Building ChromaDB collection …")
        client = chromadb.Client(Settings(anonymized_telemetry=False))
        self.collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        batch_size = 1000
        for start in range(0, len(documents), batch_size):
            end = min(start + batch_size, len(documents))
            self.collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=embeddings[start:end].tolist(),
            )
            logger.info("Indexed %d/%d documents.", end, len(documents))

        self.gmm = fit_gmm(embeddings, n_components=K_CLUSTERS)
        _, self.doc_probabilities = assign_clusters(self.gmm, embeddings)

        logger.info("SearchEngine build complete.")

    def query(
        self,
        query_text: str,
        top_k: int = TOP_K_RESULTS,
    ) -> dict[str, Any]:
        """Execute the full query pipeline.

        Steps:
        1. Embed the query text.
        2. Assign the query to its dominant GMM cluster.
        3. Check the SemanticCache (narrowed by cluster).
        4. On cache miss: run vector search in ChromaDB, build result,
           populate the cache.
        5. Return the result dict and cache-hit metadata.

        The response always contains:
        - ``query``: original query text
        - ``cache_hit``: bool
        - ``matched_query``: the stored query that triggered the hit (None on miss)
        - ``similarity_score``: cosine similarity to matched query (None on miss)
        - ``result``: top document snippet
        - ``dominant_cluster``: GMM argmax cluster index

        Args:
            query_text: The raw user query string.
            top_k: Number of top documents to return on a cache miss.

        Returns:
            A dict conforming to the POST /query response schema.

        Raises:
            RuntimeError: If the engine has not been built yet.
        """
        if self.model is None or self.collection is None or self.gmm is None:
            raise RuntimeError("SearchEngine.build() has not been called.")

        query_embedding: np.ndarray = get_embeddings([query_text], self.model)[0]

        query_proba: np.ndarray = self.gmm.predict_proba(
            query_embedding.reshape(1, -1)
        )[0]
        dominant_cluster = int(query_proba.argmax())

        cache_hit = self.cache.lookup(query_embedding, dominant_cluster)
        if cache_hit is not None:
            payload = dict(cache_hit["cached_result"])
            payload["query"] = query_text
            payload["cache_hit"] = True
            payload["matched_query"] = cache_hit["matched_query"]
            payload["similarity_score"] = cache_hit["similarity_score"]
            payload["dominant_cluster"] = dominant_cluster
            return payload

        search_results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "distances"],
        )

        result_docs = search_results["documents"][0]   # type: ignore[index]
        result_dists = search_results["distances"][0]  # type: ignore[index]

        top_snippet = result_docs[0][:300] if result_docs else ""

        hits = [
            {
                "rank": rank + 1,
                "snippet": doc[:300],
                "distance": round(float(dist), 6),
                "similarity": round(1.0 - float(dist), 6),
            }
            for rank, (doc, dist) in enumerate(zip(result_docs, result_dists))
        ]

        payload = {
            "query": query_text,
            "cache_hit": False,
            "matched_query": None,
            "similarity_score": None,
            "result": top_snippet,
            "dominant_cluster": dominant_cluster,
            "cluster_probabilities": {
                str(i): round(float(p), 4) for i, p in enumerate(query_proba)
            },
            "results": hits,
        }

        self.cache.insert(query_text, query_embedding, payload, dominant_cluster)
        return payload

    def get_fuzzy_boundary_documents(
        self, top_n: int = 5, margin: float = 0.10
    ) -> list[dict[str, Any]]:
        """Return documents that sit near a fuzzy cluster boundary.

        Args:
            top_n: Number of boundary documents to return.
            margin: Maximum gap between top-2 posteriors to qualify.

        Returns:
            List of boundary document dicts; see
            :func:`find_fuzzy_boundary_documents` for the field schema.

        Raises:
            RuntimeError: If the engine has not been built yet.
        """
        if self.doc_probabilities is None:
            raise RuntimeError("SearchEngine.build() has not been called.")
        return find_fuzzy_boundary_documents(
            self.documents, self.doc_probabilities, top_n=top_n, margin=margin
        )
