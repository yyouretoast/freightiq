import contextlib
import functools
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

import config
from rag.reranker import get_embed_model, rerank_documents
from rag.utils import format_carrier_document

logger = logging.getLogger(__name__)

# Conversational stop words stripped from FTS5 queries to isolate domain tokens
STOP_WORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by",
    "from", "up", "about", "into", "over", "after", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "but", "and", "or", "if", "because", "as", "until", "while",
    "that", "this", "these", "those", "then", "so", "than", "too", "very",
    "can", "will", "just", "should", "now", "find", "show", "me", "we",
    "need", "give", "get", "what", "which", "who", "whom", "whose",
    "carrier", "carriers", "company", "companies", "located", "headquartered"
}

# Singletons and Thread Locks
_CHROMA_COLLECTION = None
_chroma_lock = threading.Lock()

@functools.lru_cache(maxsize=8)
def _ro_sqlite_uri(path: str) -> str:
    """Build an RFC 3986 percent-encoded read-only SQLite file URI."""
    return f"{Path(path).resolve().as_uri()}?mode=ro"


def reset_chroma_collection() -> None:
    """Clear the cached ChromaDB collection handle so the next lookup reconnects."""
    global _CHROMA_COLLECTION
    with _chroma_lock:
        _CHROMA_COLLECTION = None


def _is_collection_not_found_error(exc: Exception) -> bool:
    if type(exc).__name__ in {"NotFoundError", "InvalidCollectionException"}:
        return True
    msg = str(exc).lower()
    return "collection" in msg and ("does not exist" in msg or "not found" in msg)


def get_chroma_collection():
    global _CHROMA_COLLECTION
    if _CHROMA_COLLECTION is None:
        with _chroma_lock:
            if _CHROMA_COLLECTION is None:
                import chromadb

                client = chromadb.PersistentClient(path=config.CHROMA_PATH)
                _CHROMA_COLLECTION = client.get_collection(name=config.CHROMA_COLLECTION_NAME)
                logger.info(f"ChromaDB collection loaded: {_CHROMA_COLLECTION.count()} documents")
    return _CHROMA_COLLECTION

def fetch_carrier_by_dot(dot_number) -> dict | None:
    """Read-only single-carrier lookup by DOT number. Returns a plain dict or None.

    Shared accessor so tools that need one row (e.g. FMCSA verification) do not
    open ad-hoc connections beside the retrieval layer's read-only pattern.
    """
    if not os.path.exists(config.DB_PATH):
        return None
    conn = None
    try:
        conn = sqlite3.connect(_ro_sqlite_uri(config.DB_PATH), uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT carrier_name, mc_number, hq_state, safety_rating, years_operating "
            "FROM carriers WHERE dot_number = ? LIMIT 1",
            (str(dot_number),)
        ).fetchone()
        return dict(row) if row else None
    except Exception as e:
        logger.debug(f"Carrier lookup by DOT failed: {e}")
        return None
    finally:
        if conn:
            conn.close()

def sanitize_fts5_query(raw_query: str) -> str | None:
    """
    Extracts alphanumeric tokens, strips conversational stop words,
    escapes reserved words, and wraps tokens in quotes to prevent FTS5 syntax errors.
    Preserves single-digit numerical codes (e.g. Class 3/8/9 hazard designations).
    """
    tokens = re.findall(r'[A-Za-z0-9]+', raw_query)
    clean = [t for t in tokens if t.lower() not in STOP_WORDS and (len(t) > 1 or t.isdigit())]
    if not clean:
        clean = [t for t in tokens if (len(t) > 1 or t.isdigit())]
    if not clean:
        return None
    return " OR ".join(f'"{t}"' for t in clean)

def retrieve_carriers_bm25(query: str, limit: int = 25) -> list[dict]:
    """
    Performs fast lexical BM25 retrieval against the SQLite FTS5 inverted index.
    """
    if not os.path.exists(config.DB_PATH):
        return []
    expr = sanitize_fts5_query(query)
    if not expr:
        return []
    conn = None
    try:
        conn = sqlite3.connect(_ro_sqlite_uri(config.DB_PATH), uri=True, timeout=10.0)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
        SELECT c.*, f.rank
        FROM carriers c
        JOIN carriers_fts f ON c.id = f.rowid
        WHERE carriers_fts MATCH ?
        ORDER BY f.rank
        LIMIT ?
        """, (expr, limit))
        rows = cursor.fetchall()

        candidates = []
        for r in rows:
            row_dict = dict(r)
            doc_text = format_carrier_document(row_dict)
            dot_num = str(row_dict["dot_number"])
            candidates.append({
                "dot_number": dot_num,
                "carrier_name": row_dict["carrier_name"],
                "hq_state": row_dict["hq_state"],
                "safety_rating": row_dict["safety_rating"],
                "document": doc_text,
                "metadata": {
                    "dot_number": dot_num,
                    "carrier_name": row_dict["carrier_name"],
                    "hq_state": row_dict["hq_state"],
                    "safety_rating": row_dict["safety_rating"]
                }
            })
        return candidates
    except Exception as e:
        logger.error(f"FTS5 BM25 retrieval error: {e}")
        return []
    finally:
        if conn:
            conn.close()

def reciprocal_rank_fusion(bm25_cands: list[dict], dense_cands: list[dict], k: int = 60, top_n: int = 15) -> list[dict]:
    """
    Combines ranked candidate lists from BM25 and dense retrieval using Reciprocal Rank Fusion.
    """
    scores = {}
    doc_map = {}

    for rank_idx, item in enumerate(bm25_cands):
        dot = item["dot_number"]
        scores[dot] = scores.get(dot, 0.0) + (1.0 / (k + rank_idx + 1))
        if dot not in doc_map:
            doc_map[dot] = item

    for rank_idx, item in enumerate(dense_cands):
        dot = item["dot_number"]
        scores[dot] = scores.get(dot, 0.0) + (1.0 / (k + rank_idx + 1))
        if dot not in doc_map:
            doc_map[dot] = item

    sorted_dots = sorted(scores.keys(), key=lambda d: scores[d], reverse=True)
    return [doc_map[d] for d in sorted_dots[:top_n]]

def _fetch_dense_candidates(query_vector: list[float]) -> list[dict]:
    """Query ChromaDB for dense candidates, retrying once if the collection handle is stale."""
    for attempt in range(2):
        try:
            collection = get_chroma_collection()
            total_docs = collection.count()
            dense_cands = []
            if total_docs > 0:
                n_results = min(config.SEMANTIC_POOL_SIZE * 2, total_docs)
                results = collection.query(
                    query_embeddings=[query_vector],
                    n_results=n_results,
                    include=["documents", "metadatas", "embeddings"]
                )
                if results and results["documents"] and results["documents"][0]:
                    embs_outer = results.get("embeddings")
                    doc_embs = (
                        embs_outer[0]
                        if embs_outer is not None and len(embs_outer) > 0
                        else [None] * len(results["documents"][0])
                    )
                    for doc, meta, emb in zip(
                        results["documents"][0],
                        results["metadatas"][0],
                        doc_embs,
                        strict=True,
                    ):
                        dense_cands.append({
                            "dot_number": str(meta["dot_number"]),
                            "carrier_name": meta.get("carrier_name", ""),
                            "hq_state": meta.get("hq_state", ""),
                            "safety_rating": meta.get("safety_rating", ""),
                            "document": doc,
                            "metadata": meta,
                            "embedding": emb,
                        })
            return dense_cands
        except Exception as e:
            if attempt == 0 and _is_collection_not_found_error(e):
                logger.warning(f"ChromaDB collection handle stale ({e}); resetting and retrying once.")
                reset_chroma_collection()
                continue
            raise
    return []


def retrieve_carriers_hybrid_ranked(
    query: str,
    k: int = config.SEMANTIC_RETRIEVAL_K,
    force_cosine: bool = False,
    fallback_to_bm25: bool = False,
) -> list[dict]:
    """Run BM25 + ChromaDB dense retrieval, RRF fusion, and reranking; return ranked dicts."""
    # 1. Lexical candidate retrieval
    bm25_cands = retrieve_carriers_bm25(query, limit=25)

    # 2. Dense semantic candidate retrieval
    try:
        embed_model = get_embed_model()
        query_vector = embed_model.encode(query, convert_to_numpy=True).tolist()
        dense_cands = _fetch_dense_candidates(query_vector)
    except Exception as e:
        if fallback_to_bm25 and bm25_cands:
            logger.warning(
                f"Dense retrieval unavailable ({e}); falling back to top-{k} BM25 candidates."
            )
            return bm25_cands[:k]
        raise

    # 3. Reciprocal Rank Fusion
    fused_cands = reciprocal_rank_fusion(
        bm25_cands, dense_cands, k=60, top_n=config.SEMANTIC_POOL_SIZE
    )
    if not fused_cands:
        return []

    docs = [c["document"] for c in fused_cands]
    metadatas = [c["metadata"] for c in fused_cands]
    doc_embeddings = [c.get("embedding") for c in fused_cands]

    # Fetch stored vectors from ChromaDB for BM25-only hits to avoid ONNX re-encoding on cosine fallback.
    if force_cosine:
        missing_indices = [i for i, emb in enumerate(doc_embeddings) if emb is None]
        if missing_indices:
            missing_ids = [fused_cands[i]["dot_number"] for i in missing_indices]
            try:
                stored = get_chroma_collection().get(ids=missing_ids, include=["embeddings"])
                stored_ids = stored.get("ids") or []
                stored_embs = stored.get("embeddings")
                if stored_ids and stored_embs is not None:
                    emb_map = dict(zip(stored_ids, stored_embs, strict=True))
                    for i in missing_indices:
                        vec = emb_map.get(fused_cands[i]["dot_number"])
                        if vec is not None:
                            doc_embeddings[i] = vec
            except Exception as get_e:
                logger.debug(f"Chroma vector backfill skipped: {get_e}")

    # 4. Cross-Encoder re-ranking
    return rerank_documents(
        query,
        docs,
        metadatas,
        top_k=k,
        doc_embeddings=doc_embeddings,
        query_embedding=query_vector,
        force_cosine=force_cosine,
    )


def retrieve_carriers_semantic(query, k=config.SEMANTIC_RETRIEVAL_K, force_cosine=False):
    """
    Two-stage hybrid retrieval:
    1. Lexical retrieval via SQLite FTS5 (BM25)
    2. Dense semantic retrieval via ChromaDB (all-MiniLM-L6-v2)
    3. Candidate fusion via Reciprocal Rank Fusion (RRF k=60)
    4. Neural re-ranking via Hugging Face Cross-Encoder
    """
    if not os.path.exists(config.CHROMA_PATH) or not os.path.exists(config.DB_PATH):
        return ["Error: Databases not initialized. Run scripts/seed_db.py first."]

    try:
        ranked_results = retrieve_carriers_hybrid_ranked(
            query, k=k, force_cosine=force_cosine, fallback_to_bm25=True
        )
        if not ranked_results:
            logger.warning("Hybrid retrieval returned no candidates.")
            return []

        logger.info(f"Hybrid retrieval complete: {len(ranked_results)} results returned for query='{query[:60]}'")
        return [r["document"] for r in ranked_results]
    except Exception as e:
        logger.error(f"Hybrid retrieval error: {e}")
        return [f"Error in hybrid retrieval: {e!s}"]

_SQL_QUERY_TIMEOUT_SECONDS = 2.0
_SQL_MAX_ROWS = 25
_SQL_PROGRESS_INTERVAL = 10000
_ALLOWED_SQL_READ_TABLES = frozenset({
    "carriers",
    "carriers_fts",
    "carriers_fts_data",
    "carriers_fts_idx",
    "carriers_fts_content",
    "carriers_fts_docsize",
    "carriers_fts_config",
    "json_each",
    "json_tree",
})
_DENIED_SQL_FUNCTIONS = frozenset({"randomblob", "zeroblob"})
_SQLITE_RECURSIVE = getattr(sqlite3, "SQLITE_RECURSIVE", 33)


def _readonly_sql_authorizer(action, arg1, arg2, dbname, source):
    """Strict read-only SQLite authorizer blocking PRAGMA, ATTACH/DETACH, metadata, and blob DoS."""
    if action in (sqlite3.SQLITE_SELECT, _SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        # Allow CTE self-references (dbname is None); allowlist schema tables and virtual tables.
        if dbname is None and (arg2 or "") == "":
            return sqlite3.SQLITE_OK
        table = (arg1 or "").lower()
        return sqlite3.SQLITE_OK if (dbname == "main" and table in _ALLOWED_SQL_READ_TABLES) else sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        func = (arg2 or "").lower()
        return sqlite3.SQLITE_DENY if func in _DENIED_SQL_FUNCTIONS else sqlite3.SQLITE_OK
    # FTS5 internally checks PRAGMA main.data_version during MATCH queries.
    if (
        action == sqlite3.SQLITE_PRAGMA
        and (arg1 or "").lower() == "data_version"
        and arg2 is None
        and dbname == "main"
    ):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def query_carriers_sql(sql_query):
    if not os.path.exists(config.DB_PATH):
        return "Error: SQL database not initialized. Run scripts/seed_db.py first."

    # SQLite read-only connection limits are enforced at the connection level (?mode=ro)
    # alongside a read-only authorizer and monotonic execution deadline.

    conn = None
    try:
        conn = sqlite3.connect(_ro_sqlite_uri(config.DB_PATH), uri=True, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.set_authorizer(_readonly_sql_authorizer)
        deadline = time.monotonic() + _SQL_QUERY_TIMEOUT_SECONDS
        conn.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0,
            _SQL_PROGRESS_INTERVAL,
        )
        cursor = conn.cursor()
        cursor.execute(sql_query)
        rows = cursor.fetchmany(_SQL_MAX_ROWS + 1)

        if not rows:
            return "No matching records found in the SQL database."

        truncated = len(rows) > _SQL_MAX_ROWS
        if truncated:
            rows = rows[:_SQL_MAX_ROWS]

        results = []
        truncate_notes = len(rows) > 3
        for row in rows:
            record_dict = dict(row)
            fields = []
            for k, v in record_dict.items():
                # Truncate lengthy narrative notes when multiple records are returned to bound payload size
                if k == "notes" and truncate_notes and isinstance(v, str) and len(v) > 100:
                    v = v[:100] + "..."
                # Pretty-print JSON array columns (service_regions, equipment_types, cargo_specializations)
                elif isinstance(v, str) and v.startswith("["):
                    with contextlib.suppress(json.JSONDecodeError, TypeError):
                        v = ", ".join(json.loads(v))
                fields.append(f"{k.replace('_', ' ').title()}: {v}")
            results.append("\n".join(fields))

        logger.info(f"SQL query returned {len(rows)} rows.")
        output = "\n\n---\n\n".join(results)
        if truncated:
            output += f"\n\n... [Results truncated to {_SQL_MAX_ROWS} rows]"
        return output
    except Exception as e:
        logger.error(f"SQL query error: {e} | Query: {sql_query}")
        return f"SQLite Error: {e!s}\nEnsure you are querying columns from the 'carriers' table: id, carrier_name, dot_number, mc_number, hq_state, service_regions, equipment_types, cargo_specializations, safety_rating, years_operating, contact_email, notes."
    finally:
        if conn:
            conn.close()
