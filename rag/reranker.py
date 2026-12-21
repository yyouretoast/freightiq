import logging
import threading
import time

import numpy as np

import config

logger = logging.getLogger(__name__)

# Singletons and Thread Locks
_EMBED_MODEL = None
_CROSS_ENCODER = None
_CROSS_ENCODER_FAILED_AT: float = 0.0
_CROSS_ENCODER_RETRY_COOLDOWN_SECONDS = 300.0

_embed_lock = threading.Lock()
_cross_encoder_lock = threading.Lock()


class _FastEmbedWrapper:
    """ONNX Runtime TextEmbedding wrapper exposing SentenceTransformer.encode()."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def encode(self, sentences, convert_to_numpy: bool = True, show_progress_bar: bool = False):
        if isinstance(sentences, str):
            vec = next(self._model.embed([sentences]))
            return np.asarray(vec, dtype=np.float32)
        if not sentences:
            return np.empty((0, 0), dtype=np.float32)
        vecs = list(self._model.embed(list(sentences)))
        return np.asarray(vecs, dtype=np.float32)


class _FastCrossEncoderWrapper:
    """ONNX Runtime TextCrossEncoder wrapper exposing CrossEncoder.predict()."""

    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    def predict(self, pairs):
        pair_list = list(pairs)
        if not pair_list:
            return np.array([], dtype=np.float32)
        grouped: dict[str, list[tuple[int, str]]] = {}
        for idx, (query, doc) in enumerate(pair_list):
            grouped.setdefault(query, []).append((idx, doc))
        if len(grouped) == 1:
            query = next(iter(grouped))
            docs = [doc for _, doc in grouped[query]]
            return np.asarray(list(self._model.rerank(query, docs)), dtype=np.float32)
        scores = np.empty(len(pair_list), dtype=np.float32)
        for query, items in grouped.items():
            docs = [doc for _, doc in items]
            group_scores = list(self._model.rerank(query, docs))
            for (idx, _), score in zip(items, group_scores, strict=True):
                scores[idx] = float(score)
        return scores


def get_embed_model():
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        with _embed_lock:
            if _EMBED_MODEL is None:
                logger.info(f"Loading ONNX embedding model: {config.EMBEDDING_MODEL_NAME}")
                _EMBED_MODEL = _FastEmbedWrapper(config.EMBEDDING_MODEL_NAME)
    return _EMBED_MODEL

def get_cross_encoder():
    """
    Cached singleton for the cross-encoder reranker.
    Uses Xenova/ms-marco-MiniLM-L-6-v2 via ONNX Runtime by default.
    """
    global _CROSS_ENCODER, _CROSS_ENCODER_FAILED_AT
    if _CROSS_ENCODER is not None:
        return _CROSS_ENCODER
    now = time.monotonic()
    if (
        _CROSS_ENCODER_FAILED_AT > 0.0
        and (now - _CROSS_ENCODER_FAILED_AT) < _CROSS_ENCODER_RETRY_COOLDOWN_SECONDS
    ):
        return None
    with _cross_encoder_lock:
        if _CROSS_ENCODER is not None:
            return _CROSS_ENCODER
        now = time.monotonic()
        if (
            _CROSS_ENCODER_FAILED_AT > 0.0
            and (now - _CROSS_ENCODER_FAILED_AT) < _CROSS_ENCODER_RETRY_COOLDOWN_SECONDS
        ):
            return None
        model_name = getattr(config, "CROSS_ENCODER_MODEL_NAME", "Xenova/ms-marco-MiniLM-L-6-v2")
        try:
            logger.info(f"Loading ONNX CrossEncoder model: {model_name}")
            _CROSS_ENCODER = _FastCrossEncoderWrapper(model_name)
            _CROSS_ENCODER_FAILED_AT = 0.0
        except Exception as e:
            logger.error(f"Failed to load CrossEncoder ({e}). Will fall back to cosine similarity.")
            _CROSS_ENCODER = None
            _CROSS_ENCODER_FAILED_AT = time.monotonic()
    return _CROSS_ENCODER

def rerank_documents(query, documents, metadatas=None, top_k=5, doc_embeddings=None, query_embedding=None, force_cosine=False):
    """
    Reranks candidate documents using Cross-Encoder attention scoring.
    Falls back to dense embedding cosine similarity if force_cosine is True or if CrossEncoder fails.
    """
    if not documents:
        return []

    scores = None
    if not force_cosine:
        cross_encoder = get_cross_encoder()
        if cross_encoder is not None:
            try:
                pairs = [[query, doc] for doc in documents]
                scores = cross_encoder.predict(pairs)
                scores = np.asarray(scores, dtype=np.float32)
                logger.info("Reranked candidate documents utilizing pre-trained Cross-Encoder.")
            except Exception as e:
                logger.error(f"CrossEncoder prediction failed ({e}), falling back to cosine similarity.")
                scores = None

    if scores is None:
        # Fallback to cosine similarity with sentence-transformer embeddings
        embed_model = get_embed_model()

        if query_embedding is None:
            query_vector = embed_model.encode(query, convert_to_numpy=True)
        else:
            query_vector = np.asarray(query_embedding, dtype=np.float32)

        if doc_embeddings is None:
            doc_vectors = embed_model.encode(documents, convert_to_numpy=True)
        else:
            missing_indices = [i for i, emb in enumerate(doc_embeddings) if emb is None]
            if missing_indices:
                missing_docs = [documents[i] for i in missing_indices]
                encoded_missing = embed_model.encode(missing_docs, convert_to_numpy=True)
                resolved = list(doc_embeddings)
                for idx, vec in zip(missing_indices, encoded_missing, strict=True):
                    resolved[idx] = vec
                doc_vectors = np.asarray(resolved, dtype=np.float32)
            else:
                doc_vectors = np.asarray(doc_embeddings, dtype=np.float32)

        # Vectorized CPU cosine similarity via NumPy (single matrix product, zero GPU overhead)
        q_norm = np.linalg.norm(query_vector)
        d_norms = np.linalg.norm(doc_vectors, axis=1)
        q_unit = query_vector / (q_norm if q_norm > 0 else 1.0)
        d_units = doc_vectors / np.where(d_norms[:, None] > 0, d_norms[:, None], 1.0)
        scores = np.dot(d_units, q_unit)
        logger.info("Reranked candidate documents utilizing dense cosine similarity fallback.")

    ranked_indices = np.argsort(scores)[::-1]
    logger.debug(f"Reranked {len(documents)} docs, top score: {scores[ranked_indices[0]]:.4f}")

    return [
        {
            "document": documents[idx],
            "score": float(scores[idx]),
            "metadata": metadatas[idx] if metadatas else {}
        }
        for idx in ranked_indices[:top_k]
    ]
