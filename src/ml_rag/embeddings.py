import math
import os
from functools import lru_cache

from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_DIR") or os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))
QUERY_PREFIX = os.getenv("EMBEDDING_QUERY_PREFIX", "query: ")
PASSAGE_PREFIX = os.getenv("EMBEDDING_PASSAGE_PREFIX", "passage: ")


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    dim_fn = getattr(model, "get_embedding_dimension", model.get_sentence_embedding_dimension)
    if dim_fn() != EMBEDDING_DIM or EMBEDDING_DIM != 384:
        raise ValueError("Model must match ml.chunks.embedding vector(384)")
    return model


def checked_vector(vector: list[float]) -> list[float]:
    if len(vector) != 384 or not all(map(math.isfinite, vector)) or not any(vector):
        raise ValueError("Expected 384 finite components and non-zero norm")
    return vector


def embed_query(text: str) -> list[float]:
    vec = get_model().encode(
        QUERY_PREFIX + text, normalize_embeddings=True, show_progress_bar=False
    )
    return checked_vector(vec.tolist())


def embed_passages(texts: list[str]) -> list[list[float]]:
    prefixed = [PASSAGE_PREFIX + t for t in texts]
    vecs = get_model().encode(prefixed, normalize_embeddings=True, show_progress_bar=False)
    return [checked_vector(v) for v in vecs.tolist()]
