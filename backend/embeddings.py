import os
from functools import cache

import requests
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_classic.storage import LocalFileStore
from langchain_core.embeddings import Embeddings

from backend.google_models import GOOGLE_MODELS_URL, parse_retry_after_seconds
from backend.models_avalibility import get_model_cooldown, mark_model_exhausted

MODEL_ID = "gemini-embedding-2"
EMBEDDING_DIM = 1536
INDEX_NAME = f"papeer-{MODEL_ID}-{EMBEDDING_DIM}"
BATCH_SIZE = 32


class EmbeddingError(RuntimeError):
    """Indexing or retrieval cannot proceed with the configured embedding model."""


class GeminiEmbeddings(Embeddings):
    def _embed(self, texts: list[str]) -> list[list[float]]:
        key = os.getenv("GOOGLE_API_KEY")
        if not key:
            raise EmbeddingError("Set GOOGLE_API_KEY to index and search documents.")
        if cooldown := get_model_cooldown("google", MODEL_ID):
            raise EmbeddingError(
                f"Gemini embedding limit reached. Retry in {cooldown['remaining_seconds']}s."
            )

        # Separate requests preserve one vector per passage in the input order.
        batch = [
            {
                "model": f"models/{MODEL_ID}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": EMBEDDING_DIM,
            }
            for text in texts
        ]
        try:
            response = requests.post(
                f"{GOOGLE_MODELS_URL}/{MODEL_ID}:batchEmbedContents",
                headers={"x-goog-api-key": key},
                json={"requests": batch},
                timeout=60,
            )
            if response.status_code == 429:
                retry = response.headers.get("Retry-After", "")
                try:
                    payload = response.json()
                except ValueError:
                    payload = {}
                delay = parse_retry_after_seconds(payload, response.text, retry)
                mark_model_exhausted("google", MODEL_ID, delay)
                raise EmbeddingError(
                    "Gemini embedding limit reached. Retry later with the same model."
                )
            response.raise_for_status()
            vectors = [item["values"] for item in response.json()["embeddings"]]
        except requests.RequestException as exc:
            raise EmbeddingError(f"Gemini embedding request failed: {exc}") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingError("Invalid Gemini embedding response.") from exc

        if len(vectors) != len(texts) or any(len(v) != EMBEDDING_DIM for v in vectors):
            raise EmbeddingError("Unexpected embedding count or dimension.")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"title: none | text: {text}" for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"task: question answering | query: {text}"])[0]


@cache
def get_embeddings() -> CacheBackedEmbeddings:
    root = f"./embedding_cache/{INDEX_NAME}"
    return CacheBackedEmbeddings.from_bytes_store(
        GeminiEmbeddings(),
        LocalFileStore(f"{root}/documents"),
        query_embedding_cache=LocalFileStore(f"{root}/queries"),
        # Save each completed batch so a quota error does not lose previous work.
        batch_size=BATCH_SIZE,
        key_encoder="blake2b",
    )
