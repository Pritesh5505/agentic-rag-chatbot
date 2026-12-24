import os
import unittest
from contextlib import chdir
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from backend.embeddings import (
    BATCH_SIZE,
    EMBEDDING_DIM,
    INDEX_NAME,
    MODEL_ID,
    EmbeddingError,
    get_embeddings,
)
from backend.models_avalibility import clear_model_cooldown


def response(count=1, dimension=EMBEDDING_DIM):
    result = Mock(status_code=200)
    result.json.return_value = {"embeddings": [{"values": [0.1] * dimension}] * count}
    return result


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(chdir(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch.dict(os.environ, GOOGLE_API_KEY="test"))
        self.post = self.enterContext(patch("backend.embeddings.requests.post"))
        get_embeddings.cache_clear()
        self.addCleanup(get_embeddings.cache_clear)
        self.addCleanup(clear_model_cooldown, "google", MODEL_ID)
        self.encoder = get_embeddings()

    def test_same_model_distinct_query_and_document_caches(self):
        self.post.return_value = response()
        for _ in range(2):
            self.encoder.embed_documents(["same"])
            self.encoder.embed_query("same")
        self.assertEqual(self.post.call_count, 2)
        self.assertIn(MODEL_ID, INDEX_NAME)
        for call, prefix in zip(
            self.post.call_args_list, ["title: none", "task: question answering"]
        ):
            request = call.kwargs["json"]["requests"][0]
            self.assertEqual(request["model"], f"models/{MODEL_ID}")
            self.assertEqual(request["outputDimensionality"], 1536)
            self.assertTrue(request["content"]["parts"][0]["text"].startswith(prefix))

    def test_quota_preserves_completed_batches_and_blocks_fallback(self):
        texts = [str(i) for i in range(BATCH_SIZE + 1)]
        limited = Mock(status_code=429, headers={"Retry-After": "30"})
        limited.json.return_value = {}
        self.post.side_effect = [response(BATCH_SIZE), limited, response()]
        with self.assertRaises(EmbeddingError):
            self.encoder.embed_documents(texts)
        with self.assertRaises(EmbeddingError):
            self.encoder.embed_query("unseen")
        self.assertEqual(self.post.call_count, 2)
        clear_model_cooldown("google", MODEL_ID)
        self.assertEqual(len(self.encoder.embed_documents(texts)), len(texts))
        self.assertEqual(len(self.post.call_args.kwargs["json"]["requests"]), 1)

    def test_incompatible_results_never_enter_cache(self):
        self.post.side_effect = [response(dimension=384), response(count=0), response()]
        for _ in range(2):
            with self.assertRaises(EmbeddingError):
                self.encoder.embed_query("query")
        self.assertEqual(len(self.encoder.embed_query("query")), EMBEDDING_DIM)
