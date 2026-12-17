"""Pinned fingerprints: a byte change to a hashed module must be a deliberate decision.

Each fingerprint (and the query-api role's ``query_config`` id) hashes the default
hyperparameters and the bytes of the output-defining modules, comments and docstrings
included. A changed step fingerprint makes the worker reprocess every chunk; a changed
``query_config`` id marks a new release of the role. A refactor that only moves imports or
rewords a docstring must not change either by accident. When a change is meant to, update the
pin here in the same commit.
"""

from collections.abc import Callable

import pytest

from scene_rag.retrieval.chunking import fingerprint as chunking_fingerprint
from scene_rag.retrieval.chunking import per_scene
from scene_rag.retrieval.chunking.config import ChunkingConfig
from scene_rag.retrieval.embedding import fingerprint as embedding_fingerprint
from scene_rag.retrieval.embedding import ollama_embedding
from scene_rag.retrieval.embedding.config import EmbeddingConfig
from scene_rag.retrieval.query_api import fingerprint as query_fingerprint
from scene_rag.retrieval.query_api.config import QueryConfig

# A stand-in model digest: the pins track the code and the defaults, not a model.
DIGEST = "sha256:" + "ab" * 32

# Updating a step pin reprocesses every chunk of that step on deploy (embedding: a new Qdrant
# collection); updating the query_config pin starts a new release. Do it on purpose.
PINS: dict[str, tuple[Callable[[], str], str]] = {
    "chunking": (
        lambda: chunking_fingerprint.compute_fingerprint(
            ChunkingConfig(), per_scene.FINGERPRINTED_MODULES
        ),
        "d398b6a2c3ac",
    ),
    "embedding": (
        lambda: embedding_fingerprint.compute_fingerprint(
            EmbeddingConfig(), ollama_embedding.FINGERPRINTED_MODULES, DIGEST
        ),
        "6e62e9bd2e8f",
    ),
    "query_config": (
        lambda: query_fingerprint.compute_query_config_id(
            QueryConfig(), query_fingerprint.FINGERPRINTED_MODULES, DIGEST
        ),
        "e6dd320bbd21",
    ),
}


class TestGivenRepositorySources:
    """The installed sources and default configs, as a deployment would hash them."""

    @pytest.mark.parametrize("name", PINS)
    def test_when_computed_then_matches_pin(self, name: str) -> None:
        compute, pinned = PINS[name]
        actual = compute()
        assert actual == pinned, (
            f"the {name} fingerprint changed ({pinned} -> {actual}): deploying this reprocesses "
            "its outputs. Revert the byte change to its hashed modules, or update the pin on "
            "purpose."
        )
