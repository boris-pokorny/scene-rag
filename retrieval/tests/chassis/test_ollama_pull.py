"""Pulling a model over a fake transport."""

import pytest

from scene_rag.retrieval.chassis.ollama_pull import PULL_TIMEOUT_SECONDS, ModelPullError, pull_model
from tests.support.embedding_fakes import FakeTransport

BASE = "http://ollama:11434"


class TestGivenServer:
    """A server that pulls, refuses, or is down."""

    def test_when_pulled_then_post_without_stream_waiting_for_the_whole_download(self) -> None:
        transport = FakeTransport({"POST /api/pull": {"status": "success"}}, base=BASE)

        pull_model(BASE + "/", "embeddinggemma", transport)

        assert transport.calls == [
            (
                "POST",
                BASE + "/api/pull",
                {"model": "embeddinggemma", "stream": False},
                PULL_TIMEOUT_SECONDS,
            )
        ]
        assert PULL_TIMEOUT_SECONDS == 3600.0

    def test_when_status_not_success_then_error(self) -> None:
        transport = FakeTransport({"POST /api/pull": {"status": "pulling manifest"}}, base=BASE)

        with pytest.raises(ModelPullError, match="pulling manifest"):
            pull_model(BASE, "embeddinggemma", transport)

    def test_when_unreachable_then_pull_error(self) -> None:
        transport = FakeTransport(base=BASE)
        transport.unreachable("POST /api/pull")

        with pytest.raises(ModelPullError, match="could not reach"):
            pull_model(BASE, "embeddinggemma", transport)
