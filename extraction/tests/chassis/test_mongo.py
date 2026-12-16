"""Connecting to a MongoDB: options, the connectivity check, and errors without secrets."""

from collections.abc import Mapping
from typing import cast

import pytest
from pymongo import MongoClient
from pymongo.errors import ServerSelectionTimeoutError

from scene_rag.extraction.chassis.mongo import (
    DEFAULT_HINT,
    ClientFactory,
    Document,
    connect_mongo,
)


class FakeMongoClient:
    """Stands in for MongoClient: keeps its options, answers or refuses a ping."""

    def __init__(
        self, uri: str, options: Mapping[str, object] | None = None, *, refuse: bool = False
    ) -> None:
        self.uri = uri
        self.options = dict(options or {})
        self._refuse = refuse
        self.admin = self

    def command(self, name: str) -> dict[str, int]:
        if self._refuse:
            raise ServerSelectionTimeoutError("127.0.0.1:1: connection refused")
        return {"ok": 1}


def factory_of(made: list[FakeMongoClient], *, refuse: bool = False) -> ClientFactory:
    """Return a client factory recording every client it makes in ``made``."""

    def factory(uri: str, **options: object) -> MongoClient[Document]:
        made.append(FakeMongoClient(uri, options, refuse=refuse))
        return cast(MongoClient[Document], made[-1])

    return factory


class TestGivenServerAnswering:
    """A server that passes the connectivity check."""

    def test_when_connected_then_client_returned_with_options(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level("INFO")
        made: list[FakeMongoClient] = []

        client = connect_mongo(
            "mongodb://u:p@h:27017",
            redacted="mongodb://***@h:27017",
            client_factory=factory_of(made),
        )

        assert cast(object, client) is made[0]
        assert made[0].uri == "mongodb://u:p@h:27017"
        assert made[0].options == {"tz_aware": True, "serverSelectionTimeoutMS": 2000}
        assert "connected to MongoDB at mongodb://***@h:27017" in caplog.text
        assert "u:p" not in caplog.text


class TestGivenServerRefusing:
    """A server that refuses the connectivity check, or a connection string that is malformed."""

    def test_when_connecting_then_error_names_redacted_uri_and_default_hint(self) -> None:
        with pytest.raises(RuntimeError) as exc_info:
            connect_mongo(
                "mongodb://app:s3cret@127.0.0.1:1",
                redacted="mongodb://***@127.0.0.1:1",
                client_factory=factory_of([], refuse=True),
            )

        message = str(exc_info.value)
        assert message.startswith("Could not reach MongoDB at 'mongodb://***@127.0.0.1:1': ")
        assert message.endswith(". Check that it is running and the connection string is correct.")
        assert DEFAULT_HINT in message
        assert "s3cret" not in message

    def test_when_hint_given_then_it_ends_the_error(self) -> None:
        with pytest.raises(RuntimeError, match=r"\. Set REGISTRY_URI\.$"):
            connect_mongo(
                "mongodb://127.0.0.1:1",
                redacted="mongodb://127.0.0.1:1",
                hint="Set REGISTRY_URI.",
                client_factory=factory_of([], refuse=True),
            )

    def test_when_uri_malformed_then_runtime_error(self) -> None:
        with pytest.raises(RuntimeError, match="Could not reach MongoDB"):
            connect_mongo("mongodb://127.0.0.1:notaport", redacted="mongodb://127.0.0.1:notaport")
