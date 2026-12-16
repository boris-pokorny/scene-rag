"""Connection to a MongoDB backing a store, checked before a step does any work."""

import logging
from collections.abc import Callable
from typing import Any, Final

from pymongo import MongoClient
from pymongo.errors import PyMongoError

logger = logging.getLogger(__name__)

# Operational guardrail, not a tunable: how long the connectivity check waits for a server.
SERVER_SELECTION_TIMEOUT_MS: Final = 2000
DEFAULT_HINT: Final = "Check that it is running and the connection string is correct."

type Document = dict[str, Any]
type ClientFactory = Callable[..., MongoClient[Document]]


def connect_mongo(
    uri: str,
    *,
    redacted: str,
    hint: str = DEFAULT_HINT,
    client_factory: ClientFactory = MongoClient,
) -> MongoClient[Document]:
    """Connect to a MongoDB and verify it answers.

    Args:
        uri: The connection string.
        redacted: The connection string as it may appear in logs and errors.
        hint: What to do when the server cannot be reached, appended to the error.
        client_factory: Builds the client from the connection string and keyword options;
            `MongoClient` itself outside tests.

    Returns:
        A connected client; the caller owns it and closes it, e.g. with ``with``.

    Raises:
        RuntimeError: When the connection string is malformed or the server cannot be
            reached.
    """
    try:
        client = client_factory(
            uri, tz_aware=True, serverSelectionTimeoutMS=SERVER_SELECTION_TIMEOUT_MS
        )
        client.admin.command("ping")
    except (PyMongoError, ValueError) as exc:  # pymongo raises ValueError for a bad port
        raise RuntimeError(f"Could not reach MongoDB at {redacted!r}: {exc}. {hint}") from exc
    logger.info("connected to MongoDB at %s", redacted)
    return client
