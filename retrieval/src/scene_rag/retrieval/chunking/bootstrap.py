"""Composition root of the chunking step.

Binds settings from the environment and hyperparameters from `ChunkingConfig`, connects the
scene-api and the Chunk Store, wires the chunker into `ChunkingService`, and that into a
`Scheduler` under the dispatcher the settings call for. Nothing else reads the environment,
and nothing else names a concurrency policy or a chunking strategy.
"""

import contextlib
import logging
import os
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime

from pymongo import MongoClient

from scene_rag.retrieval.chassis.dispatch import SerialDispatcher, make_dispatcher
from scene_rag.retrieval.chassis.environment import optional_count, optional_number, require
from scene_rag.retrieval.chassis.http_transport import JsonTransport, UrllibTransport
from scene_rag.retrieval.chassis.mongo import connect_mongo
from scene_rag.retrieval.chassis.polling import poll_forever
from scene_rag.retrieval.chunking import settings as settings_module
from scene_rag.retrieval.chunking.chunk_store import Document, MongoChunkStore
from scene_rag.retrieval.chunking.config import ChunkingConfig
from scene_rag.retrieval.chunking.models import truncate_to_millisecond
from scene_rag.retrieval.chunking.per_scene import PerSceneChunker
from scene_rag.retrieval.chunking.protocols import (
    Chunker,
    ChunkStoreWriter,
    Dispatcher,
    SceneApiError,
    SceneRecordReader,
)
from scene_rag.retrieval.chunking.scene_api_client import SceneApiClient
from scene_rag.retrieval.chunking.scheduler import Scheduler
from scene_rag.retrieval.chunking.service import ChunkingService
from scene_rag.retrieval.chunking.settings import ChunkingSettings

logger = logging.getLogger(__name__)


class SystemClock:
    """`Clock` over the system time, truncated to the millisecond the stores keep."""

    def now(self) -> datetime:
        """Return the current UTC time at millisecond precision."""
        return truncate_to_millisecond(datetime.now(UTC))


def load_settings(environ: Mapping[str, str] | None = None) -> ChunkingSettings:
    """Bind `ChunkingSettings` from the environment.

    The poll interval is optional: a single pass never sleeps. `run_worker` demands it before
    looping. The scene-api timeout and the worker count have defaults.

    Args:
        environ: Variables to read; the process environment by default.

    Returns:
        Validated settings.

    Raises:
        RuntimeError: When a variable is missing or the settings do not validate.
    """
    env = os.environ if environ is None else environ
    try:
        timeout = optional_number(env, settings_module.SCENE_API_TIMEOUT_SECONDS_ENV)
        poll_interval = optional_number(env, settings_module.POLL_INTERVAL_SECONDS_ENV)
        workers = optional_count(env, settings_module.WORKERS_ENV, minimum=1)
        return ChunkingSettings(
            scene_api_url=require(
                env,
                settings_module.SCENE_API_URL_ENV,
                "Point this at the extraction service's scene-api, e.g. http://localhost:8080.",
            ),
            chunk_store_uri=require(
                env,
                settings_module.CHUNK_STORE_URI_ENV,
                "Start MongoDB and point this at it, e.g. mongodb://localhost:27017.",
            ),
            chunk_store_database=require(
                env, settings_module.CHUNK_STORE_DATABASE_ENV, "Name the chunk store database."
            ),
            scene_api_timeout_seconds=(
                settings_module.DEFAULT_SCENE_API_TIMEOUT_SECONDS if timeout is None else timeout
            ),
            poll_interval_seconds=poll_interval,
            workers=1 if workers is None else workers,
        )
    except ValueError as exc:
        raise RuntimeError(f"invalid settings: {exc}") from exc


def connect_scene_api(
    settings: ChunkingSettings, transport: JsonTransport | None = None
) -> SceneApiClient:
    """Build the scene-api client and check that the API answers, before any pass runs.

    Args:
        settings: Where the API is and how long to wait for it.
        transport: The HTTP layer; the standard library outside tests.

    Raises:
        RuntimeError: When the API does not answer; every pass would fail otherwise.
    """
    client = SceneApiClient(
        settings.scene_api_url,
        UrllibTransport() if transport is None else transport,
        settings.scene_api_timeout_seconds,
    )
    try:
        client.health()
    except SceneApiError as exc:
        raise RuntimeError(
            f"The scene-api is not reachable at {settings.redacted_scene_api_url}: {exc}. "
            "Start it (`uv run poe scene-api` in the extraction service, or `docker compose up`) "
            f"or point {settings_module.SCENE_API_URL_ENV} at it."
        ) from exc
    logger.info("connected to scene-api at %s", settings.redacted_scene_api_url)
    return client


def create_chunker(config: ChunkingConfig | None = None) -> Chunker:
    """Return the chunking strategy in force: the per-scene chunker.

    The registration point of the `Chunker` extension point: another strategy is composed
    here, never selected by a flag elsewhere.

    Args:
        config: Hyperparameters; the defaults when ``None``.
    """
    return PerSceneChunker(ChunkingConfig() if config is None else config)


def create_service(
    reader: SceneRecordReader,
    writer: ChunkStoreWriter,
    chunker: Chunker,
    config: ChunkingConfig | None = None,
) -> ChunkingService:
    """Assemble the per-scene-set unit of work.

    Args:
        reader: Read view of the scene-api.
        writer: Command side of the Chunk Store.
        chunker: The chunking strategy.
        config: Hyperparameters; the defaults when ``None``.
    """
    return ChunkingService(
        reader=reader,
        writer=writer,
        chunker=chunker,
        clock=SystemClock(),
        config=ChunkingConfig() if config is None else config,
    )


def create_scheduler(
    settings: ChunkingSettings,
    chunk_client: MongoClient[Document],
    reader: SceneRecordReader,
    *,
    chunker: Chunker,
    dispatcher: Dispatcher | None = None,
    config: ChunkingConfig | None = None,
) -> Scheduler:
    """Assemble a pass: the Chunk Store and the scene-api view around `create_service`.

    Args:
        settings: Where the step runs.
        chunk_client: Connection to the Chunk Store.
        reader: Read view of the scene-api, from `connect_scene_api` or a fake.
        chunker: The chunking strategy, from `create_chunker` or a fake.
        dispatcher: Policy the scene sets of a pass run under; serial when ``None``.
        config: Hyperparameters; the defaults when ``None``.
    """
    config = ChunkingConfig() if config is None else config
    store = MongoChunkStore(chunk_client, settings.chunk_store_database)
    return Scheduler(
        reader=reader,
        chunk_reader=store,
        chunker=create_service(reader, store, chunker, config),
        dispatcher=SerialDispatcher() if dispatcher is None else dispatcher,
        config=config,
    )


def run_worker(*, once: bool, sleep: Callable[[float], None] = time.sleep) -> None:
    """Entry point of the ``chunking`` step in the worker role.

    The Chunk Store is connected first, then the scene-api is probed; a wrong connection
    string is reported before the first pass. A pass that raises (a store outage, say) ends
    the process in ``once`` mode. In the loop it is logged and the next pass runs after a
    pause that doubles with every consecutive failure, from the poll interval up to a few
    minutes.

    Args:
        once: Run a single pass instead of looping until interrupted.
        sleep: Pause function between passes; injectable for tests.

    Raises:
        RuntimeError: When settings are missing, the loop has no poll interval, the
            scene-api does not answer, or the store is unreachable.
    """
    settings = load_settings()
    interval = settings.poll_interval_seconds
    if not once and interval is None:
        raise RuntimeError(
            f"{settings_module.POLL_INTERVAL_SECONDS_ENV} is not set. "
            "Give the pause between passes in seconds, or run with --once."
        )
    with contextlib.ExitStack() as stack:
        chunk_client = stack.enter_context(
            connect_mongo(settings.chunk_store_uri, redacted=settings.redacted_chunk_store_uri)
        )
        reader = connect_scene_api(settings)
        chunker = create_chunker()
        scheduler = create_scheduler(
            settings,
            chunk_client,
            reader,
            chunker=chunker,
            dispatcher=make_dispatcher(settings.workers, stack, name="chunking"),
        )
        logger.info(
            "chunking fingerprint %s (%s); %d scene set(s) at once",
            scheduler.fingerprint,
            chunker.name,
            settings.workers,
        )
        if once:
            scheduler.run_once()
            return
        assert interval is not None  # checked above, before connecting
        poll_forever(
            scheduler.run_once, interval=interval, step="chunking", sleep=sleep, log=logger
        )
