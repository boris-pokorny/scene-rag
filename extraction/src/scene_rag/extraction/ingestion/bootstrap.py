"""Composition root of the ingestion step.

Binds settings from the environment and hyperparameters from `IngestionConfig`, then wires
connector, registry and clock into `IngestionService`. Nothing else reads the environment.
"""

import logging
import os
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from pymongo import MongoClient

from scene_rag.extraction.chassis.environment import require
from scene_rag.extraction.chassis.mongo import connect_mongo
from scene_rag.extraction.chassis.polling import poll_forever
from scene_rag.extraction.ingestion import settings as settings_module
from scene_rag.extraction.ingestion.config import IngestionConfig
from scene_rag.extraction.ingestion.models import truncate_to_millisecond
from scene_rag.extraction.ingestion.registry import Document, MongoAssetRegistry
from scene_rag.extraction.ingestion.service import IngestionService
from scene_rag.extraction.ingestion.settings import IngestionSettings
from scene_rag.extraction.ingestion.sources import FilesystemMediaSource

logger = logging.getLogger(__name__)


class SystemClock:
    """`Clock` over the system time, truncated to the millisecond the registry stores."""

    def now(self) -> datetime:
        """Return the current UTC time at millisecond precision."""
        return truncate_to_millisecond(datetime.now(UTC))


def load_settings(environ: Mapping[str, str] | None = None) -> IngestionSettings:
    """Bind `IngestionSettings` from the environment.

    The poll interval is optional: a single pass never sleeps. `run_worker` demands it before
    looping.

    Args:
        environ: Variables to read; the process environment by default.

    Returns:
        Validated settings whose source root exists.

    Raises:
        RuntimeError: When a variable is missing, the settings do not validate or the source
            root is not a directory.
    """
    env = os.environ if environ is None else environ
    poll_interval = env.get(settings_module.POLL_INTERVAL_SECONDS_ENV)
    try:
        loaded = IngestionSettings(
            registry_uri=require(
                env,
                settings_module.REGISTRY_URI_ENV,
                "Start MongoDB and point this at it, e.g. mongodb://localhost:27017.",
            ),
            registry_database=require(
                env, settings_module.REGISTRY_DATABASE_ENV, "Name the registry database."
            ),
            source_root=Path(
                require(
                    env,
                    settings_module.SOURCE_ROOT_ENV,
                    "Point it at the directory holding the media files.",
                )
            ).resolve(),
            source_id=require(env, settings_module.SOURCE_ID_ENV, "Name the source."),
            source_entitlements=frozenset(
                part.strip()
                for part in require(
                    env,
                    settings_module.SOURCE_ENTITLEMENTS_ENV,
                    "List the entitlements granted to every file, comma separated.",
                ).split(",")
                if part.strip()
            ),
            poll_interval_seconds=None if not poll_interval else float(poll_interval),
        )
    except ValueError as exc:
        raise RuntimeError(f"invalid settings: {exc}") from exc
    if not loaded.source_root.is_dir():
        raise RuntimeError(
            f"source_root is not a directory: {loaded.source_root}. "
            f"Point {settings_module.SOURCE_ROOT_ENV} at the directory holding the media files."
        )
    return loaded


def create_registry(
    client: MongoClient[Document], settings: IngestionSettings
) -> MongoAssetRegistry:
    """Build the MongoDB Asset Registry for the configured database on ``client``."""
    return MongoAssetRegistry(client, settings.registry_database)


def create_service(
    settings: IngestionSettings,
    client: MongoClient[Document],
    config: IngestionConfig | None = None,
) -> IngestionService:
    """Assemble the step: filesystem connector, MongoDB registry on ``client``, system clock."""
    config = IngestionConfig() if config is None else config
    registry = create_registry(client, settings)
    return IngestionService(
        source=FilesystemMediaSource(
            settings.source_root, settings.source_id, settings.source_entitlements, config
        ),
        reader=registry,
        writer=registry,
        clock=SystemClock(),
        config=config,
    )


def run_worker(*, once: bool, sleep: Callable[[float], None] = time.sleep) -> None:
    """Entry point of the ``ingestion`` step in the worker role.

    A pass that raises (a registry outage, say) ends the process in ``once`` mode. In the
    loop it is logged and the next pass runs after a pause that doubles with every
    consecutive failure, from the poll interval up to a few minutes, so a transient outage
    neither takes the worker down nor floods the log.

    Args:
        once: Run a single pass instead of looping until interrupted.
        sleep: Pause function between passes; injectable for tests.

    Raises:
        RuntimeError: When settings are missing, the loop has no poll interval or the registry
            is unreachable.
    """
    settings = load_settings()
    interval = settings.poll_interval_seconds
    if not once and interval is None:
        raise RuntimeError(
            f"{settings_module.POLL_INTERVAL_SECONDS_ENV} is not set. "
            "Give the pause between passes in seconds, or run with --once."
        )
    with connect_mongo(
        settings.registry_uri,
        redacted=settings.redacted_registry_uri,
        hint=f"Check that it is running and {settings_module.REGISTRY_URI_ENV} is correct.",
    ) as client:
        service = create_service(settings, client)
        logger.info("ingestion fingerprint %s", service.fingerprint)
        if once:
            service.run_once()
            return
        assert interval is not None  # checked above, before connecting
        poll_forever(service.run_once, interval=interval, step="ingestion", sleep=sleep, log=logger)
