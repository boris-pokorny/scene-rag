"""Composition root of the enrichment step.

Binds settings from the environment and hyperparameters from `EnrichmentConfig`, resolves the
models behind the enrichers, then wires the read views, the store and the enrichers into
`EnrichmentService`, and that into a `Scheduler` under the dispatcher the settings call for.
Nothing else reads the environment, and nothing else names a concurrency policy.
"""

import contextlib
import logging
import os
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pymongo import MongoClient

from scene_rag.extraction.chassis.dispatch import SerialDispatcher, make_dispatcher
from scene_rag.extraction.chassis.environment import (
    optional_count,
    optional_number,
    require,
)
from scene_rag.extraction.chassis.mongo import connect_mongo
from scene_rag.extraction.chassis.polling import poll_forever
from scene_rag.extraction.enrichment import ollama_pull, whisper_loader
from scene_rag.extraction.enrichment import settings as settings_module
from scene_rag.extraction.enrichment.asset_registry import Document, MongoAssetVersionReader
from scene_rag.extraction.enrichment.config import EnrichmentConfig
from scene_rag.extraction.enrichment.derivative_reader import FileDerivativeReader
from scene_rag.extraction.enrichment.description import DescriptionEnricher
from scene_rag.extraction.enrichment.enrichment_store import MongoEnrichmentStore
from scene_rag.extraction.enrichment.models import truncate_to_millisecond
from scene_rag.extraction.enrichment.ollama_backend import OllamaClient, OllamaVisionModel
from scene_rag.extraction.enrichment.ollama_transport import (
    JsonTransport,
    OllamaError,
    UrllibTransport,
)
from scene_rag.extraction.enrichment.protocols import (
    AssetVersionReader,
    Dispatcher,
    Enricher,
    EnrichmentStoreWriter,
    SceneSetReader,
)
from scene_rag.extraction.enrichment.scene_store import MongoSceneSetReader
from scene_rag.extraction.enrichment.scheduler import Scheduler
from scene_rag.extraction.enrichment.service import EnrichmentService
from scene_rag.extraction.enrichment.settings import EnrichmentSettings, OllamaSettings
from scene_rag.extraction.enrichment.transcription import TranscriptionEnricher

logger = logging.getLogger(__name__)


class SystemClock:
    """`Clock` over the system time, truncated to the millisecond the stores keep."""

    def now(self) -> datetime:
        """Return the current UTC time at millisecond precision."""
        return truncate_to_millisecond(datetime.now(UTC))


def load_ollama_settings(environ: Mapping[str, str] | None = None) -> OllamaSettings:
    """Bind `OllamaSettings` from the environment; both variables have defaults.

    Args:
        environ: Variables to read; the process environment by default.

    Raises:
        RuntimeError: When a value does not validate.
    """
    env = os.environ if environ is None else environ
    try:
        timeout = optional_number(env, settings_module.OLLAMA_TIMEOUT_SECONDS_ENV)
        return OllamaSettings(
            url=env.get(settings_module.OLLAMA_URL_ENV) or settings_module.DEFAULT_OLLAMA_URL,
            timeout_seconds=(
                settings_module.DEFAULT_OLLAMA_TIMEOUT_SECONDS if timeout is None else timeout
            ),
        )
    except ValueError as exc:
        raise RuntimeError(f"invalid settings: {exc}") from exc


def load_settings(environ: Mapping[str, str] | None = None) -> EnrichmentSettings:
    """Bind `EnrichmentSettings` from the environment.

    The poll interval is optional: a single pass never sleeps. `run_worker` demands it before
    looping. The Ollama URL and timeout, the speech model cache and threads, and the worker
    count have defaults.

    Args:
        environ: Variables to read; the process environment by default.

    Returns:
        Validated settings.

    Raises:
        RuntimeError: When a variable is missing or the settings do not validate.
    """
    env = os.environ if environ is None else environ
    mongo_hint = "Start MongoDB and point this at it, e.g. mongodb://localhost:27017."
    ollama = load_ollama_settings(env)
    try:
        poll_interval = optional_number(env, settings_module.POLL_INTERVAL_SECONDS_ENV)
        threads = optional_count(env, settings_module.WHISPER_CPU_THREADS_ENV, minimum=0)
        workers = optional_count(env, settings_module.WORKERS_ENV, minimum=1)
        cache_dir = env.get(settings_module.WHISPER_CACHE_DIR_ENV)
        return EnrichmentSettings(
            registry_uri=require(env, settings_module.REGISTRY_URI_ENV, mongo_hint),
            registry_database=require(
                env, settings_module.REGISTRY_DATABASE_ENV, "Name the registry database."
            ),
            scene_store_uri=require(env, settings_module.SCENE_STORE_URI_ENV, mongo_hint),
            scene_store_database=require(
                env, settings_module.SCENE_STORE_DATABASE_ENV, "Name the scene store database."
            ),
            enrichment_store_uri=require(env, settings_module.ENRICHMENT_STORE_URI_ENV, mongo_hint),
            enrichment_store_database=require(
                env,
                settings_module.ENRICHMENT_STORE_DATABASE_ENV,
                "Name the enrichment store database.",
            ),
            ollama_url=ollama.url,
            ollama_timeout_seconds=ollama.timeout_seconds,
            whisper_cache_dir=None if not cache_dir else Path(cache_dir).resolve(),
            whisper_cpu_threads=0 if threads is None else threads,
            poll_interval_seconds=poll_interval,
            workers=1 if workers is None else workers,
        )
    except ValueError as exc:
        raise RuntimeError(f"invalid settings: {exc}") from exc


def connect_ollama(
    settings: OllamaSettings, transport: JsonTransport | None = None
) -> OllamaClient:
    """Build the Ollama client and check that the server answers, before any scene is attempted.

    Args:
        settings: Where the server is and how long to wait for it.
        transport: The HTTP layer; the standard library outside tests.

    Raises:
        RuntimeError: When the server does not answer; every scene would fail otherwise.
    """
    client = OllamaClient(
        settings.url,
        UrllibTransport() if transport is None else transport,
        settings.timeout_seconds,
    )
    try:
        version = client.version()
    except OllamaError as exc:
        raise RuntimeError(
            f"Ollama is not reachable at {settings.url}: {exc}. Start it (e.g. "
            "`docker run -d -p 11434:11434 docker.io/ollama/ollama`) or point "
            f"{settings_module.OLLAMA_URL_ENV} at it."
        ) from exc
    logger.info("connected to Ollama %s at %s", version, settings.url)
    return client


def pull_models(
    *,
    environ: Mapping[str, str] | None = None,
    config: EnrichmentConfig | None = None,
    transport: JsonTransport | None = None,
) -> None:
    """Entry point of the ``pull-models`` role: put the vision model on the Ollama server.

    The model is the one `EnrichmentConfig` names, so a deployment pulls what the enrichment
    worker will resolve, without naming it a second time. A model the server already holds is
    not pulled again, so the role needs no network once the model is in place. The speech model
    is not handled here: faster-whisper downloads it in-process on first use.

    Args:
        environ: Variables to read; the process environment by default.
        config: Hyperparameters; the defaults when ``None``.
        transport: HTTP layer for Ollama; the standard library outside tests.

    Raises:
        RuntimeError: When the settings do not validate, Ollama is unreachable or the pull
            fails.
    """
    settings = load_ollama_settings(environ)
    config = EnrichmentConfig() if config is None else config
    name = config.description.model
    ollama = connect_ollama(settings, transport)
    try:
        model = ollama.resolve_model(name)
    except OllamaError:
        logger.info("pulling %s into Ollama at %s", name, settings.url)
        try:
            ollama_pull.pull_model(
                settings.url, name, UrllibTransport() if transport is None else transport
            )
            model = ollama.resolve_model(name)
        except OllamaError as exc:
            raise RuntimeError(str(exc)) from exc
    logger.info("model %s is available as %s", model.name, model.digest)


def create_enrichers(
    settings: EnrichmentSettings,
    config: EnrichmentConfig | None = None,
    *,
    transport: JsonTransport | None = None,
) -> tuple[Enricher, ...]:
    """Resolve the models and assemble the reference enrichers: description, then transcript.

    Args:
        settings: Where the models are.
        config: Hyperparameters; the defaults when ``None``.
        transport: HTTP layer for Ollama; the standard library outside tests.

    Raises:
        RuntimeError: When Ollama is unreachable, a model is missing or the speech model cannot
            be loaded.
    """
    config = EnrichmentConfig() if config is None else config
    ollama = connect_ollama(settings.ollama, transport)
    try:
        vision_model = ollama.resolve_model(config.description.model)
    except OllamaError as exc:
        raise RuntimeError(str(exc)) from exc
    transcriber = whisper_loader.load_transcriber(
        config.transcription,
        cache_dir=settings.whisper_cache_dir,
        cpu_threads=settings.whisper_cpu_threads,
    )
    derivatives = FileDerivativeReader()
    return (
        DescriptionEnricher(
            vision=OllamaVisionModel(ollama, vision_model, config.description),
            derivatives=derivatives,
            config=config.description,
        ),
        TranscriptionEnricher(
            transcriber=transcriber, derivatives=derivatives, config=config.transcription
        ),
    )


def create_service(
    assets: AssetVersionReader,
    scene_reader: SceneSetReader,
    writer: EnrichmentStoreWriter,
    enrichers: Sequence[Enricher],
    config: EnrichmentConfig | None = None,
) -> EnrichmentService:
    """Assemble the per-scene-set unit of work.

    Args:
        assets: Read view of the Asset Registry.
        scene_reader: Read view of the Scene Store.
        writer: Command side of the Enrichment Store.
        enrichers: The enrichers to run, in order.
        config: Hyperparameters; the defaults when ``None``.
    """
    return EnrichmentService(
        assets=assets,
        scene_reader=scene_reader,
        writer=writer,
        enrichers=enrichers,
        clock=SystemClock(),
        config=EnrichmentConfig() if config is None else config,
    )


def create_scheduler(
    settings: EnrichmentSettings,
    registry_client: MongoClient[Document],
    scene_client: MongoClient[Document],
    enrichment_client: MongoClient[Document],
    *,
    enrichers: Sequence[Enricher],
    dispatcher: Dispatcher | None = None,
    config: EnrichmentConfig | None = None,
) -> Scheduler:
    """Assemble a pass: the Mongo read views and Enrichment Store around `create_service`.

    Args:
        settings: Where the step runs.
        registry_client: Connection to the Asset Registry.
        scene_client: Connection to the Scene Store.
        enrichment_client: Connection to the Enrichment Store.
        enrichers: The enrichers to run, from `create_enrichers` or fakes.
        dispatcher: Policy the scene sets of a pass run under; serial when ``None``.
        config: Hyperparameters; the defaults when ``None``.
    """
    assets = MongoAssetVersionReader(registry_client, settings.registry_database)
    scene_reader = MongoSceneSetReader(scene_client, settings.scene_store_database)
    store = MongoEnrichmentStore(enrichment_client, settings.enrichment_store_database)
    return Scheduler(
        assets=assets,
        scene_reader=scene_reader,
        enrichment_reader=store,
        enricher=create_service(assets, scene_reader, store, enrichers, config),
        dispatcher=SerialDispatcher() if dispatcher is None else dispatcher,
    )


def run_worker(*, once: bool, sleep: Callable[[float], None] = time.sleep) -> None:
    """Entry point of the ``enrichment`` step in the worker role.

    The stores are connected first, since those checks are cheap, then the models are resolved
    and loaded once; a wrong connection string is reported before a model download starts. A
    pass that raises (a store outage, say) ends the process in ``once`` mode. In the loop it is
    logged and the next pass runs after a pause that doubles with every consecutive failure,
    from the poll interval up to a few minutes.

    Args:
        once: Run a single pass instead of looping until interrupted.
        sleep: Pause function between passes; injectable for tests.

    Raises:
        RuntimeError: When settings are missing, the loop has no poll interval, a model or
            its server is unavailable, or a store is unreachable.
    """
    settings = load_settings()
    interval = settings.poll_interval_seconds
    if not once and interval is None:
        raise RuntimeError(
            f"{settings_module.POLL_INTERVAL_SECONDS_ENV} is not set. "
            "Give the pause between passes in seconds, or run with --once."
        )
    with contextlib.ExitStack() as stack:
        registry_client = stack.enter_context(
            connect_mongo(settings.registry_uri, redacted=settings.redacted_registry_uri)
        )
        scene_client = stack.enter_context(
            connect_mongo(settings.scene_store_uri, redacted=settings.redacted_scene_store_uri)
        )
        enrichment_client = stack.enter_context(
            connect_mongo(
                settings.enrichment_store_uri, redacted=settings.redacted_enrichment_store_uri
            )
        )
        enrichers = create_enrichers(settings)
        scheduler = create_scheduler(
            settings,
            registry_client,
            scene_client,
            enrichment_client,
            enrichers=enrichers,
            dispatcher=make_dispatcher(settings.workers, stack, name="enrichment"),
        )
        logger.info(
            "enrichment fingerprints %s; %d scene set(s) at once",
            " ".join(f"{name}={fp}" for name, fp in scheduler.fingerprints.items()),
            settings.workers,
        )
        if once:
            scheduler.run_once()
            return
        assert interval is not None  # checked above, before connecting
        poll_forever(
            scheduler.run_once, interval=interval, step="enrichment", sleep=sleep, log=logger
        )
