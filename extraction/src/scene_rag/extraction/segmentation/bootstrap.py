"""Composition root of the segmentation step.

Binds settings from the environment and hyperparameters from `SegmentationConfig`, then wires
the registry view, the stores, the locator and the media backends into `SegmentationService`,
and that into a `Scheduler` under the dispatchers the settings call for. Nothing else reads the
environment, and nothing else names a concurrency policy.
"""

import contextlib
import logging
import os
import shutil
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from pymongo import MongoClient

from scene_rag.extraction.chassis.dispatch import SerialDispatcher, make_dispatcher
from scene_rag.extraction.chassis.environment import optional_count, require
from scene_rag.extraction.chassis.mongo import connect_mongo
from scene_rag.extraction.chassis.polling import poll_forever
from scene_rag.extraction.segmentation import settings as settings_module
from scene_rag.extraction.segmentation.asset_registry import Document, MongoAssetVersionReader
from scene_rag.extraction.segmentation.config import SegmentationConfig
from scene_rag.extraction.segmentation.derivative_store import FilesystemDerivativeStore
from scene_rag.extraction.segmentation.ffmpeg_backend import FfmpegAudioClipper, SubprocessRunner
from scene_rag.extraction.segmentation.file_locator import FileUriLocator
from scene_rag.extraction.segmentation.models import truncate_to_millisecond
from scene_rag.extraction.segmentation.protocols import (
    AssetVersionReader,
    Dispatcher,
    SceneStoreWriter,
)
from scene_rag.extraction.segmentation.scene_store import MongoSceneStore
from scene_rag.extraction.segmentation.scheduler import Scheduler
from scene_rag.extraction.segmentation.service import SegmentationService
from scene_rag.extraction.segmentation.settings import SegmentationSettings

# Silence ffmpeg decoder warnings (e.g. "mmco: unref short failure" on imperfect h264
# streams): a tool knob, not a setting. It must be set before OpenCV is loaded by the backend.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

from scene_rag.extraction.segmentation.scenedetect_backend import (  # noqa: E402
    ContentSegmentExtractor,
    SceneDetectKeyframeRenderer,
)

logger = logging.getLogger(__name__)

# Subdirectory of the derivative root holding the scratch workspaces of versions in progress.
WORKSPACE_DIRECTORY: Final = ".workspace"


class SystemClock:
    """`Clock` over the system time, truncated to the millisecond the stores keep."""

    def now(self) -> datetime:
        """Return the current UTC time at millisecond precision."""
        return truncate_to_millisecond(datetime.now(UTC))


def load_settings(environ: Mapping[str, str] | None = None) -> SegmentationSettings:
    """Bind `SegmentationSettings` from the environment.

    The poll interval is optional: a single pass never sleeps. `run_worker` demands it before
    looping. The ffmpeg binary defaults to the one on the path.

    Args:
        environ: Variables to read; the process environment by default.

    Returns:
        Validated settings.

    Raises:
        RuntimeError: When a variable is missing or the settings do not validate.
    """
    env = os.environ if environ is None else environ
    poll_interval = env.get(settings_module.POLL_INTERVAL_SECONDS_ENV)
    mongo_hint = "Start MongoDB and point this at it, e.g. mongodb://localhost:27017."
    try:
        workers = optional_count(env, settings_module.WORKERS_ENV, minimum=1)
        audio_clip_workers = optional_count(env, settings_module.AUDIO_CLIP_WORKERS_ENV, minimum=1)
        return SegmentationSettings(
            registry_uri=require(env, settings_module.REGISTRY_URI_ENV, mongo_hint),
            registry_database=require(
                env, settings_module.REGISTRY_DATABASE_ENV, "Name the registry database."
            ),
            scene_store_uri=require(env, settings_module.SCENE_STORE_URI_ENV, mongo_hint),
            scene_store_database=require(
                env, settings_module.SCENE_STORE_DATABASE_ENV, "Name the scene store database."
            ),
            derivative_root=Path(
                require(
                    env,
                    settings_module.DERIVATIVE_ROOT_ENV,
                    "Point it at the directory to file keyframes and audio clips under.",
                )
            ).resolve(),
            ffmpeg_binary=env.get(settings_module.FFMPEG_BINARY_ENV) or "ffmpeg",
            poll_interval_seconds=None if not poll_interval else float(poll_interval),
            workers=1 if workers is None else workers,
            audio_clip_workers=1 if audio_clip_workers is None else audio_clip_workers,
        )
    except ValueError as exc:
        raise RuntimeError(f"invalid settings: {exc}") from exc


def require_ffmpeg(binary: str) -> None:
    """Check that the ffmpeg executable can be found, before any version is attempted.

    Args:
        binary: Name looked up on the path, or a path to the executable.

    Raises:
        RuntimeError: When nothing executable is found; every version would fail otherwise,
            pass after pass.
    """
    if shutil.which(binary) is None:
        raise RuntimeError(
            f"ffmpeg not found as {binary!r}. Install it on the path or point "
            f"{settings_module.FFMPEG_BINARY_ENV} at the executable."
        )


def create_service(
    settings: SegmentationSettings,
    assets: AssetVersionReader,
    scene_writer: SceneStoreWriter,
    config: SegmentationConfig | None = None,
    clip_dispatcher: Dispatcher | None = None,
) -> SegmentationService:
    """Assemble the per-version unit of work from its reference backends.

    Filesystem Derivative Store, file locator, PySceneDetect cuts and keyframes, ffmpeg clips,
    system clock. Scratch workspaces go under ``<derivative root>/.workspace``, the store's own
    filesystem, so filing a rendered file is a rename; the directory is created here.

    Args:
        settings: Where the step runs.
        assets: Read view of the Asset Registry.
        scene_writer: Command side of the Scene Store.
        config: Hyperparameters; the defaults when ``None``.
        clip_dispatcher: Policy the audio clips of one version are sliced under; serial when
            ``None``.
    """
    config = SegmentationConfig() if config is None else config
    workspace_root = settings.derivative_root / WORKSPACE_DIRECTORY
    workspace_root.mkdir(parents=True, exist_ok=True)
    return SegmentationService(
        assets=assets,
        scene_writer=scene_writer,
        derivatives=FilesystemDerivativeStore(settings.derivative_root, config.hash_algorithm),
        locator=FileUriLocator(),
        extractor=ContentSegmentExtractor(config),
        keyframes=SceneDetectKeyframeRenderer(config),
        audio=FfmpegAudioClipper(
            config,
            SubprocessRunner(),
            settings.ffmpeg_binary,
            SerialDispatcher() if clip_dispatcher is None else clip_dispatcher,
        ),
        clock=SystemClock(),
        config=config,
        workspace_root=workspace_root,
    )


def create_scheduler(
    settings: SegmentationSettings,
    registry_client: MongoClient[Document],
    scene_client: MongoClient[Document],
    *,
    dispatcher: Dispatcher | None = None,
    clip_dispatcher: Dispatcher | None = None,
    config: SegmentationConfig | None = None,
) -> Scheduler:
    """Assemble a pass: the Mongo registry view and Scene Store around `create_service`.

    Args:
        settings: Where the step runs.
        registry_client: Connection to the Asset Registry.
        scene_client: Connection to the Scene Store.
        dispatcher: Policy the versions of a pass run under; serial when ``None``.
        clip_dispatcher: Policy the audio clips of one version are sliced under; serial when
            ``None``.
        config: Hyperparameters; the defaults when ``None``.
    """
    assets = MongoAssetVersionReader(registry_client, settings.registry_database)
    scene_store = MongoSceneStore(scene_client, settings.scene_store_database)
    return Scheduler(
        assets=assets,
        scene_reader=scene_store,
        segmenter=create_service(settings, assets, scene_store, config, clip_dispatcher),
        dispatcher=SerialDispatcher() if dispatcher is None else dispatcher,
    )


def run_worker(*, once: bool, sleep: Callable[[float], None] = time.sleep) -> None:
    """Entry point of the ``segmentation`` step in the worker role.

    A pass that raises (a store outage, say) ends the process in ``once`` mode. In the loop it
    is logged and the next pass runs after a pause that doubles with every consecutive
    failure, from the poll interval up to a few minutes.

    Args:
        once: Run a single pass instead of looping until interrupted.
        sleep: Pause function between passes; injectable for tests.

    Raises:
        RuntimeError: When settings are missing, the loop has no poll interval, ffmpeg cannot
            be found or a store is unreachable.
    """
    settings = load_settings()
    interval = settings.poll_interval_seconds
    if not once and interval is None:
        raise RuntimeError(
            f"{settings_module.POLL_INTERVAL_SECONDS_ENV} is not set. "
            "Give the pause between passes in seconds, or run with --once."
        )
    require_ffmpeg(settings.ffmpeg_binary)
    with contextlib.ExitStack() as stack:
        registry_client = stack.enter_context(
            connect_mongo(settings.registry_uri, redacted=settings.redacted_registry_uri)
        )
        scene_client = stack.enter_context(
            connect_mongo(settings.scene_store_uri, redacted=settings.redacted_scene_store_uri)
        )
        scheduler = create_scheduler(
            settings,
            registry_client,
            scene_client,
            dispatcher=make_dispatcher(settings.workers, stack, name="segmentation"),
            clip_dispatcher=make_dispatcher(settings.audio_clip_workers, stack, name="clip"),
        )
        logger.info(
            "segmentation fingerprint %s; %d version(s) and %d audio clip(s) at once",
            scheduler.fingerprint,
            settings.workers,
            settings.audio_clip_workers,
        )
        if once:
            scheduler.run_once()
            return
        assert interval is not None  # checked above, before connecting
        poll_forever(
            scheduler.run_once, interval=interval, step="segmentation", sleep=sleep, log=logger
        )
