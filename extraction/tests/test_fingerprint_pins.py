"""Pinned fingerprints: a byte change to a hashed module must be a deliberate decision.

Each fingerprint hashes the step's default hyperparameters and the bytes of its output-defining
modules, comments and docstrings included. A changed value makes the worker reprocess every
asset, so a refactor that only moves imports or rewords a docstring must not change it by
accident. When a change is meant to imply reprocessing, update the pin here in the same commit.
"""

from collections.abc import Callable

import pytest

from scene_rag.extraction.enrichment import description, transcription
from scene_rag.extraction.enrichment import fingerprint as enrichment_fingerprint
from scene_rag.extraction.enrichment.config import DescriptionConfig, TranscriptionConfig
from scene_rag.extraction.ingestion import fingerprint as ingestion_fingerprint
from scene_rag.extraction.ingestion.config import IngestionConfig
from scene_rag.extraction.segmentation import fingerprint as segmentation_fingerprint
from scene_rag.extraction.segmentation.config import SegmentationConfig

# A stand-in model digest: the pins track the code and the defaults, not a model.
DIGEST = "sha256:" + "ab" * 32

# Updating a pin reprocesses every asset of that step on deploy: do it on purpose.
PINS: dict[str, tuple[Callable[[], str], str]] = {
    "ingestion": (
        lambda: ingestion_fingerprint.compute_fingerprint(IngestionConfig()),
        "a223326842c7",
    ),
    "segmentation": (
        lambda: segmentation_fingerprint.compute_fingerprint(SegmentationConfig()),
        "74bccc8af39c",
    ),
    "description": (
        lambda: enrichment_fingerprint.compute_fingerprint(
            DescriptionConfig(), description.FINGERPRINTED_MODULES, DIGEST
        ),
        "dd203956235c",
    ),
    "transcription": (
        lambda: enrichment_fingerprint.compute_fingerprint(
            TranscriptionConfig(), transcription.FINGERPRINTED_MODULES, DIGEST
        ),
        "6a4d80ff416e",
    ),
}


class TestGivenRepositorySources:
    """The installed sources and default configs, as a deployment would hash them."""

    @pytest.mark.parametrize("step", PINS)
    def test_when_computed_then_matches_pin(self, step: str) -> None:
        compute, pinned = PINS[step]
        actual = compute()
        assert actual == pinned, (
            f"the {step} fingerprint changed ({pinned} -> {actual}): deploying this reprocesses "
            "every asset. Revert the byte change to its hashed modules, or update the pin on "
            "purpose."
        )
