"""The worker loop: a pause after every pass, doubling while passes fail, capped."""

import logging
from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scene_rag.extraction.chassis.polling import MAX_BACKOFF_SECONDS, backoff_seconds, poll_forever


class Passes:
    """Stands in for a step's ``run_once``: counts passes, fails the ones listed."""

    def __init__(self, failing: frozenset[int] = frozenset()) -> None:
        self.count = 0
        self._failing = failing

    def __call__(self) -> None:
        self.count += 1
        if self.count in self._failing:
            raise OSError(f"pass {self.count} failed")


def interrupt_after(count: int) -> tuple[list[float], Callable[[float], None]]:
    """Return a sleep that records its pauses and interrupts on the ``count``-th call."""
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        if len(slept) == count:
            raise KeyboardInterrupt

    return slept, sleep


def run(
    passes: Passes, *, interval: float, pauses: int, log: logging.Logger | None = None
) -> list[float]:
    """Loop over ``passes`` until the ``pauses``-th pause; return the pauses taken."""
    slept, sleep = interrupt_after(pauses)
    with pytest.raises(KeyboardInterrupt):
        if log is None:
            poll_forever(passes, interval=interval, step="test", sleep=sleep)
        else:
            poll_forever(passes, interval=interval, step="test", sleep=sleep, log=log)
    return slept


class TestGivenBackoff:
    """The pause after consecutive failures."""

    def test_when_failures_grow_then_pause_doubles_from_interval(self) -> None:
        assert [backoff_seconds(2.5, n) for n in range(4)] == [2.5, 5.0, 10.0, 20.0]

    def test_when_doubling_passes_cap_then_capped(self) -> None:
        assert [backoff_seconds(200.0, n) for n in range(3)] == [200.0, 300.0, 300.0]

    def test_when_interval_above_cap_then_interval_kept(self) -> None:
        assert backoff_seconds(400.0, 5) == 400.0

    def test_when_failures_outnumber_doublings_then_still_capped(self) -> None:
        """``2.0 ** 1024`` overflows; days of retries must not kill the worker."""
        assert backoff_seconds(30.0, 5000) == MAX_BACKOFF_SECONDS

    @given(st.floats(0.01, 1000.0), st.integers(0, 60))
    def test_when_any_then_between_interval_and_larger_of_interval_and_cap(
        self, interval: float, failures: int
    ) -> None:
        pause = backoff_seconds(interval, failures)

        assert interval <= pause <= max(interval, MAX_BACKOFF_SECONDS)


class TestGivenPollForever:
    """`poll_forever` over a counting pass and a recording sleep."""

    def test_when_passes_succeed_then_interval_after_each(self) -> None:
        passes = Passes()

        assert run(passes, interval=2.5, pauses=3) == [2.5, 2.5, 2.5]
        assert passes.count == 3

    def test_when_passes_keep_failing_then_pause_doubles_until_one_succeeds(self) -> None:
        passes = Passes(failing=frozenset({1, 2, 3}))

        assert run(passes, interval=2.5, pauses=5) == [2.5, 5.0, 10.0, 2.5, 2.5]

    def test_when_failures_resume_after_success_then_backoff_restarts(self) -> None:
        passes = Passes(failing=frozenset({1, 2, 4}))

        assert run(passes, interval=1.0, pauses=5) == [1.0, 2.0, 1.0, 1.0, 1.0]

    def test_when_backoff_reaches_cap_then_stays_there(self) -> None:
        assert run(Passes(frozenset({1, 2, 3})), interval=200.0, pauses=3) == [200.0, 300.0, 300.0]

    def test_when_pass_fails_then_logged_with_step_and_pause_on_given_logger(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        log = logging.getLogger("scene_rag.extraction.somestep.bootstrap")

        run(Passes(frozenset({1})), interval=10.0, pauses=1, log=log)

        (record,) = caplog.records
        assert record.name == "scene_rag.extraction.somestep.bootstrap"
        assert record.levelno == logging.ERROR
        assert record.getMessage() == "test pass failed; retrying in 10.0 s"
        assert record.exc_info is not None and "pass 1 failed" in str(record.exc_info[1])

    def test_when_interrupted_during_pass_then_propagates(self) -> None:
        def interrupted() -> None:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            poll_forever(interrupted, interval=1.0, step="test", sleep=lambda _: None)
