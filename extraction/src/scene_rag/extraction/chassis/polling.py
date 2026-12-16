"""The worker loop: run a pass, pause, repeat; back off while passes keep failing.

A pass that raises (a store outage, say) is logged and does not end the worker. The pause
after it doubles with every consecutive failure, from the poll interval up to a few minutes,
so a transient outage neither takes the worker down nor floods the log; a pass that succeeds
resets it to the poll interval.
"""

import logging
from collections.abc import Callable
from typing import Final, NoReturn

logger = logging.getLogger(__name__)

# Operational guardrail, not a tunable: the longest pause between retries once passes keep
# failing.
MAX_BACKOFF_SECONDS: Final = 300.0


def backoff_seconds(interval: float, failures: int) -> float:
    """Pause after ``failures`` consecutive failed passes: doubling from the interval, capped.

    An interval longer than the cap is never shortened.
    """
    return min(interval * 2.0**failures, max(interval, MAX_BACKOFF_SECONDS))


def poll_forever(
    run_pass: Callable[[], object],
    *,
    interval: float,
    step: str,
    sleep: Callable[[float], None],
    log: logging.Logger = logger,
) -> NoReturn:
    """Run ``run_pass`` until the process is interrupted, pausing between passes.

    Args:
        run_pass: One pass of the step, e.g. a bound ``Scheduler.run_once``; what it
            returns (the pass's report) is not used.
        interval: Pause after a successful pass, in seconds; the base of the backoff.
        step: Name of the step, for the log.
        sleep: Pause function; ``time.sleep`` outside tests, where raising from it ends the
            loop.
        log: Where a failed pass is reported; pass the step's own logger so its lines keep
            the step's logger name.
    """
    failures = 0
    while True:
        try:
            run_pass()
        except Exception:
            pause = backoff_seconds(interval, failures)
            failures += 1
            log.exception("%s pass failed; retrying in %.1f s", step, pause)
        else:
            pause = interval
            failures = 0
        sleep(pause)
