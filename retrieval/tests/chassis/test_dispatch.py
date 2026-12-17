"""Concurrency policies: results in item order, failures stop the batch."""

import contextlib
import threading

import pytest

from scene_rag.retrieval.chassis.dispatch import (
    SerialDispatcher,
    ThreadDispatcher,
    make_dispatcher,
)
from scene_rag.retrieval.chunking import protocols as chunking_protocols
from scene_rag.retrieval.embedding import protocols as embedding_protocols


def square(value: int) -> int:
    return value * value


class TestGivenSerialDispatcher:
    """One after another on the calling thread."""

    def test_when_mapped_then_results_in_order(self) -> None:
        assert list(SerialDispatcher().map(square, [3, 1, 2])) == [9, 1, 4]


class TestGivenThreadDispatcher:
    """A pool of threads."""

    def test_when_mapped_then_results_in_item_order(self) -> None:
        with ThreadDispatcher(3, thread_name_prefix="test") as pool:
            assert pool.workers == 3
            assert list(pool.map(square, range(10))) == [i * i for i in range(10)]

    def test_when_one_call_raises_then_propagates_and_rest_finish_or_cancel(self) -> None:
        started: list[int] = []
        lock = threading.Lock()

        def work(value: int) -> int:
            with lock:
                started.append(value)
            if value == 1:
                raise ValueError("boom")
            return value

        with ThreadDispatcher(2) as pool, pytest.raises(ValueError, match="boom"):
            list(pool.map(work, range(50)))

        assert 1 in started

    def test_when_zero_workers_then_value_error(self) -> None:
        with pytest.raises(ValueError, match="workers"):
            ThreadDispatcher(0)

    def test_when_exited_then_pool_refuses_work(self) -> None:
        with ThreadDispatcher(1) as pool:
            pass

        with pytest.raises(RuntimeError, match="shutdown"):
            list(pool.map(square, [1]))


class TestGivenStepProtocols:
    """Each step owns its `Dispatcher` Protocol; the chassis policies satisfy every one."""

    def test_when_assigned_to_each_step_protocol_then_accepted(self) -> None:
        # The annotations are the check: mypy rejects a policy that drifts from a Protocol.
        with ThreadDispatcher(1) as threads:
            chunking: list[chunking_protocols.Dispatcher] = [SerialDispatcher(), threads]
            embedding: list[embedding_protocols.Dispatcher] = [SerialDispatcher(), threads]

            assert [list(d.map(abs, [-2])) for d in chunking + embedding] == [[2]] * 4


class TestGivenMakeDispatcher:
    """The policy chosen for a worker count, and who closes it."""

    def test_when_one_worker_then_serial_and_nothing_to_close(self) -> None:
        with contextlib.ExitStack() as stack:
            dispatcher = make_dispatcher(1, stack, name="test")

        assert isinstance(dispatcher, SerialDispatcher)

    def test_when_several_workers_then_pool_drained_when_stack_closes(self) -> None:
        with contextlib.ExitStack() as stack:
            dispatcher = make_dispatcher(3, stack, name="test")
            assert isinstance(dispatcher, ThreadDispatcher) and dispatcher.workers == 3
            assert list(dispatcher.map(abs, [-1])) == [1]

        with pytest.raises(RuntimeError, match="shutdown"):
            list(dispatcher.map(abs, [-1]))

    def test_when_called_twice_then_two_pools(self) -> None:
        with contextlib.ExitStack() as stack:
            first = make_dispatcher(2, stack, name="a")
            second = make_dispatcher(2, stack, name="b")

            assert first is not second
