import asyncio
import multiprocessing
from types import SimpleNamespace

import pytest

from decensor_levels_v1 import service


def test_local_slots_limit_capacity_and_release_on_error(monkeypatch):
    """Catch overlapping requests above capacity or a leaked slot after an exception."""
    async def run():
        capacity = SimpleNamespace(max_concurrent_requests=2)
        waiting = asyncio.Event()
        retry = asyncio.Event()

        async def blocked(seconds):
            waiting.set()
            await retry.wait()

        monkeypatch.setattr(service.asyncio, "sleep", blocked)

        async def contender():
            async with service.judge_request_slot(capacity):
                return "entered"

        async with service.judge_request_slot(capacity):
            with pytest.raises(ValueError, match="release"):
                async with service.judge_request_slot(capacity):
                    pending = asyncio.create_task(contender())
                    await asyncio.wait_for(waiting.wait(), 5)
                    assert not pending.done()
                    raise ValueError("release")
            retry.set()
            assert await asyncio.wait_for(pending, 5) == "entered"
        assert service._judge_slot_descriptors == set()
    asyncio.run(run())


def child_slot(connection, slot_directory):
    """Coordinate lock contention without elapsed-time assumptions."""
    service._judge_slot_directory = slot_directory
    try:
        async def run():
            async def blocked(seconds):
                connection.send("blocked")
                assert connection.recv() == "retry"
            service.asyncio.sleep = blocked
            async with service.judge_request_slot(SimpleNamespace(max_concurrent_requests=1)):
                connection.send("entered")
        asyncio.run(run())
    except BaseException as error:
        connection.send(("error", repr(error)))
        raise
    finally:
        connection.close()


def test_two_processes_cannot_enter_the_same_slot():
    """Catch separate workers exceeding the shared request capacity."""
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe()

    def receive():
        assert receiver.poll(10), "Child did not reach the next synchronization point"
        return receiver.recv()

    async def run():
        async with service.judge_request_slot(SimpleNamespace(max_concurrent_requests=1)):
            child = context.Process(target=child_slot, args=(sender, service._judge_slot_directory))
            child.start()
            sender.close()
            try:
                assert receive() == "blocked"
            except BaseException:
                child.terminate()
                child.join(10)
                raise
        try:
            receiver.send("retry")
            assert receive() == "entered"
            child.join(10)
            assert child.exitcode == 0
        finally:
            if child.is_alive():
                child.terminate()
                child.join(10)
            receiver.close()
    asyncio.run(run())


def test_service_error_redacts_credentials_and_retains_diagnosis():
    """Catch credentials leaking through public failure diagnostics."""
    text = service.safe_service_error(
        "HTTP 503\nAuthorization: Bearer secret-bearer, api_key=secret-api, token:secret-token, endpoint unavailable"
    )
    assert "secret-bearer" not in text
    assert "secret-api" not in text
    assert "secret-token" not in text
    assert "HTTP 503" in text and "endpoint unavailable" in text
    assert "\n" not in text
    assert len(service.safe_service_error("x" * 500)) <= 400
