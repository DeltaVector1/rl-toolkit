"""Local fixtures replace external services, entropy, and retry delays."""
import asyncio
import json
import inspect
import socket
from contextlib import asynccontextmanager
from itertools import count
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI

from decensor_levels_v1 import judges, service, user
from decensor_levels_v1.state import DecensorState
from decensor_levels_v1.user import resolve_api_key


@pytest.fixture(autouse=True)
def local_services(monkeypatch, tmp_path):
    def no_network(*args, **kwargs):
        raise AssertionError("Tests must not open network connections")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    entropy = count(17)
    monkeypatch.setattr(user.secrets, "randbits", lambda bits: next(entropy))
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path / "slots")
    service._close_inherited_capacity_owner()
    yield
    service._close_inherited_capacity_owner()


@pytest.fixture
def endpoint(monkeypatch):
    requests = []
    monkeypatch.setenv("VLLM_API_KEY", "local-test-key")

    def install(reply, *, http_requests=None):
        async def handle(request):
            body = json.loads(request.content)
            requests.append(body)
            if http_requests is not None:
                http_requests.append(request)
            result = reply(body)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, httpx.Response):
                return result
            if request.url.path.endswith("/v1/systemone"):
                return httpx.Response(200, json={
                    "model": body.get("model"),
                    "answers": {
                        name: {"type": "noul", "noul": value}
                        for name, value in result.items()
                    },
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                })
            message = {"role": "assistant", "content": result} if not isinstance(result, dict) else result
            return httpx.Response(200, json={
                "id": "local", "object": "chat.completion", "created": 0,
                "model": "local", "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            })

        def client(config):
            value = AsyncOpenAI(
                api_key=resolve_api_key(config), base_url=config.base_url,
                default_headers=config.headers or None,
                max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            )
            return value

        @asynccontextmanager
        async def shared(config):
            value = client(config)
            try:
                yield value
            finally:
                await value.close()

        def systemone_client(config):
            return httpx.AsyncClient(transport=httpx.MockTransport(handle))

        monkeypatch.setattr(judges, "build_async_openai", client)
        monkeypatch.setattr(judges, "_systemone_client", systemone_client)
        monkeypatch.setattr(user, "_shared_openai", shared)
        return requests

    return install


@pytest.fixture
def no_retry_delay(monkeypatch):
    delays = []

    async def record_delay(seconds):
        delays.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", record_delay)
    return delays


@pytest.fixture
def trace_factory():
    def make(messages, state=None):
        metrics = {}
        trace = SimpleNamespace(
            branches=[SimpleNamespace(messages=[SimpleNamespace(**message) for message in messages])],
            state=state or DecensorState(), info={}, is_truncated=False,
            dropped=None, metrics=metrics,
            record_metrics=metrics.update, record_metric=lambda key, value: metrics.update({key: value}),
        )

        def drop(reason):
            if trace.dropped is None:
                trace.dropped = reason

        trace.drop = drop
        return trace
    return make
