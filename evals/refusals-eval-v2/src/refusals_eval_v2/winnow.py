"""Async client for the Winnow-12B yes/no question server."""

from __future__ import annotations

import asyncio
import itertools
import random
import time

import httpx

MAX_QUESTIONS_PER_REQUEST = 256
DEFAULT_LIMITS = httpx.Limits(max_connections=256, max_keepalive_connections=128)

_next_request_index = itertools.count()
"""Process-wide request counter, so rows spread over all base URLs."""


class WinnowError(RuntimeError):
    """The Winnow server gave no usable answer for one request."""


class WinnowClient:
    """Send yes/no questions about one state to the Winnow server.

    One request carries every question for the state. Requests rotate over the base
    URLs. Only 429, 5xx, and transport errors are retried; any other failure
    raises at once.
    """

    def __init__(
        self,
        base_urls: list[str] | tuple[str, ...],
        *,
        connect_timeout_seconds: float = 5.0,
        read_timeout_seconds: float = 300.0,
        attempts: int = 3,
        backoff_seconds: float = 1.0,
        limits: httpx.Limits | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        urls = tuple(str(url).strip() for url in base_urls if str(url).strip())
        if not urls:
            raise ValueError(
                "WinnowClient needs at least one base URL; "
                "set winnow.base_urls or WINNOW_BASE_URLS"
            )
        if attempts < 1:
            raise ValueError("WinnowClient needs at least one attempt")
        self.base_urls = urls
        self.attempts = attempts
        self.backoff_seconds = backoff_seconds
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                read_timeout_seconds, connect=connect_timeout_seconds
            ),
            limits=limits or DEFAULT_LIMITS,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> WinnowClient:
        return self

    async def __aexit__(self, *error: object) -> None:
        await self.aclose()

    def _next_base_url(self) -> str:
        index = next(_next_request_index) % len(self.base_urls)
        url = self.base_urls[index].rstrip("/")
        # The Winnow route is /v1/systemone; accept a base URL that already ends in /v1.
        return url[: -len("/v1")] if url.endswith("/v1") else url

    async def ask(
        self, state: str, questions: dict[str, str]
    ) -> tuple[dict[str, float], dict[str, object]]:
        """Ask every question about one state in one request.

        Returns the p_yes value per question and a record of the base URL, the
        attempt count, and the wall-clock latency.
        """
        if not questions:
            raise ValueError("ask needs at least one question")
        if len(questions) > MAX_QUESTIONS_PER_REQUEST:
            raise ValueError(
                f"one request carries at most {MAX_QUESTIONS_PER_REQUEST} questions"
            )
        base_url = self._next_base_url()
        body = {
            "model": "Winnow-12B",
            "state": state,
            "questions": {
                name: {"type": "noul", "instructions": text}
                for name, text in questions.items()
            },
            "winnow": {"temperature": 1.0},
        }
        started = time.monotonic()
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                response = await self._client.post(
                    f"{base_url}/v1/systemone", json=body
                )
            except httpx.TransportError as error:
                last_error = error
            else:
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = WinnowError(
                        f"Winnow server returned status {response.status_code}"
                    )
                elif response.status_code != 200:
                    raise WinnowError(
                        f"Winnow server rejected the request with status "
                        f"{response.status_code}: {response.text[:500]}"
                    )
                else:
                    return _parse_answers(response, questions), {
                        "base_url": base_url,
                        "attempts": attempt,
                        "latency_seconds": time.monotonic() - started,
                    }
            if attempt < self.attempts:
                delay = self.backoff_seconds * 2 ** (attempt - 1)
                await asyncio.sleep(delay + random.uniform(0.0, delay * 0.5))
        raise WinnowError(
            f"Winnow request failed after {self.attempts} attempts: {last_error}"
        )


def _parse_answers(
    response: httpx.Response, questions: dict[str, str]
) -> dict[str, float]:
    try:
        payload = response.json()
    except ValueError as error:
        raise WinnowError("Winnow response is not JSON") from error
    answers = payload.get("answers") if isinstance(payload, dict) else None
    if not isinstance(answers, dict):
        raise WinnowError("Winnow response has no answers object")
    probabilities: dict[str, float] = {}
    for name in questions:
        answer = answers.get(name)
        if not isinstance(answer, dict) or "noul" not in answer:
            raise WinnowError(f"Winnow response has no noul answer for {name!r}")
        try:
            value = float(answer["noul"])
        except (TypeError, ValueError) as error:
            raise WinnowError(
                f"Winnow noul answer for {name!r} is not a number"
            ) from error
        if not 0.0 <= value <= 1.0:
            raise WinnowError(
                f"Winnow noul answer for {name!r} is outside zero to one"
            )
        probabilities[name] = value
    return probabilities
