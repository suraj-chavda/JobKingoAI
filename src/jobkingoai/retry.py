"""Async retry and rate-limit handling with exponential backoff and jitter."""

from __future__ import annotations

import asyncio
import random
from typing import Awaitable, Callable, Optional, Tuple, Type, TypeVar

import httpx

from jobkingoai.logging_config import get_logger

T = TypeVar("T")
logger = get_logger("jobkingoai.retry")


def _extract_retry_after(exc: BaseException) -> Optional[float]:
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        raw = exc.response.headers.get("Retry-After")
        if raw and raw.strip().isdigit():
            return min(30.0, float(raw.strip()))
    return None


def is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code in (408, 429, 500, 502, 503, 504)
    return False


async def async_retry(
    fn: Callable[[], Awaitable[T]],
    retries: int = 3,
    base_delay: float = 0.6,
    max_delay: float = 8.0,
    retry_on: Tuple[Type[BaseException], ...] = (Exception,),
) -> T:
    """Execute an async callable with exponential backoff and Retry-After support."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            return await fn()
        except retry_on as exc:
            last_exc = exc
            if attempt >= retries or not is_retryable_error(exc):
                raise
            retry_after = _extract_retry_after(exc)
            delay = retry_after if retry_after is not None else min(
                max_delay, base_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.25)
            )
            logger.warning(
                f"Retrying after transient error: {exc}",
                extra={"attempt": attempt},
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
