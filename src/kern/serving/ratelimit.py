"""Advisory in-process rate limiting for the prediction endpoints.

One global token bucket per (rate, burst) configuration. The platform is
designed as a single advisory serving replica, so this limiter protects this
process's model inference — it is not a substitute for rate limiting at the
network edge, which the README calls out explicitly.
"""

import threading
import time
from math import ceil
from typing import Any

from fastapi import HTTPException, Request


class TokenBucket:
    """Thread-safe token bucket with monotonic refill.

    `try_acquire` returns None when the request is allowed, otherwise the
    number of seconds until enough tokens refill.
    """

    def __init__(
        self, rate_per_second: float, burst: int, *, now: float | None = None
    ) -> None:
        self.rate_per_second = rate_per_second
        self.capacity = float(burst)
        self.tokens = float(burst)
        self.updated = time.monotonic() if now is None else now
        self._lock = threading.Lock()

    def _refill(self, at: float) -> None:
        elapsed = max(at - self.updated, 0.0)
        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate_per_second)
        self.updated = at

    def try_acquire(
        self, tokens: float = 1.0, *, now: float | None = None
    ) -> float | None:
        at = time.monotonic() if now is None else now
        with self._lock:
            self._refill(at)
            if self.tokens >= tokens:
                self.tokens -= tokens
                return None
            deficit = tokens - self.tokens
            if self.rate_per_second <= 0:
                return 1.0
            return max(deficit / self.rate_per_second, 0.001)


_limiters: dict[tuple[float, int], TokenBucket] = {}


def _limiter_for(rate_per_second: float, burst: int) -> TokenBucket:
    """One bucket per configuration; changing settings starts a fresh bucket."""
    key = (rate_per_second, burst)
    limiter = _limiters.get(key)
    if limiter is None:
        limiter = TokenBucket(rate_per_second, burst)
        _limiters[key] = limiter
    return limiter


def rate_limit(request: Request) -> None:
    """FastAPI dependency: reject excess prediction load with 429 + Retry-After.

    `KERN_RATE_LIMIT_RPS=0` (the default) disables the check entirely.
    """
    settings: Any = request.app.state.settings
    rate = float(settings.rate_limit_rps)
    if rate <= 0:
        return

    wait = _limiter_for(rate, int(settings.rate_limit_burst)).try_acquire()
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail="rate limit exceeded; retry after the indicated delay",
            headers={"Retry-After": str(max(ceil(wait), 1))},
        )
