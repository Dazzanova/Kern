"""Token-bucket unit tests with an injected clock (no network, no state)."""

from types import SimpleNamespace

from kern.serving.ratelimit import TokenBucket, _limiter_for, rate_limit


def test_burst_allowed_then_rejected():
    bucket = TokenBucket(1.0, burst=3, now=100.0)

    for _ in range(3):
        assert bucket.try_acquire(now=100.0) is None

    wait = bucket.try_acquire(now=100.0)
    assert wait is not None
    assert 0.9 <= wait <= 1.0


def test_refill_over_time():
    bucket = TokenBucket(2.0, burst=2, now=0.0)

    assert bucket.try_acquire(now=0.0) is None
    assert bucket.try_acquire(now=0.0) is None
    assert bucket.try_acquire(now=0.0) is not None

    # At 2 tokens/s a full token needs half a second: not enough at t=0.2,
    # exactly one available at t=0.5, and the next only at t=1.0.
    assert bucket.try_acquire(now=0.2) is not None
    assert bucket.try_acquire(now=0.5) is None
    assert bucket.try_acquire(now=0.5) is not None
    assert bucket.try_acquire(now=0.9) is not None
    assert bucket.try_acquire(now=1.0) is None


def test_capacity_is_not_exceeded():
    bucket = TokenBucket(1000.0, burst=2, now=0.0)

    assert bucket.try_acquire(now=0.0) is None
    assert bucket.try_acquire(now=0.0) is None
    assert bucket.try_acquire(now=0.0) is not None
    # A huge rate but a long idle period still caps at the burst size.
    assert bucket.try_acquire(now=10_000.0) is None
    assert bucket.try_acquire(now=10_000.0) is None
    assert bucket.try_acquire(now=10_000.0) is not None


def test_limiter_cache_reuses_buckets():
    first = _limiter_for(5.0, 10)
    second = _limiter_for(5.0, 10)
    other = _limiter_for(6.0, 10)

    assert first is second
    assert first is not other


def test_rate_limit_disabled_by_default():
    settings = SimpleNamespace(rate_limit_rps=0.0, rate_limit_burst=16)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(settings=settings)))

    # A zero rate means the dependency must not raise.
    assert rate_limit(request) is None
