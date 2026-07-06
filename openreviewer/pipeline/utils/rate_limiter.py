"""
Token bucket rate limiter with daily budget enforcement via SQLite.
"""

import time
import threading
from datetime import date


class TokenBucketRateLimiter:
    def __init__(
        self,
        rate_per_min: int,
        rate_per_day: int,
        api_type: str,
        daily_buffer: int = 20,
    ):
        self.rate_per_min = rate_per_min
        self.rate_per_day = rate_per_day
        self.api_type = api_type
        self.daily_limit = rate_per_day - daily_buffer
        self.tokens_per_sec = rate_per_min / 60.0
        self.lock = threading.Lock()
        self.last_check = time.monotonic()
        self.tokens = float(rate_per_min)

    def acquire(self):
        self._check_daily_budget()
        with self.lock:
            now = time.monotonic()
            elapsed = now - self.last_check
            self.tokens = min(
                float(self.rate_per_min),
                self.tokens + elapsed * self.tokens_per_sec,
            )
            self.last_check = now
            if self.tokens < 1.0:
                sleep_time = (1.0 - self.tokens) / self.tokens_per_sec
                time.sleep(sleep_time)
                self.tokens = 0.0
            else:
                self.tokens -= 1.0
        # Record the hit after acquiring
        import db
        db.increment_api_hits(self.api_type)

    def _check_daily_budget(self):
        import db
        hits = db.get_api_hits_today(self.api_type)
        if hits >= self.daily_limit:
            remaining = self.daily_limit - hits
            raise DailyBudgetExhausted(
                f"{self.api_type}: daily budget exhausted "
                f"({hits}/{self.daily_limit} hits used today)"
            )


class SimpleRateLimiter:
    """Simple fixed-interval rate limiter (no daily budget)."""

    def __init__(self, rate_per_sec: float):
        self.interval = 1.0 / rate_per_sec
        self.lock = threading.Lock()
        self.last_call = 0.0

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            wait = self.interval - (now - self.last_call)
            if wait > 0:
                time.sleep(wait)
            self.last_call = time.monotonic()


class DailyBudgetExhausted(Exception):
    pass
