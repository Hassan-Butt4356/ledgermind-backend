"""Sliding-window counters for login failures and reset requests.

shortcut: counters live in this process's memory, so they reset on restart and are not shared
between workers; move them to the database or Redis before running several app processes.
"""

import threading
import time
from collections import defaultdict, deque


class Limiter:
    """Counts events per key and says how long a key must wait once it reaches a limit."""

    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _trim(self, key: str, window_s: float, now: float) -> deque[float]:
        q = self._events[key]
        while q and q[0] <= now - window_s:
            q.popleft()
        return q

    def retry_after(self, key: str, limit: int, window_s: float) -> int:
        """Seconds until `key` may try again; 0 if it is under the limit."""
        now = time.monotonic()
        with self._lock:
            q = self._trim(key, window_s, now)
            return int(q[0] + window_s - now) + 1 if len(q) >= limit else 0

    def hit(self, key: str) -> None:
        """Record one event for `key`."""
        with self._lock:
            self._events[key].append(time.monotonic())

    def clear(self, key: str | None = None) -> None:
        """Forget one key's events, or all of them."""
        with self._lock:
            if key is None:
                self._events.clear()
            else:
                self._events.pop(key, None)


limiter = Limiter()
