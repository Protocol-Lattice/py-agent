from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


@dataclass
class CacheEntry:
    value: Any
    expires_at: float


class LRUCache:
    """Small TTL-aware LRU cache used by model wrappers."""

    def __init__(self, capacity: int, ttl_seconds: float):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, CacheEntry] = OrderedDict()

    def get(self, key: str) -> tuple[Any, bool]:
        entry = self._items.get(key)
        if entry is None:
            return None, False
        if time.time() > entry.expires_at:
            self._items.pop(key, None)
            return None, False
        self._items.move_to_end(key, last=False)
        return entry.value, True

    def set(self, key: str, value: Any) -> None:
        self._items[key] = CacheEntry(value=value, expires_at=time.time() + self.ttl_seconds)
        self._items.move_to_end(key, last=False)
        while len(self._items) > self.capacity:
            self._items.popitem(last=True)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        now = time.time()
        expired = [key for key, entry in self._items.items() if now > entry.expires_at]
        for key in expired:
            self._items.pop(key, None)
        return len(self._items)

    def dump(self) -> dict[str, dict[str, Any]]:
        now = time.time()
        return {
            key: {"value": entry.value, "expires_at": entry.expires_at}
            for key, entry in self._items.items()
            if now <= entry.expires_at
        }

    def restore(self, payload: dict[str, Any]) -> None:
        self._items.clear()
        now = time.time()
        for key, raw in payload.items():
            try:
                expires_at = float(raw["expires_at"])
            except (KeyError, TypeError, ValueError):
                continue
            if now > expires_at:
                continue
            self._items[key] = CacheEntry(value=raw.get("value"), expires_at=expires_at)
        while len(self._items) > self.capacity:
            self._items.popitem(last=True)


def hash_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
