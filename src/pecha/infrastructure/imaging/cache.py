"""Byte-bounded LRU caches for decoded arrays and display tiles."""

from __future__ import annotations

from collections import OrderedDict
from typing import Generic, TypeVar

import numpy as np

T = TypeVar("T")


class ByteLRU(Generic[T]):
    def __init__(self, max_bytes: int = 1024 * 1024 * 1024) -> None:
        self.max_bytes = int(max_bytes)
        self._items: OrderedDict[str, tuple[int, T]] = OrderedDict()
        self._bytes = 0

    @property
    def size_bytes(self) -> int:
        return self._bytes

    def get(self, key: str) -> T | None:
        item = self._items.get(key)
        if item is None:
            return None
        self._items.move_to_end(key)
        return item[1]

    def put(self, key: str, value: T, nbytes: int | None = None) -> None:
        if nbytes is None:
            nbytes = value.nbytes if isinstance(value, np.ndarray) else 1
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        self._remove(key)
        while self._bytes + nbytes > self.max_bytes and self._items:
            _, (old_bytes, _) = self._items.popitem(last=False)
            self._bytes -= old_bytes
        if nbytes > self.max_bytes:
            return
        self._items[key] = (int(nbytes), value)
        self._bytes += int(nbytes)

    def _remove(self, key: str) -> None:
        item = self._items.pop(key, None)
        if item is not None:
            self._bytes -= item[0]

    def clear(self) -> None:
        self._items.clear()
        self._bytes = 0

    def __contains__(self, key: str) -> bool:
        return key in self._items
