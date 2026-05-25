from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import BoundedSemaphore
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")


class WorkerPool:
    def __init__(self, max_workers: int = 10):
        self.max_workers = max_workers if max_workers > 0 else 10
        self._semaphore = BoundedSemaphore(self.max_workers)

    def do(self, fn: Callable[[], R]) -> R:
        with self._semaphore:
            return fn()


def parallel_map(items: Iterable[T], fn: Callable[[T], R], max_concurrency: int = 10) -> list[R]:
    values = list(items)
    if not values:
        return []
    workers = max_concurrency if max_concurrency > 0 else 10
    results: list[R | None] = [None] * len(values)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn, item): index for index, item in enumerate(values)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return list(results)  # type: ignore[arg-type]


def parallel_for_each(items: Iterable[T], fn: Callable[[T], None], max_concurrency: int = 10) -> None:
    parallel_map(items, lambda item: fn(item), max_concurrency)


NewWorkerPool = WorkerPool
ParallelMap = parallel_map
ParallelForEach = parallel_for_each
