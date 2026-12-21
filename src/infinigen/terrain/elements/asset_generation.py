"""Small multiprocessing helper for independent terrain asset files."""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Sequence
from typing import TypeVar

Task = TypeVar("Task")


def generate_assets(
    tasks: Sequence[Task],
    worker: Callable[[Task], None],
    asset_workers: int,
) -> None:
    if asset_workers < 1:
        raise ValueError("asset_workers must be positive")
    if not tasks:
        return
    if asset_workers == 1:
        for task in tasks:
            worker(task)
        return
    with multiprocessing.get_context("fork").Pool(
        processes=min(asset_workers, len(tasks))
    ) as pool:
        pool.map(worker, tasks)


__all__ = ["generate_assets"]
