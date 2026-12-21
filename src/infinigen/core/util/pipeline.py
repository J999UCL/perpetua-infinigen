# Copyright (C) 2023, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

# Authors: Alexander Raistrick


import logging
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from infinigen.core.util.blender import GarbageCollect, count_instance, count_objects
from infinigen.core.util.logging import Timer
from infinigen.core.util.math import FixedSeed, int_hash

logger = logging.getLogger(__name__)


class RandomStageExecutor:
    def __init__(self, scene_seed, output_folder: Path, params, progress_callback=None):
        self.scene_seed = scene_seed
        self.output_folder = output_folder
        self.params = params
        self.progress_callback = progress_callback

        self.results = []

    def _report_progress(self, event, stage, **details):
        if self.progress_callback is not None:
            self.progress_callback(event, stage, **details)

    def _should_run_stage(self, name, use_chance, prereq):
        if prereq is not None:
            try:
                e = next(e for e in self.results if e["name"] == prereq)
            except StopIteration:
                raise ValueError(f"{self} could not find matching name for {prereq=}")
            if not e["ran"]:
                logger.info(f"Skipping run_stage({name}...) due to unmet {prereq=}")
                return

        with FixedSeed(int_hash((self.scene_seed, name, 0))):
            if not self.params.get(f"{name}_enabled", True):
                logger.debug(f"Not running {name} due to manually set not enabled")
                return False
            if use_chance and np.random.uniform() > self.params[f"{name}_chance"]:
                logger.debug(f"Not running {name} due to random chance")
                return False
        return True

    def save_results(self, path):
        pd.DataFrame.from_records(self.results).to_csv(path)

    def run_stage(
        self,
        name,
        fn,
        *args,
        use_chance=True,
        gc=True,
        default=None,
        prereq=None,
        **kwargs,
    ):
        mem_usage = psutil.Process(os.getpid()).memory_info().rss

        will_run = self._should_run_stage(name, use_chance, prereq)

        if not will_run:
            self.results.append(
                {
                    "name": name,
                    "ran": will_run,
                    "mem_at_finish": mem_usage,
                    "obj_count": count_objects(),
                    "instance_count": count_instance(),
                    "execution_seconds": 0.0,
                    "cleanup_seconds": 0.0,
                    "total_seconds": 0.0,
                }
            )
            self._report_progress("skip", name)
            return default

        gc_context = GarbageCollect() if gc else nullcontext()

        seed = self.params.get(f"{name}_seed")
        if seed is None:
            seed = int_hash((self.scene_seed, name))
        logger.debug(f"run_stage({name=}) using {seed=}")

        started = time.perf_counter()
        execution_started = None
        execution_finished = None
        try:
            with FixedSeed(seed):
                with Timer(name), gc_context:
                    execution_started = time.perf_counter()
                    self._report_progress("start", name, seed=seed)
                    ret = fn(*args, **kwargs)
                    execution_finished = time.perf_counter()
                    execution_seconds = execution_finished - execution_started
        except BaseException as error:
            now = time.perf_counter()
            self._report_progress(
                "failure",
                name,
                seed=seed,
                execution_seconds=(
                    None if execution_started is None else now - execution_started
                ),
                total_seconds=now - started,
                error_type=type(error).__name__,
                error_message=str(error),
            )
            raise
        finished = time.perf_counter()
        setup_seconds = execution_started - started
        cleanup_seconds = finished - execution_finished
        mem_usage = psutil.Process(os.getpid()).memory_info().rss
        self._report_progress(
            "finish",
            name,
            seed=seed,
            setup_seconds=setup_seconds,
            execution_seconds=execution_seconds,
            cleanup_seconds=cleanup_seconds,
            total_seconds=finished - started,
            mem_at_finish=mem_usage,
            obj_count=count_objects(),
            instance_count=count_instance(),
        )
        self.results.append(
            {
                "name": name,
                "ran": will_run,
                "mem_at_finish": mem_usage,
                "obj_count": count_objects(),
                "instance_count": count_instance(),
                "setup_seconds": setup_seconds,
                "execution_seconds": execution_seconds,
                "cleanup_seconds": cleanup_seconds,
                "total_seconds": finished - started,
            }
        )
        return ret
