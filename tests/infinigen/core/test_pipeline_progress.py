# Copyright (C) 2026, Princeton University.
# This source code is licensed under the BSD 3-Clause license found in the LICENSE file in the root directory of this source tree.

from infinigen.core.util.pipeline import RandomStageExecutor


def test_stage_executor_reports_stage_events_and_details(tmp_path, monkeypatch):
    events = []
    executor = RandomStageExecutor(
        7,
        tmp_path,
        {},
        progress_callback=lambda event, stage, **details: events.append(
            (event, stage, details)
        ),
    )
    monkeypatch.setattr(executor, "_should_run_stage", lambda *args: True)
    monkeypatch.setattr(
        "infinigen.core.util.pipeline.count_objects",
        lambda: 0,
    )
    monkeypatch.setattr(
        "infinigen.core.util.pipeline.count_instance",
        lambda: 0,
    )

    assert executor.run_stage("terrain", lambda: "done", gc=False) == "done"
    executor._report_progress("annealing", "solve_rooms", completed=20, total=40)

    assert events == [
        ("start", "terrain", {}),
        ("finish", "terrain", {}),
        ("annealing", "solve_rooms", {"completed": 20, "total": 40}),
    ]
