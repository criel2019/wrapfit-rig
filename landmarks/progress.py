# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Optional file-based stage feedback for the independent rigging job."""

import json
import os
import time
from pathlib import Path


def report_progress(stage, **geometry):
    """Publish real intermediate geometry. Optional feedback never fails a rig."""
    destination = os.environ.get("CHARACTER_RIG_PROGRESS")
    if not destination:
        return
    path = Path(destination)
    temporary = path.with_suffix(".partial")
    try:
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        record = previous if isinstance(previous, dict) else {}
        record.update(geometry)
        record.update(
            stage=stage, time=time.time(), coordinate_system="blender_world_xyz"
        )
        temporary.write_text(json.dumps(record), encoding="utf-8")
        for attempt in range(20):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                time.sleep(0.005)
    except OSError:
        pass
