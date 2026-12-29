"""Write per-cell rows as JSON lines beside a harness's results.

The harnesses that run their own cells call it after every cell, so the file on disk is complete up to
the last cell. The harnesses written for a cloud batch runner return their rows to it instead.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PersistResult:
    local_path: Path
    row_count: int


def persist_per_cell(eid, paper_id, cells, local_results_dir, mode=None, arm=None, substrate=None):
    """Overwrite `<name>_per_cell[.arm][.smoke].jsonl` with `cells`; returns the path and the row count."""
    out_dir = Path(local_results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = [f"{eid}_per_cell"]
    if arm:
        parts.append(arm)
    if mode == "smoke":
        parts.append("smoke")
    path = out_dir / (".".join(parts) + ".jsonl")
    with path.open("w", encoding="utf-8") as fh:
        for cell in cells:
            row = dict(cell)
            if substrate is not None:
                row.setdefault("substrate", substrate)
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    return PersistResult(local_path=path, row_count=len(cells))
