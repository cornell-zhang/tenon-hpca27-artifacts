# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared utilities for the Tenon HPCA'27 Artifact Evaluation suite."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable

AE_ROOT = Path(__file__).resolve().parents[1]
ALLO_ROOT = AE_ROOT / "tenon"
BASELINES_PATH = AE_ROOT / "eval" / "paper_baselines" / "paper_numbers.json"
HW_ARCHIVE_DIR = AE_ROOT / "eval" / "hardware_archive"
FIXTURES_DIR = AE_ROOT / "eval" / "fixtures"
WORKLOADS_DIR = AE_ROOT / "eval" / "workloads"
DEFAULT_RESULTS_DIR = AE_ROOT / "results"


def ensure_benchmarks_on_path() -> None:
    """Ensure ``allo/benchmarks`` is importable without shadowing an installed
    ``allo`` wheel."""
    allo_str = str(ALLO_ROOT)
    if allo_str not in sys.path:
        sys.path.append(allo_str)


def load_paper_baselines() -> dict:
    return json.loads(BASELINES_PATH.read_text(encoding="utf-8"))


def results_dir() -> Path:
    d = Path(os.environ.get("TENON_AE_RESULTS", DEFAULT_RESULTS_DIR))
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def geomean(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and v > 0]
    if not vals:
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def format_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    hdr = "| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    body = [
        "| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([hdr, sep, *body])
