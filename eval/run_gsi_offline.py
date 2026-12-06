# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline compilation, functional verification, and archived HW tables for
GSI Gemini-I (APU v1) and Gemini-II (APU v2).

Physical GSI Gemini-I / Gemini-II PCIe cards and proprietary GSI SDKs are not
publicly redistributable. This script:
  1. Compiles all 5 Gemini-I paper workloads (eval/workloads/apu_v1/*.py) and
     all 5 Gemini-II paper workloads (benchmarks/apu_g2/workloads.py) live
     through Tenon's shared compilation pipeline (backend='virtual').
  2. Runs Gemini-I C functional-reference and layout construction tests.
  3. Reports the archived physical-board measurements alongside
     the paper's Tables eval-apuv1 and eval-apuv2.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from eval.common import (
    ALLO_ROOT,
    HW_ARCHIVE_DIR,
    WORKLOADS_DIR,
    ensure_benchmarks_on_path,
    format_markdown_table,
    geomean,
    results_dir,
    write_json,
)

_APU_V1_MATRIX_PLAN = "temporal_dma_coalescing_broadcast_friendly_acc8"


def _load_apu_v1_workload(case_id: str):
    path = WORKLOADS_DIR / "apu_v1" / f"{case_id}.py"
    spec = importlib.util.spec_from_file_location(f"ae_apu_v1_{case_id}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def compile_apu_v1_offline(archived: dict) -> list[dict]:
    import allo
    from allo.pim.costs import apu_v1_cost
    from allo.pim.targets import build_apu_v1_target

    rows = []
    for row in archived["rows"]:
        case_id = row["case_id"]
        t0 = time.perf_counter()
        mod = _load_apu_v1_workload(case_id)
        layout = _APU_V1_MATRIX_PLAN if case_id == "matrix_multiply" else None
        compiled = allo.compile(
            mod.build(),
            build_apu_v1_target(),
            apu_v1_cost,
            backend="virtual",
            layout=layout,
        )
        est = compiled.estimate()
        # Capture emitted device source digest if available
        src_text = ""
        ctx = getattr(compiled.compiled, "layout_ctx", None)
        if ctx is not None:
            src_text = str(getattr(ctx, "device_source", "") or "")
        if not src_text:
            src_text = str(getattr(compiled.compiled, "device_source", "") or "")
        src_sha = hashlib.sha256(src_text.encode("utf-8")).hexdigest()[:12] if src_text else "n/a"
        elapsed = time.perf_counter() - t0
        rec = {
            **row,
            "compiled_offline": True,
            "virtual_est_cycles": round(float(est.cycles), 1) if est and est.cycles is not None else None,
            "emitted_source_bytes": len(src_text),
            "emitted_source_sha12": src_sha,
            "compile_wall_s": round(elapsed, 2),
        }
        rows.append(rec)
        print(
            f"[gemini-1] {case_id:18s} compiled offline ({elapsed:.2f}s, "
            f"emitted={len(src_text)}B, archived={row['archived_tenon_median_cycles']:,} cyc)",
            flush=True,
        )
    return rows


def compile_apu_g2_offline(archived: dict) -> list[dict]:
    import allo
    from allo.pim.costs import apu_g2_cost
    from allo.pim.targets import build_apu_g2_target
    from benchmarks.apu_g2.workloads import PAPER_KERNELS

    rows = []
    for row in archived["rows"]:
        case_id = row["case_id"]
        t0 = time.perf_counter()
        compiled = allo.compile(
            PAPER_KERNELS[case_id],
            build_apu_g2_target(),
            apu_g2_cost,
            backend="virtual",
        )
        est = compiled.estimate()
        elapsed = time.perf_counter() - t0
        rec = {
            **row,
            "compiled_offline": True,
            "virtual_est_cycles": round(float(est.cycles), 2) if est and est.cycles is not None else None,
            "compile_wall_s": round(elapsed, 2),
        }
        rows.append(rec)
        print(
            f"[gemini-2] {case_id:18s} compiled offline ({elapsed:.2f}s, "
            f"est={rec['virtual_est_cycles']}, archived={row['archived_tenon_median_cycles']} cyc)",
            flush=True,
        )
    return rows


def run_apu_v1_functional_ref() -> dict:
    t0 = time.perf_counter()
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    if str(ALLO_ROOT) not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (
            f"{existing}{os.pathsep}{ALLO_ROOT}" if existing else str(ALLO_ROOT)
        )
    tests = [
        "tests/perf/test_apu_v1_functional_reference.py",
        "tests/pim/test_apu_v1_construction.py",
        "tests/pim/test_apu_g2_construction.py",
    ]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        cwd=ALLO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    summary_line = (
        proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    )
    passed = proc.returncode == 0
    print(f"[gsi-ref]  {summary_line} ({time.perf_counter() - t0:.1f}s)", flush=True)
    if not passed:
        print(proc.stdout[-2000:], file=sys.stderr)
        print(proc.stderr[-2000:], file=sys.stderr)
    return {
        "tests": tests,
        "summary": summary_line,
        "all_passed": passed,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    ensure_benchmarks_on_path()
    t_start = time.perf_counter()

    g1_arch = json.loads((HW_ARCHIVE_DIR / "gemini_v1_archived.json").read_text())
    g2_arch = json.loads((HW_ARCHIVE_DIR / "gemini_v2_archived.json").read_text())

    g1_rows = compile_apu_v1_offline(g1_arch)
    g2_rows = compile_apu_g2_offline(g2_arch)
    func_ref = run_apu_v1_functional_ref()

    g1_gm = geomean(r["paper_expert_cycles"] / r["archived_tenon_median_cycles"] for r in g1_rows)
    g2_gm = geomean(r["paper_gtml_cycles"] / r["archived_tenon_median_cycles"] for r in g2_rows)

    payload = {
        "backend": "gsi_gemini_offline",
        "gemini_v1": {
            "platform": g1_arch["platform"],
            "execution_note": g1_arch["execution_note"],
            "rows": g1_rows,
            "archived_geomean_speedup": round(g1_gm, 3),
        },
        "gemini_v2": {
            "platform": g2_arch["platform"],
            "execution_note": g2_arch["execution_note"],
            "rows": g2_rows,
            "archived_geomean_speedup": round(g2_gm, 3),
        },
        "functional_and_construction_tests": func_ref,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "all_passed": (
            all(r["compiled_offline"] for r in g1_rows)
            and all(r["compiled_offline"] for r in g2_rows)
            and func_ref["all_passed"]
        ),
    }
    out_path = args.out or (results_dir() / "gsi_offline.json")
    write_json(out_path, payload)

    print("\n### GSI Gemini-I Offline Codegen + Archived Physical-Board Results (Table eval-apuv1)")
    print(
        format_markdown_table(
            ["Kernel", "Live Codegen", "Expert (Paper)", "Tenon (Paper)", "Archived HW Median", "Archived Spdup"],
            [
                [
                    r["label"],
                    "PASS" if r["compiled_offline"] else "FAIL",
                    f"{r['paper_expert_cycles']:,.1f}",
                    f"{r['paper_tenon_cycles']:,.1f}",
                    f"{r['archived_tenon_median_cycles']:,.1f}",
                    f"{r['paper_expert_cycles'] / r['archived_tenon_median_cycles']:.3f}x",
                ]
                for r in g1_rows
            ],
        )
    )
    print("\n### GSI Gemini-II Offline Codegen + Archived Physical-Board Results (Table eval-apuv2)")
    print(
        format_markdown_table(
            ["Kernel", "Live Codegen", "GTML (Paper)", "Tenon (Paper)", "Archived HW Median", "Archived Spdup"],
            [
                [
                    r["label"],
                    "PASS" if r["compiled_offline"] else "FAIL",
                    f"{r['paper_gtml_cycles']:.3f}",
                    f"{r['paper_tenon_cycles']:.3f}",
                    f"{r['archived_tenon_median_cycles']:.3f}",
                    f"{r['paper_gtml_cycles'] / r['archived_tenon_median_cycles']:.3f}x",
                ]
                for r in g2_rows
            ],
        )
    )
    print(f"\n- Functional reference & construction tests: `{func_ref['summary']}`")
    print(f"Saved results to {out_path}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
