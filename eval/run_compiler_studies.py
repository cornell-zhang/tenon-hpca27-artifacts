# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce compiler, portability, layout, and virtual-backend studies.

Covers:
  1. §5.7 Virtual-backend architecture study (Llama2-7B FFN AiM row/GB sweep)
  2. §5.2 Workload portability & strict FP16 source-order correctness (Samsung)
  3. §5.3 Minimum-movement layout construction & selection across 6 targets
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from eval.common import (
    ALLO_ROOT,
    ensure_benchmarks_on_path,
    format_markdown_table,
    load_paper_baselines,
    results_dir,
    write_json,
)


def run_virtual_aim_study(baselines: dict) -> dict:
    """§5.7: Vary AiM row payload (1024/2048/4096 BF16) and GB (2/4/8 KiB)."""
    import allo
    from allo.pim.costs import aim_cost
    from allo.pim.targets import build_aim_target
    from benchmarks.cent_aim.workloads import build_case

    t0 = time.perf_counter()
    variants = [
        (16384, 1024, 64, 2, 1040, 19, 3312),
        (8192, 2048, 128, 4, 536, 10, 1791),
        (4096, 4096, 256, 8, 268, 5, 982),
    ]
    rows = []
    base_est = None
    for bank_rows, cols, gb_entries, gb_kib, exp_mac, exp_wrgb, exp_lines in variants:
        target = build_aim_target()
        banks, gb = target._handles["banks"], target._handles["gb"]
        banks.geometry["rows"] = banks.rows = bank_rows
        banks.geometry["cols"] = banks.cols = cols
        gb.geometry["entries"] = gb_entries
        case = build_case("ffn_fc_l128")
        compiled = allo.compile(
            case.region,
            target,
            aim_cost,
            host_moves=case.host_program,
            backend="virtual",
            reduction_order="reassociate",
        )
        est_cycles = float(compiled.estimate().cycles)
        if base_est is None:
            base_est = est_cycles
        trace = [str(line) for line in compiled.compiled.cmds]
        ops = Counter(line.split()[1] for line in trace if len(line.split()) > 1)
        counts_ok = (ops["MAC_ABK"], ops["WR_GB"], len(trace)) == (
            exp_mac,
            exp_wrgb,
            exp_lines,
        )
        pred_speedup = base_est / est_cycles if est_cycles > 0 else 0.0
        rows.append(
            {
                "row_elements": cols,
                "gb_kib": gb_kib,
                "mac_abk": int(ops["MAC_ABK"]),
                "wr_gb": int(ops["WR_GB"]),
                "trace_lines": len(trace),
                "expected_counts_match": counts_ok,
                "predicted_cycles": round(est_cycles, 1),
                "predicted_speedup": round(pred_speedup, 3),
            }
        )
        print(
            f"[virtual-aim] row={cols:4d} GB={gb_kib}KiB "
            f"MAC_ABK={ops['MAC_ABK']:4d} WR_GB={ops['WR_GB']:2d} "
            f"trace={len(trace):4d} pred_speedup={pred_speedup:.3f}x",
            flush=True,
        )
    return {
        "rows": rows,
        "all_passed": all(r["expected_counts_match"] for r in rows),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_fp16_portability() -> dict:
    """§5.2: Run 4096x256 FP16 GEMV strict vs. reassociate on Samsung PIMSimulator."""
    from allo.spmw_simenv import samsung_unavailable_reason

    reason = samsung_unavailable_reason()
    if reason is not None:
        return {"skipped": True, "reason": reason, "all_passed": True}

    t0 = time.perf_counter()
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    if str(ALLO_ROOT) not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (
            f"{existing}{os.pathsep}{ALLO_ROOT}" if existing else str(ALLO_ROOT)
        )

    with tempfile.TemporaryDirectory(prefix="tenon_ae_port_") as tmp:
        out_dir = Path(tmp) / "portability"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.portability.gemv_source_order",
                "--out",
                str(out_dir),
                "--targets",
                "samsung",
                "--inputs",
                "historical",
            ],
            cwd=ALLO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"gemv_source_order failed ({proc.returncode}):\n"
                f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
            )
        report_path = out_dir / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        by_label = {r.get("label"): r for r in report.get("runs", [])}
        strict = by_label.get("samsung_strict", {})
        total = int(report.get("shape", {}).get("M", 4096)) * int(
            report.get("shape", {}).get("N", 1)
        )
        strict_mismatch = int(strict.get("mismatching_outputs", total))
        strict_exact = total - strict_mismatch
        grouped_diff_rows = int(
            report.get("inputs", {}).get(
                "rows_where_source_order_differs_from_numpy_grouped_sum", 0
            )
        )
        cancel_ok = bool(strict.get("cancellation_rows_exact", False))
        passed = (
            report.get("status") == "pass"
            and strict_mismatch == 0
            and cancel_ok
            and grouped_diff_rows > 0
        )
        print(
            f"[portability] samsung strict={strict_exact}/{total} exact "
            f"(cancellation_rows_exact={cancel_ok}, grouped_fp16_diff_rows={grouped_diff_rows}, "
            f"{time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        return {
            "skipped": False,
            "strict_exact_matches": strict_exact,
            "strict_total_elements": total,
            "cancellation_rows_exact": cancel_ok,
            "grouped_fp16_diff_rows": grouped_diff_rows,
            "cycles": strict.get("cycles"),
            "all_passed": passed,
            "wall_s": round(time.perf_counter() - t0, 2),
        }


def run_layout_construction_tests() -> dict:
    """§5.3: Run 6-target minimum-movement layout construction pytest suite."""
    t0 = time.perf_counter()
    tests = [
        "tests/pim/test_layout_construction.py",
        "tests/pim/test_movement_construction_pipeline.py",
        "tests/pim/test_aim_virtual_study.py",
    ]
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    if str(ALLO_ROOT) not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (
            f"{existing}{os.pathsep}{ALLO_ROOT}" if existing else str(ALLO_ROOT)
        )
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
    print(
        f"[layout-tests] {summary_line} ({time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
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
    parser.add_argument(
        "--skip-portability",
        action="store_true",
        help="Skip Samsung FP16 source-order portability run",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    ensure_benchmarks_on_path()
    baselines = load_paper_baselines()
    t_start = time.perf_counter()

    virtual_aim = run_virtual_aim_study(baselines)
    portability = (
        {"skipped": True, "all_passed": True}
        if args.skip_portability
        else run_fp16_portability()
    )
    layout_tests = run_layout_construction_tests()

    payload = {
        "study": "compiler_studies",
        "virtual_aim_study": virtual_aim,
        "fp16_portability": portability,
        "layout_construction_tests": layout_tests,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "all_passed": (
            virtual_aim["all_passed"]
            and portability["all_passed"]
            and layout_tests["all_passed"]
        ),
    }
    out_path = args.out or (results_dir() / "compiler_studies.json")
    write_json(out_path, payload)

    print("\n### Virtual-Backend AiM Architecture Sweep (§5.7, Llama2-7B FFN)")
    paper_v = {
        c["row_elements"]: c for c in baselines["virtual_aim_study"]["configs"]
    }
    print(
        format_markdown_table(
            [
                "Row Payload (BF16)",
                "GB (KiB)",
                "MAC_ABK",
                "WR_GB",
                "Trace Lines",
                "Paper Pred Spdup",
                "Repro Pred Spdup",
                "Status",
            ],
            [
                [
                    str(r["row_elements"]),
                    str(r["gb_kib"]),
                    str(r["mac_abk"]),
                    str(r["wr_gb"]),
                    str(r["trace_lines"]),
                    f"{paper_v[r['row_elements']]['paper_pred_speedup']:.3f}x",
                    f"{r['predicted_speedup']:.3f}x",
                    "PASS" if r["expected_counts_match"] else "FAIL",
                ]
                for r in virtual_aim["rows"]
            ],
        )
    )

    if not portability.get("skipped"):
        print("\n### Workload Portability: FP16 Source-Order GEMV 4096x256 (§5.2)")
        print(
            format_markdown_table(
                ["Check", "Observed", "Status"],
                [
                    [
                        "Samsung PIMSimulator (strict source-order)",
                        f"{portability['strict_exact_matches']} / {portability['strict_total_elements']} bit-exact (cycles={portability['cycles']})",
                        "PASS" if portability["all_passed"] else "FAIL",
                    ],
                    [
                        "Rounding-sensitive cancellation rows",
                        f"exact={portability['cancellation_rows_exact']}; grouped FP16 differs on {portability['grouped_fp16_diff_rows']} rows",
                        "PASS" if portability["cancellation_rows_exact"] else "FAIL",
                    ],
                ],
            )
        )

    print("\n### 6-Target Minimum-Movement Layout Construction (§5.3)")
    print(f"- pytest: `{layout_tests['summary']}`")
    print(f"\nSaved results to {out_path}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
