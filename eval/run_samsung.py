# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce Samsung HBM-PIM evaluation (Table eval-samsung & XOR swizzle)."""

from __future__ import annotations

import argparse
import importlib.util
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from eval.common import (
    ALLO_ROOT,
    ensure_benchmarks_on_path,
    format_markdown_table,
    load_paper_baselines,
    results_dir,
    write_json,
)

_CYCLES_RE = re.compile(r"^PIM_LAYOUT_CYCLES\s+cycles=(\d+)", re.MULTILINE)


def _load_gemv_workloads():
    path = (
        ALLO_ROOT
        / "tests"
        / "pim"
        / "samsung_hbm_pim"
        / "gemv"
        / "workload.py"
    )
    spec = importlib.util.spec_from_file_location("ae_samsung_gemv_workload", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_gemv_rows(baselines: dict, cases_filter: set[str] | None) -> list[dict]:
    import allo
    from allo.pim.costs import samsung_cost
    from allo.pim.targets import build_samsung_target
    from allo.spmw_samsung import samsung_vendor_gemv_layout

    workloads = _load_gemv_workloads()
    target = build_samsung_target()
    rows_out = []

    for row in baselines["samsung"]["gemv"]:
        case_id = row["case_id"]
        if cases_filter and case_id not in cases_filter:
            continue
        workload, M, K = workloads.CASES[case_id]
        t0 = time.perf_counter()

        default_compiled = allo.compile(
            workload, target, samsung_cost, reduction_order="reassociate"
        )
        vendor_compiled = allo.compile(
            workload,
            target,
            samsung_cost,
            layout=samsung_vendor_gemv_layout(target, default_compiled.trace),
            reduction_order="reassociate",
        )

        rng = np.random.default_rng(0)
        W = (rng.standard_normal((M, K)) * 0.1).astype(np.float16)
        x = (rng.standard_normal(K) * 0.1).astype(np.float16)
        ref = W.astype(np.float32) @ x.astype(np.float32)

        y_vendor = np.zeros(M, dtype=np.float16)
        res_vendor = vendor_compiled(W, x, y_vendor)
        np.testing.assert_allclose(
            y_vendor.astype(np.float32), ref, rtol=1e-2, atol=1e-2
        )

        y_default = np.zeros(M, dtype=np.float16)
        res_default = default_compiled(W, x, y_default)
        np.testing.assert_allclose(
            y_default.astype(np.float32), ref, rtol=1e-2, atol=1e-2
        )

        elapsed = time.perf_counter() - t0
        vendor_cycles = int(res_vendor.cycles)
        default_cycles = int(res_default.cycles)
        paper_cycles = int(row["paper_tenon_cycles"])
        base_cycles = int(row["baseline_cycles"])

        record = {
            "case_id": case_id,
            "shape": row["shape"],
            "baseline_cycles": base_cycles,
            "paper_tenon_cycles": paper_cycles,
            "repro_vendor_equiv_cycles": vendor_cycles,
            "repro_default_cycles": default_cycles,
            "vendor_equiv_speedup": round(base_cycles / vendor_cycles, 3),
            "default_speedup": round(base_cycles / default_cycles, 3),
            "numerically_verified": True,
            "matches_or_beats_paper": (
                vendor_cycles == paper_cycles and default_cycles <= paper_cycles
            ),
            "wall_s": round(elapsed, 2),
        }
        rows_out.append(record)
        print(
            f"[samsung] {case_id:16s} paper={paper_cycles:5d} "
            f"vendor_equiv={vendor_cycles:5d} default={default_cycles:5d} "
            f"(speedup={record['default_speedup']:.2f}x, {elapsed:.1f}s)",
            flush=True,
        )
    return rows_out


def run_xor_swizzle_ablation(baselines: dict) -> dict:
    from allo.pim.samsung_layout_swizzle import (
        SamsungBankGeometry,
        build_identity_layout,
        format_simulator_trace,
        select_autoscheduled_xor_layout,
    )
    from allo.spmw_simenv import pimsim_root

    root = pimsim_root()
    if root is None:
        raise RuntimeError("PIMSIMULATOR_ROOT not found")

    t0 = time.perf_counter()
    geom = SamsungBankGeometry(bank_count=2, tile_count=2, column_count=1)
    ident = build_identity_layout(geom)
    xor_sel = select_autoscheduled_xor_layout(geom)

    probe_script = ALLO_ROOT / "scripts" / "run_pimsim_layout_trace.py"
    measured = {}
    with tempfile.TemporaryDirectory(prefix="tenon_ae_xor_") as tmp:
        tmp_path = Path(tmp)
        for name, layout in (("identity", ident), ("xor", xor_sel.layout)):
            trace_file = tmp_path / f"{name}.trace"
            trace_file.write_text(
                format_simulator_trace(layout, geom), encoding="utf-8"
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(probe_script),
                    "--pimsim-root",
                    str(root),
                    str(trace_file),
                ],
                cwd=ALLO_ROOT,
                capture_output=True,
                text=True,
                check=False,
                timeout=600,
            )
            combined = proc.stdout + proc.stderr
            if proc.returncode != 0:
                raise RuntimeError(
                    f"layout swizzle probe failed for {name}:\n{combined[-1500:]}"
                )
            m = _CYCLES_RE.search(combined)
            if m is None:
                raise RuntimeError(
                    f"no PIM_LAYOUT_CYCLES line in output for {name}:\n{combined[-1000:]}"
                )
            measured[name] = int(m.group(1))

    elapsed = time.perf_counter() - t0
    ref = baselines["samsung"]["layout_swizzle"]
    speedup = measured["identity"] / measured["xor"]
    out = {
        "paper_identity_cycles": ref["identity_cycles"],
        "paper_xor_cycles": ref["synthesized_xor_cycles"],
        "repro_identity_cycles": measured["identity"],
        "repro_xor_cycles": measured["xor"],
        "repro_speedup": round(speedup, 3),
        "conflict_free": bool(
            xor_sel.layout.describes_conflict_free(
                bank_dims=("bank",), varying_inputs=("tile",)
            )
        ),
        "exact_match": (
            measured["identity"] == ref["identity_cycles"]
            and measured["xor"] == ref["synthesized_xor_cycles"]
        ),
        "wall_s": round(elapsed, 2),
    }
    print(
        f"[samsung] xor_swizzle     paper={ref['identity_cycles']}->{ref['synthesized_xor_cycles']} "
        f"repro={measured['identity']}->{measured['xor']} ({speedup:.2f}x, {elapsed:.1f}s)",
        flush=True,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="*", help="Optional subset of GEMV case IDs to run"
    )
    parser.add_argument(
        "--skip-swizzle",
        action="store_true",
        help="Skip the XOR bank-swizzle layout ablation",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    ensure_benchmarks_on_path()
    from allo.spmw_simenv import samsung_unavailable_reason

    reason = samsung_unavailable_reason()
    if reason is not None:
        print(f"ERROR: Samsung PIMSimulator unavailable: {reason}", file=sys.stderr)
        return 2

    baselines = load_paper_baselines()
    t_start = time.perf_counter()
    gemv_rows = run_gemv_rows(baselines, set(args.cases) if args.cases else None)
    swizzle = None if args.skip_swizzle else run_xor_swizzle_ablation(baselines)

    payload = {
        "backend": "samsung_hbm_pim",
        "gemv": gemv_rows,
        "layout_swizzle": swizzle,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "all_passed": all(r["matches_or_beats_paper"] for r in gemv_rows)
        and (swizzle is None or swizzle["exact_match"]),
    }
    out_path = args.out or (results_dir() / "samsung.json")
    write_json(out_path, payload)

    print("\n### Samsung HBM-PIM GEMV (Table eval-samsung)")
    print(
        format_markdown_table(
            [
                "Shape",
                "PIMSim Base",
                "Paper Tenon",
                "Repro (Vendor-Eq)",
                "Repro (Default)",
                "Default Speedup",
                "Verified",
            ],
            [
                [
                    r["shape"],
                    f"{r['baseline_cycles']:,}",
                    f"{r['paper_tenon_cycles']:,}",
                    f"{r['repro_vendor_equiv_cycles']:,}",
                    f"{r['repro_default_cycles']:,}",
                    f"{r['default_speedup']:.2f}x",
                    "PASS" if r["matches_or_beats_paper"] else "FAIL",
                ]
                for r in gemv_rows
            ],
        )
    )
    if swizzle is not None:
        print("\n### Samsung Bank-Swizzle Ablation (Table eval-layout-mechanisms)")
        print(
            format_markdown_table(
                ["Metric", "Paper", "Reproduced", "Status"],
                [
                    [
                        "Identity -> Synthesized XOR (cycles)",
                        f"{swizzle['paper_identity_cycles']} -> {swizzle['paper_xor_cycles']}",
                        f"{swizzle['repro_identity_cycles']} -> {swizzle['repro_xor_cycles']} ({swizzle['repro_speedup']:.2f}x)",
                        "PASS" if swizzle["exact_match"] else "FAIL",
                    ]
                ],
            )
        )
    print(f"\nSaved results to {out_path}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
