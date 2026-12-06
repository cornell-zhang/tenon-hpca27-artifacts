# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce UPMEM 16-kernel evaluation (Figure eval-upmem / Table eval-upmem)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from eval.common import (
    FIXTURES_DIR,
    ensure_benchmarks_on_path,
    format_markdown_table,
    geomean,
    load_paper_baselines,
    results_dir,
    write_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="*",
        help="Optional subset of UPMEM case IDs (default: all 16 kernels)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    ensure_benchmarks_on_path()
    import allo
    from allo.pim.costs import upmem_cost
    from allo.pim.targets import build_upmem_target
    from allo.spmw_simenv import upmem_unavailable_reason
    from benchmarks.upmem.workloads import (
        build_case,
        canonical_inputs,
        check_outputs,
        numpy_reference,
    )

    reason = upmem_unavailable_reason()
    if reason is not None:
        print(f"ERROR: UPMEM uPIMulator unavailable: {reason}", file=sys.stderr)
        return 2

    baselines = load_paper_baselines()
    clock_cycles_per_ms = baselines["upmem"]["clock_mhz"] * 1000.0
    cases_filter = set(args.cases) if args.cases else None
    t_start = time.perf_counter()
    rows_out = []

    for row in baselines["upmem"]["rows"]:
        case_id = row["case_id"]
        if cases_filter and case_id not in cases_filter:
            continue
        t0 = time.perf_counter()
        workload, host_program = build_case(case_id)
        compiled = allo.compile(
            workload,
            build_upmem_target(),
            upmem_cost,
            **({"host_moves": host_program} if host_program is not None else {}),
        )
        inputs = canonical_inputs(case_id, root=FIXTURES_DIR)
        ref = numpy_reference(case_id, {k: v.copy() for k, v in inputs.items()})
        res = compiled(**inputs)
        check_outputs(case_id, inputs, ref)
        elapsed = time.perf_counter() - t0

        cycles = int(res.cycles)
        repro_ms = cycles / clock_cycles_per_ms
        paper_cycles = int(row["paper_tenon_cycles"])
        paper_ms = float(row["paper_tenon_ms"])
        candidates = [
            v
            for v in (row["atim_ms"], row["simplepim_ms"], row["cinm_ms"])
            if v is not None
        ]
        best_base_ms = min(candidates)
        repro_sp = best_base_ms / repro_ms
        paper_sp = best_base_ms / paper_ms

        record = {
            "case_id": case_id,
            "label": row["label"],
            "shape": row["shape"],
            "atim_ms": row["atim_ms"],
            "simplepim_ms": row["simplepim_ms"],
            "cinm_ms": row["cinm_ms"],
            "best_baseline_ms": best_base_ms,
            "paper_tenon_cycles": paper_cycles,
            "paper_tenon_ms": paper_ms,
            "repro_tenon_cycles": cycles,
            "repro_tenon_ms": round(repro_ms, 6),
            "paper_speedup": round(paper_sp, 3),
            "repro_speedup": round(repro_sp, 3),
            "exact_cycles_match": cycles == paper_cycles,
            "matches_or_beats_paper": cycles <= paper_cycles,
            "numerically_verified": True,
            "wall_s": round(elapsed, 2),
        }
        rows_out.append(record)
        print(
            f"[upmem] {case_id:13s} paper={paper_cycles:9d} cyc "
            f"repro={cycles:9d} cyc ({repro_ms:.4f} ms, "
            f"best/Tenon={repro_sp:.3f}x, {elapsed:.1f}s)",
            flush=True,
        )

    repro_gm = geomean(r["repro_speedup"] for r in rows_out)
    paper_gm = geomean(r["paper_speedup"] for r in rows_out)
    payload = {
        "backend": "upmem",
        "clock_mhz": baselines["upmem"]["clock_mhz"],
        "rows": rows_out,
        "paper_geomean_speedup": round(paper_gm, 3),
        "repro_geomean_speedup": round(repro_gm, 3),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "all_passed": all(r["matches_or_beats_paper"] for r in rows_out),
    }
    out_path = args.out or (results_dir() / "upmem.json")
    write_json(out_path, payload)

    print("\n### UPMEM 1-DPU 16-Kernel Latency (Figure eval-upmem / Table eval-upmem)")
    table_rows = [
        [
            r["label"],
            f"{r['best_baseline_ms']:.4f}",
            f"{r['paper_tenon_ms']:.4f}",
            f"{r['repro_tenon_ms']:.4f}",
            f"{r['paper_speedup']:.3f}x",
            f"{r['repro_speedup']:.3f}x",
            "PASS" if r["matches_or_beats_paper"] else "FAIL",
        ]
        for r in rows_out
    ]
    table_rows.append(
        [
            "**Geometric Mean**",
            "-",
            "-",
            "-",
            f"**{paper_gm:.3f}x**",
            f"**{repro_gm:.3f}x**",
            "PASS" if payload["all_passed"] else "FAIL",
        ]
    )
    print(
        format_markdown_table(
            [
                "Workload",
                "Best Base (ms)",
                "Paper (ms)",
                "Repro (ms)",
                "Paper Spdup",
                "Repro Spdup",
                "Status",
            ],
            table_rows,
        )
    )
    print(f"\nSaved results to {out_path}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
