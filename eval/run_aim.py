# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce SK hynix AiM vs. CENT evaluation (Table eval-skhynix, all 14 rows)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from eval.common import (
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
        "--cases", nargs="*", help="Optional subset of AiM case IDs to run"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    ensure_benchmarks_on_path()
    import allo
    from allo.pim.costs import aim_cost
    from allo.pim.targets import build_aim_target
    from allo.spmw_simenv import aim_unavailable_reason
    from benchmarks.cent_aim.workloads import build_case

    reason = aim_unavailable_reason()
    if reason is not None:
        print(f"ERROR: SK hynix AiM simulator unavailable: {reason}", file=sys.stderr)
        return 2

    baselines = load_paper_baselines()
    cases_filter = set(args.cases) if args.cases else None
    t_start = time.perf_counter()
    rows_out = []

    for row in baselines["aim"]["rows"]:
        case_id = row["case_id"]
        if cases_filter and case_id not in cases_filter:
            continue
        t0 = time.perf_counter()
        case = build_case(case_id)
        compiled = allo.compile(
            case.region,
            build_aim_target(),
            aim_cost,
            host_moves=case.host_program,
            reduction_order="reassociate",
        )
        res = compiled.run_backend()
        elapsed = time.perf_counter() - t0

        cycles = int(res.cycles)
        cent = int(row["cent_cycles"])
        paper = int(row["paper_tenon_cycles"])
        paper_sp = cent / paper
        repro_sp = cent / cycles
        record = {
            "case_id": case_id,
            "label": row["label"],
            "cent_cycles": cent,
            "paper_tenon_cycles": paper,
            "repro_tenon_cycles": cycles,
            "paper_speedup": round(paper_sp, 3),
            "repro_speedup": round(repro_sp, 3),
            "matches_or_beats_paper": cycles <= paper,
            "wall_s": round(elapsed, 2),
        }
        rows_out.append(record)
        print(
            f"[aim] {case_id:22s} CENT={cent:7d} paper={paper:7d} "
            f"repro={cycles:7d} ({repro_sp:.2f}x, {elapsed:.1f}s)",
            flush=True,
        )

    repro_gm = geomean(r["repro_speedup"] for r in rows_out)
    paper_gm = geomean(r["paper_speedup"] for r in rows_out)
    payload = {
        "backend": "sk_hynix_aim",
        "execution_kind": "simulator-timing-only",
        "rows": rows_out,
        "paper_geomean_speedup": round(paper_gm, 3),
        "repro_geomean_speedup": round(repro_gm, 3),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "all_passed": all(r["matches_or_beats_paper"] for r in rows_out),
    }
    out_path = args.out or (results_dir() / "aim.json")
    write_json(out_path, payload)

    print("\n### SK hynix AiM vs. CENT (Table eval-skhynix, timing-only Ramulator2)")
    table_rows = [
        [
            r["label"],
            f"{r['cent_cycles']:,}",
            f"{r['paper_tenon_cycles']:,}",
            f"{r['repro_tenon_cycles']:,}",
            f"{r['paper_speedup']:.2f}x",
            f"{r['repro_speedup']:.2f}x",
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
            f"**{paper_gm:.2f}x**",
            f"**{repro_gm:.2f}x**",
            "PASS" if payload["all_passed"] else "FAIL",
        ]
    )
    print(
        format_markdown_table(
            [
                "Kernel",
                "CENT (cyc)",
                "Paper Tenon",
                "Repro Tenon",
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
