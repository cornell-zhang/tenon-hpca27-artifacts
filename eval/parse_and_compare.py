# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Aggregate all results/*.json into a single Markdown report (results/SUMMARY.md)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval.common import format_markdown_table, load_paper_baselines, results_dir


def _load_if_exists(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_summary(res_dir: Path) -> str:
    baselines = load_paper_baselines()
    sections: list[str] = [
        "# Tenon HPCA'27 Artifact Evaluation — Reproduced Results Summary",
        "",
        "This report compares live reproduced measurements in `results/*.json` "
        "against the frozen HPCA'27 paper tables and figures.",
        "",
    ]

    # Top-level checklist
    overview_rows = []
    files = [
        ("Samsung HBM-PIM (Table eval-samsung + XOR swizzle)", "samsung.json"),
        ("SK hynix AiM vs. CENT (Table eval-skhynix, 14 rows)", "aim.json"),
        ("UPMEM 1-DPU 16 Kernels (Figure eval-upmem)", "upmem.json"),
        ("AttAcc GPT-13B Tiling, Decode & Compile (Figs & Table)", "attacc.json"),
        ("Compiler Studies (§5.7 Virtual AiM, §5.2 FP16, §5.3 Layout)", "compiler_studies.json"),
        ("GSI Gemini-I & II Offline Codegen + Archived HW (Tables)", "gsi_offline.json"),
    ]
    loaded = {}
    for label, fname in files:
        data = _load_if_exists(res_dir / fname)
        loaded[fname] = data
        if data is None:
            overview_rows.append([label, "NOT RUN", "-"])
        else:
            status = "PASS" if data.get("all_passed") else "CHECK"
            wall = f"{data.get('total_wall_s', 0):.1f} s"
            overview_rows.append([label, status, wall])

    sections.append("## Overview")
    sections.append("")
    sections.append(format_markdown_table(["Experiment", "Status", "Wall Time"], overview_rows))
    sections.append("")

    # 1. Samsung
    if loaded["samsung.json"]:
        d = loaded["samsung.json"]
        sections.append("## 1. Samsung HBM-PIM (Table `eval-samsung` & `eval-layout-mechanisms`)")
        sections.append("")
        sections.append(
            format_markdown_table(
                ["Shape", "PIMSim Base", "Paper Tenon", "Repro (Vendor-Eq)", "Repro (Default)", "Default Spdup", "Status"],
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
                    for r in d["gemv"]
                ],
            )
        )
        if d.get("layout_swizzle"):
            sw = d["layout_swizzle"]
            sections.append("")
            sections.append(
                f"- **Bank-swizzle XOR layout ablation**: Identity `{sw['repro_identity_cycles']}` -> "
                f"Synthesized XOR `{sw['repro_xor_cycles']}` cycles (`{sw['repro_speedup']:.2f}x`; "
                f"paper: `{sw['paper_identity_cycles']} -> {sw['paper_xor_cycles']}`)."
            )
        sections.append("")

    # 2. SK hynix AiM
    if loaded["aim.json"]:
        d = loaded["aim.json"]
        sections.append("## 2. SK hynix AiM vs. CENT (Table `eval-skhynix`, timing-only)")
        sections.append("")
        rows = [
            [
                r["label"],
                f"{r['cent_cycles']:,}",
                f"{r['paper_tenon_cycles']:,}",
                f"{r['repro_tenon_cycles']:,}",
                f"{r['paper_speedup']:.2f}x",
                f"{r['repro_speedup']:.2f}x",
                "PASS" if r["matches_or_beats_paper"] else "FAIL",
            ]
            for r in d["rows"]
        ]
        rows.append(
            [
                "**Geometric Mean**",
                "-",
                "-",
                "-",
                f"**{d['paper_geomean_speedup']:.2f}x**",
                f"**{d['repro_geomean_speedup']:.2f}x**",
                "PASS" if d["all_passed"] else "FAIL",
            ]
        )
        sections.append(
            format_markdown_table(
                ["Kernel", "CENT", "Paper Tenon", "Repro Tenon", "Paper Spdup", "Repro Spdup", "Status"],
                rows,
            )
        )
        sections.append("")

    # 3. UPMEM
    if loaded["upmem.json"]:
        d = loaded["upmem.json"]
        sections.append("## 3. UPMEM 1-DPU 16 Kernels (Figure `eval_upmem` / Table `eval-upmem`)")
        sections.append("")
        rows = [
            [
                r["label"],
                f"{r['best_baseline_ms']:.4f}",
                f"{r['paper_tenon_ms']:.4f}",
                f"{r['repro_tenon_ms']:.4f}",
                f"{r['paper_speedup']:.3f}x",
                f"{r['repro_speedup']:.3f}x",
                "PASS" if r["matches_or_beats_paper"] else "FAIL",
            ]
            for r in d["rows"]
        ]
        rows.append(
            [
                "**Geometric Mean**",
                "-",
                "-",
                "-",
                f"**{d['paper_geomean_speedup']:.3f}x**",
                f"**{d['repro_geomean_speedup']:.3f}x**",
                "PASS" if d["all_passed"] else "FAIL",
            ]
        )
        sections.append(
            format_markdown_table(
                ["Workload", "Best Base (ms)", "Paper (ms)", "Repro (ms)", "Paper Spdup", "Repro Spdup", "Status"],
                rows,
            )
        )
        sections.append("")

    # 4. AttAcc
    if loaded["attacc.json"]:
        d = loaded["attacc.json"]
        sel = d["selector_timing"]
        sections.append(f"## 4. AttAcc GPT-13B Tiling, Decode & Compile (`mode={d['mode']}`)")
        sections.append("")
        sections.append(
            f"- **Selector (500 instances, {sel['candidates']:,} candidates)**: "
            f"`{sel['first_minimum_equals_paper']}/{sel['instances']}` exact match to paper selection "
            f"in `{sel['enumerate_count_cost_select_cpu_s']:.2f} s` CPU time."
        )
        if d.get("kernels"):
            sections.append("")
            sections.append(
                format_markdown_table(
                    ["Kernel", "Fixed (ms)", "Paper Tenon (ms)", "Repro Tenon (ms)", "Paper Spdup", "Repro Spdup"],
                    [
                        [
                            r["label"],
                            f"{r['fixed_ms']:.5f}",
                            f"{r['paper_tenon_ms']:.5f}",
                            f"{r['repro_tenon_ms']:.5f}",
                            f"{r['paper_tenon_speedup']:.2f}x",
                            f"{r['repro_tenon_speedup']:.2f}x",
                        ]
                        for r in d["kernels"]
                    ],
                )
            )
        if d.get("e2e"):
            sections.append("")
            sections.append(
                format_markdown_table(
                    ["Config", "Base+DCC", "Base+Tenon (Paper)", "Base+Tenon (Repro)", "Full+DCC", "Full+Tenon (Paper)", "Full+Tenon (Repro)"],
                    [
                        [
                            r["label"],
                            f"{r['dcc_base_speedup']:.2f}x",
                            f"{r['paper_base_tenon']:.2f}x",
                            f"{r['tenon_base_speedup']:.2f}x",
                            f"{r['dcc_full_speedup']:.2f}x",
                            f"{r['paper_full_tenon']:.2f}x",
                            f"{r['tenon_full_speedup']:.2f}x",
                        ]
                        for r in d["e2e"]
                    ],
                )
            )
        sections.append("")

    # 5. Compiler studies
    if loaded["compiler_studies.json"]:
        d = loaded["compiler_studies.json"]
        paper_v = {c["row_elements"]: c for c in baselines["virtual_aim_study"]["configs"]}
        sections.append("## 5. Compiler Studies (§5.7 Virtual-Backend Sweep, §5.2 Portability, §5.3 Layout)")
        sections.append("")
        sections.append(
            format_markdown_table(
                ["Row (BF16)", "GB (KiB)", "MAC_ABK", "WR_GB", "Trace Lines", "Paper Pred", "Repro Pred", "Status"],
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
                    for r in d["virtual_aim_study"]["rows"]
                ],
            )
        )
        port = d.get("fp16_portability", {})
        if not port.get("skipped"):
            sections.append("")
            sections.append(
                f"- **FP16 Source-Order Portability (Samsung 4096x256)**: "
                f"strict `{port['strict_exact_matches']}/{port['strict_total_elements']}` bit-exact "
                f"(cancellation rows exact: `{port['cancellation_rows_exact']}`; "
                f"regrouped FP16 differs on `{port['grouped_fp16_diff_rows']}` rows)."
            )
        sections.append(
            f"- **6-Target Minimum-Movement Layout Construction**: `{d['layout_construction_tests']['summary']}`"
        )
        sections.append("")

    # 6. GSI Gemini-I / II offline + archived HW
    if loaded["gsi_offline.json"]:
        d = loaded["gsi_offline.json"]
        sections.append("## 6. GSI Gemini-I & Gemini-II (Offline Codegen + Archived Physical-Board Results)")
        sections.append("")
        sections.append(
            "> Physical GSI Gemini-I / Gemini-II cards and proprietary SDKs are required for live "
            "hardware profiling. All 10 paper workloads were compiled live offline; archived "
            "board measurements are summarized below."
        )
        sections.append("")
        sections.append(
            format_markdown_table(
                ["Gemini-I Kernel", "Offline Codegen", "Paper Expert", "Paper Tenon", "Archived HW Median"],
                [
                    [
                        r["label"],
                        "PASS" if r["compiled_offline"] else "FAIL",
                        f"{r['paper_expert_cycles']:,.1f}",
                        f"{r['paper_tenon_cycles']:,.1f}",
                        f"{r['archived_tenon_median_cycles']:,.1f}",
                    ]
                    for r in d["gemini_v1"]["rows"]
                ],
            )
        )
        sections.append("")
        sections.append(
            format_markdown_table(
                ["Gemini-II Kernel", "Offline Codegen", "Paper GTML", "Paper Tenon", "Archived HW Median"],
                [
                    [
                        r["label"],
                        "PASS" if r["compiled_offline"] else "FAIL",
                        f"{r['paper_gtml_cycles']:.3f}",
                        f"{r['paper_tenon_cycles']:.3f}",
                        f"{r['archived_tenon_median_cycles']:.3f}",
                    ]
                    for r in d["gemini_v2"]["rows"]
                ],
            )
        )
        sections.append("")

    return "\n".join(sections)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rdir = args.results_dir or results_dir()
    md = build_summary(rdir)
    out = args.out or (rdir / "SUMMARY.md")
    out.write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\nWrote consolidated summary to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
