# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce AttAcc GPT-13B tiling, full-model decode, and compile-time study.

Covers:
  - Table eval-attacc-compile (500 instances, 668,575 candidates, selector time)
  - Figure eval_attacc_kernels / Table eval-attacc-kernels (QKV, Proj, Score B=1/4)
  - Figure eval_attacc_e2e / Table eval-attacc-e2e-detail (6 GPT-13B decode configs)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
import threading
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


def _run_module(module: str, args: list[str], *, env: dict) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", module, *args]
    return subprocess.run(
        cmd,
        cwd=ALLO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def _env_with_benchmarks() -> dict:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    # Append allo root so `benchmarks.*` resolves without shadowing installed `allo` wheel
    if str(ALLO_ROOT) not in existing.split(os.pathsep):
        env["PYTHONPATH"] = (
            f"{existing}{os.pathsep}{ALLO_ROOT}" if existing else str(ALLO_ROOT)
        )
    return env


def run_selector_timing(env: dict) -> dict:
    t0 = time.perf_counter()
    proc = _run_module("benchmarks.attacc.scripts.selector_timing", [], env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"selector_timing failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    data["wall_s"] = round(time.perf_counter() - t0, 2)
    print(
        f"[attacc] selector_timing  instances={data['instances']} "
        f"candidates={data['candidates']:,} "
        f"select_cpu={data['enumerate_count_cost_select_cpu_s']:.2f}s "
        f"paper_match={data['first_minimum_equals_paper']}/{data['instances']}",
        flush=True,
    )
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run selector timing + QKV/Proj simulations + limited (16) score shapes "
        "(skips full E2E composition which requires all 248 score shapes)",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Run only the 500-instance analytical selector timing (no Ramulator2)",
    )
    parser.add_argument(
        "--reuse-sessions",
        action="store_true",
        help="Reuse existing results/attacc_sessions/attacc_*.json files instead of re-simulating",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    ensure_benchmarks_on_path()
    baselines = load_paper_baselines()
    out_dir = results_dir() / "attacc_sessions"
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _env_with_benchmarks()

    t_start = time.perf_counter()
    selector = run_selector_timing(env)

    kernel_rows = []
    e2e_rows = []
    sim_available = bool(
        os.environ.get("ATTACC_DCC_ROOT") and os.environ.get("ATTACC_RAMULATOR")
    )

    if not args.compile_only:
        if not sim_available:
            print(
                "ERROR: ATTACC_DCC_ROOT and ATTACC_RAMULATOR must be set for "
                "Ramulator2-AttAcc simulation (pass --compile-only for selector only).",
                file=sys.stderr,
            )
            return 2

        session_files = {}
        for row_name in ("qkv_b1", "qkv_b4", "proj_b1", "proj_b4"):
            t0 = time.perf_counter()
            sess_path = out_dir / f"attacc_{row_name}.json"
            if not (args.reuse_sessions and sess_path.is_file()):
                proc = _run_module(
                    "benchmarks.attacc.scripts.run_ramulator",
                    ["--row", row_name, "--fixed-baseline", "--out", str(sess_path)],
                    env=env,
                )
                if proc.returncode != 0:
                    print(proc.stdout, file=sys.stderr)
                    print(proc.stderr, file=sys.stderr)
                    return 1
            session_files[row_name] = sess_path
            sess = json.loads(sess_path.read_text(encoding="utf-8"))
            summary = sess["summary"]
            sel_ms = float(summary["mean_milliseconds_selected"])
            fix_ms = float(summary["mean_milliseconds_fixed_baseline"])
            print(
                f"[attacc] {row_name:10s} fixed={fix_ms:.5f} ms "
                f"tenon={sel_ms:.5f} ms ({fix_ms / sel_ms:.2f}x, {time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

        print_lock = threading.Lock()
        total_score_shapes = 16 if args.quick else 248

        def _run_score_row(row_name: str):
            t0 = time.perf_counter()
            sess_path = out_dir / f"attacc_{row_name}.json"
            if args.reuse_sessions and sess_path.is_file():
                return row_name, sess_path, 0, "", "", time.perf_counter() - t0
            extra = ["--limit", "16", "--fixed-baseline"] if args.quick else []
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.attacc.scripts.run_ramulator",
                "--row",
                row_name,
                *extra,
                "--out",
                str(sess_path),
            ]
            proc = subprocess.Popen(
                cmd,
                cwd=ALLO_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            stdout_lines: list[str] = []
            done_shapes = 0
            assert proc.stdout is not None
            for line in proc.stdout:
                stdout_lines.append(line)
                if "shared-pipeline" in line:
                    done_shapes += 1
                    if done_shapes == 1 or done_shapes == total_score_shapes or done_shapes % 4 == 0:
                        with print_lock:
                            print(
                                f"[attacc] {row_name:10s} progress {done_shapes}/{total_score_shapes} "
                                f"({time.perf_counter() - t0:.0f}s)",
                                flush=True,
                            )
            stderr_text = proc.stderr.read() if proc.stderr is not None else ""
            rc = proc.wait()
            return row_name, sess_path, rc, "".join(stdout_lines), stderr_text, time.perf_counter() - t0

        with ThreadPoolExecutor(max_workers=2) as pool:
            score_results = list(pool.map(_run_score_row, ("score_b1", "score_b4")))

        for row_name, sess_path, rc, out_text, err_text, elapsed in score_results:
            if rc != 0:
                print(out_text, file=sys.stderr)
                print(err_text, file=sys.stderr)
                return 1
            session_files[row_name] = sess_path
            sess = json.loads(sess_path.read_text(encoding="utf-8"))
            summary = sess["summary"]
            sel_ms = float(summary["mean_milliseconds_selected"])
            print(
                f"[attacc] {row_name:10s} shapes={summary['shapes']} "
                f"mean_tenon={sel_ms:.5f} ms ({elapsed:.1f}s)",
                flush=True,
            )

        for ref in baselines["attacc"]["kernels"]["rows"]:
            rname = ref["row"]
            sess = json.loads(session_files[rname].read_text(encoding="utf-8"))
            sel_ms = float(sess["summary"]["mean_milliseconds_selected"])
            fix_ms = float(
                sess["summary"].get(
                    "mean_milliseconds_fixed_baseline", ref["fixed_ms"]
                )
            )
            repro_sp = fix_ms / sel_ms
            kernel_rows.append(
                {
                    "row": rname,
                    "label": ref["label"],
                    "shapes": int(sess["summary"]["shapes"]),
                    "fixed_ms": round(fix_ms, 5),
                    "dcc_ms": ref["dcc_ms"],
                    "paper_tenon_ms": ref["paper_tenon_ms"],
                    "repro_tenon_ms": round(sel_ms, 5),
                    "dcc_speedup": ref["dcc_speedup"],
                    "paper_tenon_speedup": ref["paper_tenon_speedup"],
                    "repro_tenon_speedup": round(repro_sp, 2),
                }
            )

        if not args.quick:
            t0 = time.perf_counter()
            e2e_path = out_dir / "attacc_e2e.json"
            proc = _run_module(
                "benchmarks.attacc.scripts.compose_e2e",
                [
                    "--sessions",
                    *(str(session_files[k]) for k in (
                        "qkv_b1",
                        "qkv_b4",
                        "proj_b1",
                        "proj_b4",
                        "score_b1",
                        "score_b4",
                    )),
                    "--out",
                    str(e2e_path),
                ],
                env=env,
            )
            if proc.returncode != 0:
                print(proc.stdout, file=sys.stderr)
                print(proc.stderr, file=sys.stderr)
                return 1
            e2e_raw = json.loads(e2e_path.read_text(encoding="utf-8"))
            ref_by_key = {
                (c["lin"], c["lout"], c["batch"]): c
                for c in baselines["attacc"]["e2e"]["configs"]
            }
            for cfg in e2e_raw["configs"]:
                key = (cfg["lin"], cfg["lout"], cfg["batch"])
                ref = ref_by_key[key]
                v_t = cfg["variants"]["tenon"]
                v_d = cfg["variants"].get("dcc")
                v_f = cfg["variants"].get("fixed")
                e2e_rows.append(
                    {
                        "label": ref["label"],
                        "lin": cfg["lin"],
                        "lout": cfg["lout"],
                        "batch": cfg["batch"],
                        "gpu_roofline_ms": round(cfg["gpu_roofline_ms"], 4),
                        "fixed_base_speedup": round(v_f["base_speedup"], 2) if v_f else None,
                        "fixed_full_speedup": round(v_f["full_speedup"], 2) if v_f else None,
                        "dcc_base_speedup": round(v_d["base_speedup"], 2) if v_d else ref["base_dcc"],
                        "dcc_full_speedup": round(v_d["full_speedup"], 2) if v_d else ref["full_dcc"],
                        "tenon_base_speedup": round(v_t["base_speedup"], 2),
                        "tenon_full_speedup": round(v_t["full_speedup"], 2),
                        "paper_base_tenon": ref["base_tenon"],
                        "paper_full_tenon": ref["full_tenon"],
                    }
                )
            print(
                f"[attacc] compose_e2e      6 configs composed ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    selector_ok = (
        selector["first_minimum_equals_paper"] == selector["instances"]
        and selector["candidates"] == baselines["attacc"]["compile"]["total_candidates"]
    )
    payload = {
        "backend": "attacc",
        "mode": "compile-only" if args.compile_only else ("quick" if args.quick else "full"),
        "selector_timing": selector,
        "kernels": kernel_rows,
        "e2e": e2e_rows,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "all_passed": selector_ok,
    }
    out_path = args.out or (results_dir() / "attacc.json")
    write_json(out_path, payload)

    print("\n### AttAcc Compile / Selector Study (Table eval-attacc-compile)")
    print(
        format_markdown_table(
            ["Metric", "Paper", "Reproduced", "Status"],
            [
                [
                    "GPT-13B instances / candidates",
                    f"500 / {baselines['attacc']['compile']['total_candidates']:,}",
                    f"{selector['instances']} / {selector['candidates']:,}",
                    "PASS" if selector_ok else "FAIL",
                ],
                [
                    "Selected tiling == paper selection",
                    "500 / 500",
                    f"{selector['first_minimum_equals_paper']} / {selector['instances']}",
                    "PASS" if selector_ok else "FAIL",
                ],
                [
                    "Selector CPU time (all 500)",
                    f"{baselines['attacc']['compile']['paper_tenon_compile_s']} s (vs. 53 s DCC + 6 h sweep)",
                    f"{selector['enumerate_count_cost_select_cpu_s']:.2f} s (wall {selector['wall_s']:.2f} s)",
                    "INFO",
                ],
            ],
        )
    )
    if kernel_rows:
        print("\n### AttAcc Per-Kernel Tiling (Figure eval_attacc_kernels)")
        print(
            format_markdown_table(
                [
                    "Kernel",
                    "Fixed (ms)",
                    "Paper Tenon (ms)",
                    "Repro Tenon (ms)",
                    "Paper Spdup",
                    "Repro Spdup",
                ],
                [
                    [
                        r["label"],
                        f"{r['fixed_ms']:.5f}",
                        f"{r['paper_tenon_ms']:.5f}",
                        f"{r['repro_tenon_ms']:.5f}",
                        f"{r['paper_tenon_speedup']:.2f}x",
                        f"{r['repro_tenon_speedup']:.2f}x",
                    ]
                    for r in kernel_rows
                ],
            )
        )
    if e2e_rows:
        print("\n### AttAcc Full-Model GPT-13B Decode (Figure eval_attacc_e2e)")
        print(
            format_markdown_table(
                [
                    "Config (Lin/Lout BS)",
                    "Base+DCC",
                    "Base+Tenon (Paper)",
                    "Base+Tenon (Repro)",
                    "Full+DCC",
                    "Full+Tenon (Paper)",
                    "Full+Tenon (Repro)",
                ],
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
                    for r in e2e_rows
                ],
            )
        )
    print(f"\nSaved results to {out_path}")
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
