# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate paper evaluation figures from reproduced JSON outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.common import results_dir


def plot_upmem(upmem_json: Path, fig_dir: Path) -> None:
    data = json.loads(upmem_json.read_text(encoding="utf-8"))
    rows = data["rows"]
    labels = [r["label"] for r in rows]
    atim = [r["atim_ms"] for r in rows]
    spim = [r["simplepim_ms"] for r in rows]
    cinm = [r["cinm_ms"] if r["cinm_ms"] is not None else np.nan for r in rows]
    tenon = [r["repro_tenon_ms"] for r in rows]

    x = np.arange(len(labels))
    w = 0.20
    fig, ax = plt.subplots(figsize=(13.5, 4.2))
    ax.bar(x - 1.5 * w, atim, w, label="ATiM", color="#4C72B0")
    ax.bar(x - 0.5 * w, spim, w, label="SimplePIM", color="#DD8452")
    ax.bar(x + 0.5 * w, cinm, w, label="CINM", color="#55A868")
    ax.bar(x + 1.5 * w, tenon, w, label="Tenon (Reproduced)", color="#C44E52")

    ax.set_yscale("log")
    ax.set_ylabel("Latency (ms, log scale, lower is better)")
    ax.set_title(
        f"UPMEM 1-DPU Kernel Latency (12 tasklets, 350 MHz) — "
        f"Geomean Speedup: {data['repro_geomean_speedup']:.2f}x"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=4, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"eval_upmem.{ext}", dpi=200)
    plt.close(fig)
    print(f"[plot] wrote {fig_dir / 'eval_upmem.pdf'} and .png")


def plot_attacc(attacc_json: Path, fig_dir: Path) -> None:
    data = json.loads(attacc_json.read_text(encoding="utf-8"))

    # 1. Per-kernel tiling speedup
    if data.get("kernels"):
        krows = data["kernels"]
        labels = [r["label"] for r in krows]
        dcc_sp = [r["dcc_speedup"] for r in krows]
        tenon_sp = [r["repro_tenon_speedup"] for r in krows]

        x = np.arange(len(labels))
        w = 0.34
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.bar(x - w / 2, dcc_sp, w, label="DCC", color="#4C72B0")
        ax.bar(x + w / 2, tenon_sp, w, label="Tenon (Reproduced)", color="#C44E52")
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, label="Fixed Tiling")
        ax.set_ylabel("Speedup over Fixed Tiling")
        ax.set_title("AttAcc GPT-13B Per-Kernel Tiling Speedup")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"eval_attacc_kernels.{ext}", dpi=200)
        plt.close(fig)
        print(f"[plot] wrote {fig_dir / 'eval_attacc_kernels.pdf'} and .png")

    # 2. Full-model E2E decode speedup
    if data.get("e2e"):
        erows = data["e2e"]
        labels = [f"{r['lin']}/{r['lout']}\nB={r['batch']}" for r in erows]
        x = np.arange(len(labels))
        has_fixed = all(r.get("fixed_full_speedup") is not None for r in erows)
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        if has_fixed:
            w = 0.25
            ax.bar(x - w, [r["fixed_full_speedup"] for r in erows], w, label="AttAcc Fixed (Full)", color="#8C8C8C")
            ax.bar(x, [r["dcc_full_speedup"] for r in erows], w, label="AttAcc + DCC (Full)", color="#4C72B0")
            ax.bar(x + w, [r["tenon_full_speedup"] for r in erows], w, label="AttAcc + Tenon (Repro, Full)", color="#C44E52")
        else:
            w = 0.34
            ax.bar(x - w / 2, [r["dcc_full_speedup"] for r in erows], w, label="AttAcc + DCC (Paper, Full)", color="#4C72B0")
            ax.bar(x + w / 2, [r["tenon_full_speedup"] for r in erows], w, label="AttAcc + Tenon (Repro, Full)", color="#C44E52")
        ax.set_ylabel("Decode Speedup over GPU Roofline")
        ax.set_title("AttAcc GPT-13B Full-Model Decode Speedup")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(fig_dir / f"eval_attacc_e2e.{ext}", dpi=200)
        plt.close(fig)
        print(f"[plot] wrote {fig_dir / 'eval_attacc_e2e.pdf'} and .png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    rdir = args.results_dir or results_dir()
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    wrote = 0
    if (rdir / "upmem.json").is_file():
        plot_upmem(rdir / "upmem.json", fig_dir)
        wrote += 1
    if (rdir / "attacc.json").is_file():
        plot_attacc(rdir / "attacc.json", fig_dir)
        wrote += 1

    if wrote == 0:
        print(f"No plottable results found under {rdir} (expected upmem.json or attacc.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
