# Tenon — HPCA 2027 Artifact Evaluation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24887455.svg)](https://doi.org/10.5281/zenodo.24887455)

Artifact repository for the HPCA 2027 paper:

> **Tenon: A Unified Programming Framework for Retargetable PIM Compilation**

This artifact packages the Tenon compiler (built as PIM extensions to [Allo](https://github.com/cornell-zhang/allo)), a self-contained Docker build recipe that fetches and builds all four open/simulated PIM backends at pinned commits, and one-command evaluation scripts that reproduce the paper's key tables, figures, and compiler studies.

---

## 1. Repository Structure

```text
tenon-hpca27-ae/
├── README.md                     # This guide
├── LICENSE                       # Apache-2.0 (see tenon/THIRD_PARTY_NOTICES.md)
├── tenon/                        # Tenon/Allo compiler source snapshot
├── docker/
│   ├── Dockerfile                # Multi-stage build: LLVM/MLIR + Tenon wheel + 4 simulators
│   ├── setup_simulators.sh       # Clones pinned upstreams, applies Tenon patches, builds sims
│   └── build.sh                  # Convenience wrapper to build the Docker image
├── scripts/
│   ├── kick_the_tires.sh         # Fast (~3 min) smoke check across all targets & simulators
│   ├── run_samsung.sh            # Table: Samsung HBM-PIM GEMV + XOR bank-swizzle ablation
│   ├── run_aim.sh                # Table: SK hynix AiM vs. CENT (all 14 rows)
│   ├── run_upmem.sh              # Fig: UPMEM 1-DPU 16-kernel comparison (full by default)
│   ├── run_attacc.sh             # Figs & Table: AttAcc kernel tiling, GPT-13B decode, compile
│   ├── run_compiler_studies.sh   # §5.7 Virtual-backend sweep, §5.2 FP16 portability, §5.3 layout
│   ├── run_gsi_offline.sh        # Tables: GSI Gemini-I/II offline codegen + archived HW results
│   └── run_all.sh                # Runs all experiments, generates SUMMARY.md & figures
└── eval/
    ├── paper_baselines/          # Frozen paper numbers (paper_numbers.json)
    ├── hardware_archive/         # Archived verified GSI Gemini-I & Gemini-II board measurements
    ├── fixtures/                 # Deterministic UPMEM int32 input fixtures (16 workloads)
    ├── workloads/                # Pure-Python Tenon workloads for Gemini-I offline codegen
    ├── parse_and_compare.py      # Generates consolidated results/SUMMARY.md
    └── plot_figures.py           # Regenerates eval_upmem & eval_attacc_{kernels,e2e} PDFs/PNGs
```

---

## 2. Environment Setup

### Build the Docker Image from Source

To build the self-contained image locally from `docker/Dockerfile` (requires Docker, x86-64 Linux, ~25 GB free disk during build, and internet access to fetch LLVM/MLIR and the four simulator upstreams at pinned commits):

```bash
bash docker/build.sh tenon-hpca27-ae:latest $(nproc)
docker run --rm -it tenon-hpca27-ae:latest
```

Inside the container, you start in `/workspace/tenon-hpca27-ae` with Tenon (`allo`), MLIR Python bindings, all four simulators, and all environment variables pre-configured.

> **Build time note:** Stage 1 compiles LLVM/MLIR (`6b09f739c4d0`) from source (~25–45 min on 16+ cores). The final runtime stage copies only the compiled Tenon wheel, minimal LLVM runtime libraries, and the four built simulators, keeping the resulting image compact. Upstream third-party simulator sources are fetched directly during the local Docker build rather than redistributed in this repository.

---

## 3. Kick-the-Tires (~3 minutes)

Verify that Tenon, MLIR bindings, virtual-backend compilation, and all four simulators work end-to-end:

```bash
bash scripts/kick_the_tires.sh
```

Expected output: a 7-row summary table with all checks marked `PASS` (`Import allo + MLIR bindings`, virtual compilation across 4 DRAM-PIM targets, Gemini-II offline codegen, live Samsung `gemv_m4096_k256`, live AiM `attention_l128`, live UPMEM `va`, and AttAcc 500/500 selector verification).

---

## 4. Reproducing Paper Claims, Tables, and Figures

### Run Everything

```bash
bash scripts/run_all.sh
```

For a faster end-to-end pass that uses a 16-shape sample for AttAcc attention scoring (skipping the 248-shape full decode sweep):

```bash
bash scripts/run_all.sh --attacc-quick
```

All raw JSON outputs are written to `results/`, regenerated figures to `results/figures/`, and a consolidated side-by-side comparison report to **`results/SUMMARY.md`**.

### Individual Experiments & Runtime Guide

| Script | Paper Artifact(s) | Approx. Runtime | Key Expected Outcome |
|---|---|---:|---|
| `bash scripts/kick_the_tires.sh` | Smoke test | ~3 min | 7/7 checks `PASS` |
| `bash scripts/run_samsung.sh` | Table `eval-samsung`, Table `eval-layout-mechanisms` (row 1) | ~4.5 min | Vendor-equiv matches paper (`4,435 / 8,041 / 8,247` cyc); default layout beats paper (`4,108 / 7,057 / 7,255`, `1.08–1.14x`); XOR swizzle exact `148 -> 116` (`1.28x`) |
| `bash scripts/run_aim.sh` | Table `eval-skhynix` (14 rows, timing-only) | ~4 min | Attention matches paper (`1.30x / 1.48x / 1.68x`); remaining 10 rows match or beat paper (geomean `1.72x` vs. paper `1.10x`) |
| `bash scripts/run_upmem.sh` | Figure `eval_upmem` / Table `eval-upmem` (all 16 kernels) | ~7.5 min | 16/16 **exact cycle parity** with paper (geomean `1.203x`), all outputs verified vs. NumPy, regenerates `results/figures/eval_upmem.{pdf,png}` |
| `bash scripts/run_attacc.sh` | Figures `eval_attacc_kernels`, `eval_attacc_e2e`, Table `eval-attacc-compile` | ~30 min (`--quick`: ~3 min) | 500/500 exact tiling match (`668,575` candidates); QKV (`3.19x / 5.12x`), Proj (`1.00x / 1.01x`), Score (`0.00193 / 0.00678 ms`), and all 6 GPT-13B decode configs matching paper to 2 decimal places (`6.50x–7.40x` B=1, `3.09x–3.87x` B=4); regenerates `eval_attacc_*.{pdf,png}` |
| `bash scripts/run_compiler_studies.sh` | §5.7 Virtual-backend sweep, §5.2 FP16 portability, §5.3 Layout construction | ~3 min | AiM virtual sweep exact opcode counts (`1040 -> 536 -> 268` `MAC_ABK`); Samsung FP16 strict `4096/4096` bit-exact; 28/28 6-target layout construction tests pass |
| `bash scripts/run_gsi_offline.sh` | Tables `eval-apuv1`, `eval-apuv2` (offline + archived HW) | ~0.6 min | All 10 Gemini-I/II workloads compile offline + 15/15 functional-ref/construction tests pass; displays archived physical-board measurements |

---

## 5. Notes on Specific Backends & Claims

- **Samsung HBM-PIM (default vs. vendor-equivalent):** `run_samsung.sh` runs both Tenon's vendor-equivalent layout (`samsung_vendor_gemv_layout`, reproducing `4,435 / 8,041 / 8,247` cycles identically) and the current default minimum-movement layout selection (`4,108 / 7,057 / 7,255` cycles, `1.08–1.14x` faster than the stock baseline), verifying numerical outputs on every run.
- **SK hynix AiM (timing-only simulator):** The upstream Ramulator2-based AiM simulator models timing only (no functional data path). Tenon's current shared-pipeline lowering matches the paper exactly on all three attention context lengths (`1.30x / 1.48x / 1.68x`) and FFN projections (`250,433` cycles), while achieving lower cycle counts on elementwise/softmax/block rows via improved single-copy grid realization.
- **UPMEM (`run_upmem.sh`):** Defaults to all 16 paper kernels on `uPIMulator` (1 DPU, 12 tasklets, 350 MHz). Every kernel's DPU output is checked against an independent NumPy reference (`benchmarks.upmem.workloads.numpy_reference`). To run a subset, pass `--cases va red hist`.
- **GSI Gemini-I & Gemini-II (proprietary physical hardware):** Live on-board profiling for Tables `eval-apuv1` and `eval-apuv2` requires physical GSI PCIe accelerator cards and proprietary GSI SDKs that cannot be publicly redistributed. `scripts/run_gsi_offline.sh` compiles all 10 paper workloads live through Tenon's shared pipeline, runs Gemini-I functional-reference and layout construction tests, and prints the archived physical-board measurements (`eval/hardware_archive/gemini_v{1,2}_archived.json`).

---

## 6. Third-Party Simulators & Licensing

Tenon itself is licensed under **Apache-2.0** (`LICENSE`). This repository does **not** redistribute proprietary third-party simulator sources or SDKs; instead, `docker/setup_simulators.sh` fetches pinned public commits during container/environment setup:

| Component | Upstream Repository | Pinned Commit | License / Terms |
|---|---|---|---|
| LLVM / MLIR | `llvm/llvm-project` | `6b09f739c4d085dc39eb9ff220c786bc3aa8c7fb` | Apache-2.0 with LLVM Exception |
| Samsung PIMSimulator | `SAITPublic/PIMSimulator` | `3703d1f19c8f027360cc33a3243eb271e3bb6898` | Samsung non-commercial research notice (fetched & patched at build time) |
| SK hynix AiM Simulator | `arkhadem/aim_simulator` | `0f28a07bdb83e42b9305ad3d45410ebd3aa2c091` | MIT |
| UPMEM `uPIMulator` | `VIA-Research/uPIMulator` | `870d916334e9ff0b190f555f951a9ec3c4257781` | MIT (+ Tenon patch under Apache-2.0 / MIT / UPMEM BSD) |
| UPMEM DPU SDK 2023.1.0 | `CMU-SAFARI/UPMEM` mirror | `84a0dcd3f57ded98ea049f2be5d45c71eda96ace` | UPMEM proprietary (fetched at build time) |
| AttAcc / DCC | `SPIN-Research-Group/DCC` | `212f86ea7f08da059836e3a1311d3a11afae8dbe` | Ramulator2-AttAcc MIT; DCC trace/inference scripts public (no license file) |

See [tenon/THIRD_PARTY_NOTICES.md](tenon/THIRD_PARTY_NOTICES.md) and [tenon/simulators/PIMSimulator/NOTICE.md](tenon/simulators/PIMSimulator/NOTICE.md) for complete notices.
