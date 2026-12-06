#!/usr/bin/env bash
# Reproduce AttAcc GPT-13B kernel tiling, full-model decode & compile-time study
# (Figures eval_attacc_kernels, eval_attacc_e2e; Table eval-attacc-compile).
# Pass --quick for a fast subset, or --compile-only for selector timing only.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
"${PYTHON}" -m eval.run_attacc "$@"
"${PYTHON}" -m eval.plot_figures
