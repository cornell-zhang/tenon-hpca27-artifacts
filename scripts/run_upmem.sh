#!/usr/bin/env bash
# Reproduce UPMEM 1-DPU 16-kernel comparison (Figure eval-upmem, full by default)
# and regenerate results/figures/eval_upmem.{pdf,png}.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
"${PYTHON}" -m eval.run_upmem "$@"
"${PYTHON}" -m eval.plot_figures
