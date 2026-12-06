#!/usr/bin/env bash
# Reproduce Samsung HBM-PIM GEMV (Table eval-samsung) & XOR bank-swizzle ablation.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "${PYTHON}" -m eval.run_samsung "$@"
