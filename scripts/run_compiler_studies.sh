#!/usr/bin/env bash
# Reproduce compiler studies:
#   - §5.7 Virtual-backend AiM architecture sweep (Llama2-7B FFN)
#   - §5.2 Workload portability & strict FP16 source-order correctness
#   - §5.3 6-target minimum-movement layout construction
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "${PYTHON}" -m eval.run_compiler_studies "$@"
