#!/usr/bin/env bash
# Reproduce SK hynix AiM vs. CENT (Table eval-skhynix, all 14 rows).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "${PYTHON}" -m eval.run_aim "$@"
