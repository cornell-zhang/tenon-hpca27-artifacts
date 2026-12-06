#!/usr/bin/env bash
# Offline compilation, functional verification, and archived HW tables for
# GSI Gemini-I (Table eval-apuv1) and Gemini-II (Table eval-apuv2).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "${PYTHON}" -m eval.run_gsi_offline "$@"
