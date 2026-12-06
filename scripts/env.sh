#!/usr/bin/env bash
# Shared environment helper sourced by scripts/run_*.sh.
# Uses TENON_PYTHON if set, otherwise python3 on PATH.
set -euo pipefail

AE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AE_ROOT
PYTHON="${TENON_PYTHON:-python3}"
export PYTHON

# Ensure AE_ROOT is on PYTHONPATH so `python -m eval.*` works from any cwd
case ":${PYTHONPATH:-}:" in
  *":${AE_ROOT}:"*) ;;
  *) export PYTHONPATH="${AE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac
