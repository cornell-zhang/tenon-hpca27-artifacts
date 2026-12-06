#!/usr/bin/env bash
# Fast (~1-3 min) kick-the-tires smoke check across all Tenon targets & simulators.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "${PYTHON}" -m eval.kick_the_tires "$@"
