#!/usr/bin/env bash
# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Fetch pinned upstream simulator repositories, apply Tenon patches, and build
# all four software simulators used in the HPCA'27 artifact evaluation:
#   1. Samsung HBM-PIM  (SAITPublic/PIMSimulator @ 3703d1f)
#   2. SK hynix AiM     (arkhadem/aim_simulator  @ 0f28a07)
#   3. UPMEM            (VIA-Research/uPIMulator @ 870d916 + UPMEM SDK 2023.1.0)
#   4. AttAcc / DCC     (SPIN-Research-Group/DCC @ 212f86e)
#
# Usage:
#   bash docker/setup_simulators.sh [ALLO_DIR] [SIM_ROOT] [JOBS]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ALLO_DIR="${1:-${AE_ROOT}/tenon}"
SIM_ROOT="${2:-/opt/simulators}"
JOBS="${3:-$(nproc)}"

UPMEM_SDK_DEST="${UPMEM_SDK_DEST:-/opt/upmem-sdk}"
UPIMULATOR_DEST="${UPIMULATOR_DEST:-/root/uPIMulator}"
CC_BIN="${CC_BIN:-$(command -v gcc-12 || command -v gcc)}"
CXX_BIN="${CXX_BIN:-$(command -v g++-12 || command -v g++)}"

mkdir -p "${SIM_ROOT}" "${UPMEM_SDK_DEST}"

clone_at_commit() {
  local url="$1"
  local commit="$2"
  local dest="$3"
  if [[ -d "${dest}/.git" ]] && [[ "$(git -C "${dest}" rev-parse HEAD 2>/dev/null || true)" == "${commit}" ]]; then
    echo "[setup] already at ${commit}: ${dest}"
    return 0
  fi
  rm -rf "${dest}"
  mkdir -p "${dest}"
  git -C "${dest}" init -q
  git -C "${dest}" remote add origin "${url}"
  git -C "${dest}" fetch --depth 1 origin "${commit}"
  git -C "${dest}" checkout -q FETCH_HEAD
}

echo "=== [1/4] Samsung HBM-PIM (PIMSimulator @ 3703d1f) ==="
SAMSUNG_DIR="${SIM_ROOT}/PIMSimulator"
clone_at_commit \
  "https://github.com/SAITPublic/PIMSimulator.git" \
  "3703d1f19c8f027360cc33a3243eb271e3bb6898" \
  "${SAMSUNG_DIR}"
# GCC 13+ no longer transitively includes <iterator> / <cstdint>
if ! grep -q '^#include <iterator>' "${SAMSUNG_DIR}/lib/npy.h"; then
  sed -i '1i #include <iterator>' "${SAMSUNG_DIR}/lib/npy.h"
fi
if ! grep -q '^#include <cstdint>' "${SAMSUNG_DIR}/src/PIMCmd.h"; then
  sed -i '1i #include <cstdint>' "${SAMSUNG_DIR}/src/PIMCmd.h"
fi
TENON_BUILD_JOBS="${JOBS}" bash "${ALLO_DIR}/simulators/PIMSimulator/apply.sh" "${SAMSUNG_DIR}"
rm -rf "${SAMSUNG_DIR}/.git"

echo "=== [2/4] SK hynix AiM (aim_simulator @ 0f28a07) ==="
AIM_DIR="${SIM_ROOT}/aim_simulator"
clone_at_commit \
  "https://github.com/arkhadem/aim_simulator.git" \
  "0f28a07bdb83e42b9305ad3d45410ebd3aa2c091" \
  "${AIM_DIR}"
mkdir -p "${AIM_DIR}/build"
cmake -S "${AIM_DIR}" -B "${AIM_DIR}/build" \
  -DCMAKE_C_COMPILER="${CC_BIN}" -DCMAKE_CXX_COMPILER="${CXX_BIN}"
cmake --build "${AIM_DIR}/build" -j "${JOBS}"
(cd "${AIM_DIR}" && ./build/ramulator2 -f test/example.yaml -t test/all_isr.trace >/dev/null)
rm -rf "${AIM_DIR}/.git"

echo "=== [3/4] UPMEM (uPIMulator @ 870d916 + UPMEM SDK 2023.1.0) ==="
UPIM_CLONE="/tmp/upimulator-src"
clone_at_commit \
  "https://github.com/VIA-Research/uPIMulator.git" \
  "870d916334e9ff0b190f555f951a9ec3c4257781" \
  "${UPIM_CLONE}"
bash "${ALLO_DIR}/simulators/uPIMulator/apply.sh" "${UPIM_CLONE}"
rm -rf "${UPIMULATOR_DEST}"
mkdir -p "$(dirname "${UPIMULATOR_DEST}")"
mv "${UPIM_CLONE}/golang/uPIMulator" "${UPIMULATOR_DEST}"
rm -rf "${UPIM_CLONE}"

# Fetch UPMEM DPU SDK 2023.1.0 from CMU-SAFARI mirror (official host returns 403)
UPMEM_MIRROR="/tmp/upmem-sdk-mirror"
clone_at_commit \
  "https://github.com/CMU-SAFARI/UPMEM.git" \
  "84a0dcd3f57ded98ea049f2be5d45c71eda96ace" \
  "${UPMEM_MIRROR}"
rm -rf "${UPMEM_SDK_DEST}/upmem-2023.1.0-Linux-x86_64"
mv "${UPMEM_MIRROR}/upmem-2023.1.0-Linux-x86_64" "${UPMEM_SDK_DEST}/upmem-2023.1.0-Linux-x86_64"
rm -rf "${UPMEM_MIRROR}"

# Pre-build DPU runtime objects (sdk/build) for 12 tasklets
UPMEM_HOME="${UPMEM_SDK_DEST}/upmem-2023.1.0-Linux-x86_64"
(
  cd "${UPIMULATOR_DEST}"
  UPMEM_HOME="${UPMEM_HOME}" \
  PATH="${UPMEM_HOME}/bin:${PATH}" \
  LD_LIBRARY_PATH="${UPMEM_HOME}/lib:${LD_LIBRARY_PATH:-}" \
  PYTHONPATH="${UPMEM_HOME}/lib/python3/dist-packages:${PYTHONPATH:-}" \
  python3 "${UPIMULATOR_DEST}/sdk/build.py" --num_tasklets 12
)

echo "=== [4/4] AttAcc / DCC (DCC @ 212f86e + Ramulator2-AttAcc) ==="
DCC_DIR="${SIM_ROOT}/DCC"
ATTACC_OUT="${SIM_ROOT}/attacc-native"
clone_at_commit \
  "https://github.com/SPIN-Research-Group/DCC.git" \
  "212f86ea7f08da059836e3a1311d3a11afae8dbe" \
  "${DCC_DIR}"
JOBS="${JOBS}" bash "${ALLO_DIR}/benchmarks/attacc/scripts/build_ramulator_attacc.sh" \
  "${DCC_DIR}/src/Ramulator2/AttAcc" "${ATTACC_OUT}" "${CXX_BIN}" "${CC_BIN}"
rm -rf "${DCC_DIR}/.git"

echo "=== All 4 simulators built successfully ==="
ls -la \
  "${SAMSUNG_DIR}/pim_driver" \
  "${AIM_DIR}/build/ramulator2" \
  "${UPIMULATOR_DEST}/build/uPIMulator" \
  "${ATTACC_OUT}/build/ramulator2"
