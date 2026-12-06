#!/usr/bin/env bash
# End-to-end HPCA'27 Artifact Evaluation driver.
# Runs all locally executable experiments, regenerates figures under
# results/figures/, and writes results/SUMMARY.md.
#
# Optional flags:
#   --attacc-quick   Use --quick for AttAcc (skips full 248-shape score sweep)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

ATTACC_ARGS=()
for arg in "$@"; do
  case "${arg}" in
    --attacc-quick) ATTACC_ARGS+=(--quick) ;;
    *) echo "Unknown argument: ${arg}" >&2; exit 2 ;;
  esac
done

echo "================================================================="
echo " Tenon HPCA'27 Artifact Evaluation — Full Suite"
echo "================================================================="

echo -e "\n>>> [1/6] Samsung HBM-PIM (Table eval-samsung & XOR swizzle)"
bash "${AE_ROOT}/scripts/run_samsung.sh"

echo -e "\n>>> [2/6] SK hynix AiM vs. CENT (Table eval-skhynix, 14 rows)"
bash "${AE_ROOT}/scripts/run_aim.sh"

echo -e "\n>>> [3/6] UPMEM 1-DPU 16 Kernels (Figure eval_upmem)"
"${PYTHON}" -m eval.run_upmem

echo -e "\n>>> [4/6] AttAcc GPT-13B Tiling, Decode & Compile"
"${PYTHON}" -m eval.run_attacc "${ATTACC_ARGS[@]}"

echo -e "\n>>> [5/6] Compiler Studies (§5.7 Virtual AiM, §5.2 FP16, §5.3 Layout)"
bash "${AE_ROOT}/scripts/run_compiler_studies.sh"

echo -e "\n>>> [6/6] GSI Gemini-I & II Offline Codegen + Archived HW Results"
bash "${AE_ROOT}/scripts/run_gsi_offline.sh"

echo -e "\n>>> Generating consolidated summary and plots..."
"${PYTHON}" -m eval.plot_figures
"${PYTHON}" -m eval.parse_and_compare

echo -e "\nDone! Review results/SUMMARY.md and results/figures/."
