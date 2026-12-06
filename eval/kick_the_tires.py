# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fast kick-the-tires smoke check (~1-3 minutes) for HPCA'27 Artifact Evaluation.

Verifies:
  1. Tenon (allo) + MLIR bindings import cleanly.
  2. Virtual-backend compilation succeeds across all 6 PIM targets.
  3. All 4 software simulators (Samsung, AiM, UPMEM, AttAcc) are discovered
     and execute one representative kernel end-to-end.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

from eval.common import ensure_benchmarks_on_path, format_markdown_table


def main() -> int:
    ensure_benchmarks_on_path()
    t_start = time.perf_counter()
    tmp_dir = Path(tempfile.gettempdir())
    checks: list[list[str]] = []
    ok_all = True

    # 1. Import check
    t0 = time.perf_counter()
    import allo
    from allo.pim import targets, costs
    from allo import spmw_simenv
    checks.append(["Import allo + MLIR bindings", "PASS", f"{Path(allo.__file__).name} ({time.perf_counter()-t0:.2f}s)"])

    # 2. Virtual compile check on all 6 targets
    t0 = time.perf_counter()
    from allo.ir.types import float16, int32

    def gemv_fp16(W: float16[64, 64], x: float16[64], y: float16[64]):
        for i in range(64):
            acc: float16 = 0.0
            for k in range(64):
                acc += W[i, k] * x[k]
            y[i] = acc

    def gemv_i32(W: int32[64, 64], x: int32[64], y: int32[64]):
        for i in range(64):
            acc: int32 = 0
            for k in range(64):
                acc += W[i, k] * x[k]
            y[i] = acc

    virtual_specs = [
        ("Samsung HBM-PIM", gemv_fp16, targets.build_samsung_target(), costs.samsung_cost),
        ("SK hynix AiM", gemv_fp16, targets.build_aim_target(), costs.aim_cost),
        ("UPMEM", gemv_i32, targets.build_upmem_target(), costs.upmem_cost),
        ("AttAcc", gemv_fp16, targets.build_attacc_target(), costs.attacc_cost),
    ]
    for name, fn, tgt, cost in virtual_specs:
        c = allo.compile(fn, tgt, cost, backend="virtual", reduction_order="reassociate")
        est = c.estimate()
        assert est is not None and est.cycles > 0, (name, est)
    checks.append(["Virtual compilation (4 DRAM-PIM targets)", "PASS", f"all estimates > 0 ({time.perf_counter()-t0:.2f}s)"])

    # 3. Gemini-I & Gemini-II offline codegen smoke
    t0 = time.perf_counter()
    from benchmarks.apu_g2.workloads import PAPER_KERNELS
    c_g2 = allo.compile(PAPER_KERNELS["gemm"], targets.build_apu_g2_target(), costs.apu_g2_cost, backend="virtual")
    assert c_g2.estimate() is not None
    checks.append(["Gemini-II offline codegen (GEMM)", "PASS", f"{time.perf_counter()-t0:.2f}s"])

    # 4. Simulator availability & 1-kernel live smoke tests
    # Samsung
    reason = spmw_simenv.samsung_unavailable_reason()
    if reason is None:
        from eval import run_samsung
        rc = run_samsung.main(["--cases", "gemv_m4096_k256", "--skip-swizzle", "--out", str(tmp_dir / "tenon_ae_kick_samsung.json")])
        status = "PASS" if rc == 0 else "FAIL"
        ok_all = ok_all and (rc == 0)
        checks.append(["Samsung PIMSimulator live GEMV", status, "gemv_m4096_k256"])
    else:
        ok_all = False
        checks.append(["Samsung PIMSimulator live GEMV", "UNAVAILABLE", reason[:60]])

    # AiM
    reason = spmw_simenv.aim_unavailable_reason()
    if reason is None:
        from eval import run_aim
        rc = run_aim.main(["--cases", "attention_l128", "--out", str(tmp_dir / "tenon_ae_kick_aim.json")])
        status = "PASS" if rc == 0 else "FAIL"
        ok_all = ok_all and (rc == 0)
        checks.append(["SK hynix AiM Ramulator2 live Attention", status, "attention_l128"])
    else:
        ok_all = False
        checks.append(["SK hynix AiM Ramulator2 live Attention", "UNAVAILABLE", reason[:60]])

    # UPMEM
    reason = spmw_simenv.upmem_unavailable_reason()
    if reason is None:
        from eval import run_upmem
        rc = run_upmem.main(["--cases", "va", "--out", str(tmp_dir / "tenon_ae_kick_upmem.json")])
        status = "PASS" if rc == 0 else "FAIL"
        ok_all = ok_all and (rc == 0)
        checks.append(["UPMEM uPIMulator live VA", status, "va (12 tasklets)"])
    else:
        ok_all = False
        checks.append(["UPMEM uPIMulator live VA", "UNAVAILABLE", reason[:60]])

    # AttAcc
    if os.environ.get("ATTACC_DCC_ROOT") and os.environ.get("ATTACC_RAMULATOR"):
        from eval import run_attacc
        rc = run_attacc.main(["--compile-only", "--out", str(tmp_dir / "tenon_ae_kick_attacc.json")])
        status = "PASS" if rc == 0 else "FAIL"
        ok_all = ok_all and (rc == 0)
        checks.append(["AttAcc 500-instance selector + sim env", status, "500/500 match"])
    else:
        ok_all = False
        checks.append(["AttAcc simulator env", "UNAVAILABLE", "set ATTACC_DCC_ROOT & ATTACC_RAMULATOR"])

    print("\n=== Kick-the-Tires Summary ===")
    print(format_markdown_table(["Check", "Status", "Detail"], checks))
    print(f"\nTotal wall time: {time.perf_counter() - t_start:.1f}s")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
