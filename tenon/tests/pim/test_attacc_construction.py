# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Minimum-movement layout construction tests for the AttAcc backend."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

import allo
from allo.dataflow import region as _df_region
from allo.ir.types import float16
from allo.pim.attacc_tiling import (
    AttAccKernel,
    attacc_geometry,
    attacc_tiling_from_layout,
)
from allo.pim.costs import attacc_cost, with_calibrated_movement_costs
from allo.pim.targets import build_attacc_target
from allo.spmw_attacc import attacc_base_placement, attacc_placement_from_layout
from benchmarks.attacc.workloads import attention_region, gemv_region


def _compile(workload, *, cost_spec=attacc_cost, layout=None):
    return allo.compile(
        workload,
        build_attacc_target(),
        cost_spec,
        backend="virtual",
        reduction_order="reassociate",
        layout=layout,
    )


def test_attacc_power_of_two_gemv_and_attention_run_direct_construction():
    gemv_comp = _compile(gemv_region(8, 128, 512))
    gemv_mov = gemv_comp.placement_ranking.kernels[0].movement
    assert gemv_mov.status == "analyzed"
    assert gemv_mov.implementation == "construction"
    assert gemv_mov.construction_fallback is None
    assert gemv_mov.optimality_proven
    assert gemv_mov.movement_weights == "uniform"
    assert gemv_mov.program_layout is None
    assert gemv_mov.program_label == "unmapped source (backend selects owner map)"
    # 8 rows (3 bits) have zero reuse kernel -> all 3 row bits go to channel;
    # at channel level (1 remaining of 4 bits), outputs (9 bits -> 256-B x)
    # strictly beats reduction (7 bits -> 1024-B y), giving channel=(3, 0, 1);
    # across the 6 pim bits, (0, 2, 4) and (0, 3, 3) tie on 2^2*512 + 2^5*128
    # == 2048 + 4096 == 6144 vs 2^3*512 + 2^4*128 == 4096 + 2048 == 6144!
    assert tuple(gemv_mov.construction.count_vectors) == (
        ((3, 0), (0, 2), (1, 4)),
        ((3, 0), (0, 3), (1, 3)),
    )
    assert gemv_mov.realizable_tie_count == gemv_mov.tie_count
    assert not gemv_comp.placement_ranking.kernels[0].movement_rejections

    attn_comp = _compile(attention_region(8, 128, 256))
    attn_mov = attn_comp.placement_ranking.kernels[0].movement
    assert attn_mov.status == "analyzed"
    assert attn_mov.implementation == "construction"
    assert attn_mov.construction_fallback is None
    assert attn_mov.optimality_proven
    assert attn_mov.realizable_tie_count >= 1
    assert attn_mov.chosen_layout is not None
    res = attn_comp(
        np.zeros((8, 128), np.float16),
        np.zeros((8, 256, 128), np.float16),
        np.zeros((8, 256, 128), np.float16),
        np.zeros((8, 128), np.float16),
    )
    assert res.kind == "virtual"
    assert res.cycles == attn_comp.estimate().cycles


def test_attacc_masked_and_oversized_fallbacks_report_exact_reasons():
    masked = _compile(gemv_region(8, 128, 480))
    mov = masked.placement_ranking.kernels[0].movement
    assert mov.status == "analyzed"
    assert mov.construction is None
    assert mov.construction_fallback == "masked active carrier requires owner incidence"
    assert mov.implementation == "coordinate"

    # Full GPT-13B QKV (8 x 5120 x 384 = 25 carrier bits > 24-bit GF(2) carrier cap)
    # reports LayoutSearchDomainError without blocking tiling selection.
    qkv = _compile(gemv_region(8, 5120, 384))
    qkv_mov = qkv.placement_ranking.kernels[0].movement
    assert qkv_mov.status == "not-analyzed"
    assert "LayoutSearchDomainError" in qkv_mov.reason
    assert qkv.estimate().cycles == 7040


def test_attacc_constructed_layout_drives_tiling_and_emitted_commands():
    """On symmetric gemv_region(8, 512, 512), constructed LinearLayouts yield
    distinct tied count vectors whose F2 maps drive distinct AttAccTilings and
    command streams both via layout=tie.layout and attacc_placement_from_layout."""
    region = gemv_region(8, 512, 512)
    default_comp = _compile(region)
    mov = default_comp.placement_ranking.kernels[0].movement
    assert mov.implementation == "construction"
    assert set(mov.construction.count_vectors) == {
        ((3, 0), (0, 3), (1, 3)),
        ((3, 0), (0, 4), (1, 2)),
        ((3, 0), (1, 2), (0, 4)),
        ((3, 0), (1, 3), (0, 3)),
    }
    target = build_attacc_target()
    geometry = attacc_geometry(target)
    kernel = AttAccKernel("gemv", 8, 512, 512, matrix="lW")

    seen_tilings = {}
    for tie in mov.ties:
        assert tie.realizable
        tiling = attacc_tiling_from_layout(tie.layout, kernel, geometry)
        seen_tilings.setdefault(tiling, tie.layout)
    assert len(seen_tilings) == 4
    # Pick two tilings with distinct serial reduction/output extents (64x32 vs 32x64).
    by_serial = {}
    for tiling, tlayout in seen_tilings.items():
        by_serial.setdefault((tiling.dims[1][2], tiling.dims[2][2]), tlayout)
    assert len(by_serial) == 2
    layout_a, layout_b = list(by_serial.values())

    comp_a = _compile(region, layout=layout_a)
    comp_b = _compile(region, layout=layout_b)
    assert (
        comp_a.compiled.layout.extra["attacc_tiling"]
        != comp_b.compiled.layout.extra["attacc_tiling"]
    )
    assert comp_a.compiled.cmds != comp_b.compiled.cmds
    assert comp_a.placement_ranking.kernels[0].movement.chosen_label == "minimal"
    assert comp_b.placement_ranking.kernels[0].movement.chosen_label == "minimal"

    # Explicit Placement carrying ONLY layout=layout_a (no extra['attacc_tiling'])
    # derives its tiling, command counts, and virtual cycles directly from the F2 map.
    base = attacc_base_placement(target, default_comp.trace.matches)
    explicit = attacc_placement_from_layout(
        kernel, layout_a, placements=base.placements
    )
    assert "attacc_tiling" not in explicit.extra
    explicit_comp = _compile(region, layout=explicit)
    assert explicit_comp.compiled.cmds == comp_a.compiled.cmds
    assert explicit_comp.estimate().cycles == comp_a.estimate().cycles


def test_attacc_gemm_operand_order_invariance_and_calibrated_weights():
    @_df_region()
    def gemm_ab(A: float16[32, 64], B: float16[64, 32], C: float16[32, 32]):
        @allo.work(mapping=[1], args=[A, B, C])
        def body(a: float16[32, 64], b: float16[64, 32], c: float16[32, 32]):
            for i in range(32):
                for j in range(32):
                    acc: float16 = 0
                    for k in range(64):
                        acc += a[i, k] * b[k, j]
                    c[i, j] = acc

    @_df_region()
    def gemm_ba(A: float16[32, 64], B: float16[64, 32], C: float16[32, 32]):
        @allo.work(mapping=[1], args=[A, B, C])
        def body(a: float16[32, 64], b: float16[64, 32], c: float16[32, 32]):
            for i in range(32):
                for j in range(32):
                    acc: float16 = 0
                    for k in range(64):
                        acc += b[k, j] * a[i, k]
                    c[i, j] = acc

    c_ab = _compile(gemm_ab)
    c_ba = _compile(gemm_ba)
    m_ab = c_ab.placement_ranking.kernels[0].movement
    m_ba = c_ba.placement_ranking.kernels[0].movement
    assert m_ab.implementation == m_ba.implementation == "construction"
    assert m_ab.min_cost == m_ba.min_cost
    assert m_ab.construction.count_vectors == m_ba.construction.count_vectors

    calibrated = with_calibrated_movement_costs(attacc_cost)
    cal_comp = _compile(gemv_region(8, 128, 512), cost_spec=calibrated)
    cal_mov = cal_comp.placement_ranking.kernels[0].movement
    assert cal_mov.implementation == "construction"
    assert cal_mov.movement_weights == "cost-program"
    assert cal_mov.derived.cost_per_level == (Fraction(1, 16), Fraction(1, 8))
