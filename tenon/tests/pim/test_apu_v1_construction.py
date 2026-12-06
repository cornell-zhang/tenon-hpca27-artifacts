# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Minimum-movement layout construction tests for Gemini-I / APU-v1."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

import allo
from allo.dataflow import region as _df_region
from allo.ir.types import float16, uint16
from allo.pim.apu_v1_fp16 import add_f16, mul_f16
from allo.pim.apu_v1_program import APUv1Phase, APUv1Program
from allo.pim.costs import apu_v1_cost, with_calibrated_movement_costs
from allo.pim.targets import build_apu_v1_target


def _plain_gemv_512(W: float16[512, 512], x: float16[512], y: float16[512]):
    for i in range(512):
        acc: float16 = 0.0
        for k in range(512):
            acc = acc + W[i, k] * x[k]
        y[i] = acc


def _plain_gemm_128(A: float16[128, 128], B: float16[128, 128], C: float16[128, 128]):
    for i in range(128):
        for j in range(128):
            acc: float16 = 0.0
            for k in range(128):
                acc = acc + A[i, k] * B[k, j]
            C[i, j] = acc


@_df_region()
def _grouped_gemm_64(A: float16[64, 64], B: float16[64, 64], C: float16[64, 64]):
    @allo.work(mapping=[4], args=[A, B, C])
    def mm(la: float16[64, 64], lb: float16[64, 64], lc: float16[64, 64]):
        (core,) = allo.get_wid()
        for r in range(16):
            for c in range(64):
                acc: float16 = 0.0
                for k in range(64):
                    acc += la[core * 16 + r, k] * lb[k, c]
                lc[core * 16 + r, c] = acc


def test_apu_v1_plain_gemv_runs_construction_and_executes_distinct_ties():
    target = build_apu_v1_target()
    compiled = allo.compile(
        _plain_gemv_512,
        target,
        apu_v1_cost,
        backend="functional",
        reduction_order="reassociate",
    )
    mov = compiled.placement_ranking.kernels[0].movement
    assert mov.status == "analyzed"
    assert mov.implementation == "construction"
    assert mov.construction_fallback is None
    assert mov.optimality_proven
    assert mov.movement_weights == "uniform"
    # 512 x 512 (9 + 9 = 18 bits) over 32,768 VR lanes (15 bits):
    # Theorem 1 balances (7, 8) (k256, 128 rows/VR) and (8, 7) (k128, 256 rows/VR).
    assert set(mov.construction.count_vectors) == {((7,), (8,)), ((8,), (7,))}
    assert mov.realizable_tie_count == mov.tie_count

    by_k_bits = {}
    for tie in mov.ties:
        assert tie.realizable
        k_pos = tie.layout.out_dims.index("mm.k")
        k_bits = sum(1 for vec in tie.layout.bases["mm.vr0.lane"] if vec[k_pos] != 0)
        by_k_bits.setdefault(k_bits, tie.layout)
    assert set(by_k_bits) == {7, 8}

    comp_k128 = allo.compile(
        _plain_gemv_512,
        target,
        apu_v1_cost,
        backend="functional",
        reduction_order="reassociate",
        layout=by_k_bits[7],
    )
    comp_k256 = allo.compile(
        _plain_gemv_512,
        target,
        apu_v1_cost,
        backend="functional",
        reduction_order="reassociate",
        layout=by_k_bits[8],
    )
    assert comp_k128.selected_plan.name == "spatial_gemv_group_reduction_k128"
    assert comp_k256.selected_plan.name == "spatial_gemv_group_reduction_k256"
    assert comp_k128.device_source() != comp_k256.device_source()
    assert "GVML_P2_128" in comp_k128.device_source()
    assert "GVML_P2_256" in comp_k256.device_source()
    assert comp_k128.placement_ranking.kernels[0].movement.chosen_label == "minimal"
    assert comp_k256.placement_ranking.kernels[0].movement.chosen_label == "minimal"

    # Execute both constructed GVML plans on the functional backend and check accuracy.
    rng = np.random.default_rng(7)
    W = (rng.standard_normal((512, 512)) * 0.05).astype(np.float16)
    x = (rng.standard_normal(512) * 0.05).astype(np.float16)
    y128 = np.zeros(512, dtype=np.float16)
    y256 = np.zeros(512, dtype=np.float16)
    r128 = comp_k128(W, x, y128)
    r256 = comp_k256(W, x, y256)
    assert r128.kind == r256.kind == "functional"
    ref = W.astype(np.float32) @ x.astype(np.float32)
    np.testing.assert_allclose(y128.astype(np.float32), ref, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(y256.astype(np.float32), ref, rtol=2e-2, atol=2e-2)


def test_apu_v1_plain_gemm_constructs_cubic_spatial_tile_and_emits_gvml():
    target = build_apu_v1_target()
    default_comp = allo.compile(
        _plain_gemm_128,
        target,
        apu_v1_cost,
        backend="functional",
        reduction_order="reassociate",
    )
    mov = default_comp.placement_ranking.kernels[0].movement
    assert mov.status == "analyzed"
    assert mov.implementation == "construction"
    assert mov.optimality_proven
    # Symmetric 128 x 128 x 128 (7 + 7 + 7 = 21 bits) over 15 VR-lane bits has
    # unique minimum-movement count vector ((5,), (5,), (5,)) -> 32x32x32 tile.
    assert tuple(mov.construction.count_vectors) == (((5,), (5,), (5,)),)
    tie = mov.ties[0]
    assert tie.realizable

    forced = allo.compile(
        _plain_gemm_128,
        target,
        apu_v1_cost,
        backend="functional",
        reduction_order="reassociate",
        layout=tie.layout,
    )
    assert forced.selected_plan.name == "spatial_constructed_32x32x32"
    assert forced.device_source() != default_comp.device_source()
    assert "GVML_P2_32" in forced.device_source()
    assert forced.placement_ranking.kernels[0].movement.chosen_label == "minimal"

    rng = np.random.default_rng(11)
    A = (rng.standard_normal((128, 128)) * 0.05).astype(np.float16)
    B = (rng.standard_normal((128, 128)) * 0.05).astype(np.float16)
    C_def = np.zeros((128, 128), dtype=np.float16)
    C_con = np.zeros((128, 128), dtype=np.float16)
    default_comp(A, B, C_def)
    forced(A, B, C_con)
    ref = A.astype(np.float32) @ B.astype(np.float32)
    np.testing.assert_allclose(C_def.astype(np.float32), ref, rtol=2e-2, atol=2e-2)
    np.testing.assert_allclose(C_con.astype(np.float32), ref, rtol=2e-2, atol=2e-2)


def test_apu_v1_grouped_region_and_verbatim_record_contracts():
    target = build_apu_v1_target()
    grouped = allo.compile(
        _grouped_gemm_64,
        target,
        apu_v1_cost,
        backend="virtual",
        reduction_order="reassociate",
    )
    gmov = grouped.placement_ranking.kernels[0].movement
    assert gmov.status == "analyzed"
    assert gmov.implementation == "construction"
    assert gmov.optimality_proven
    assert gmov.derived.level_names == ("apuc",)

    calibrated = with_calibrated_movement_costs(apu_v1_cost)
    cal_grouped = allo.compile(
        _grouped_gemm_64,
        target,
        calibrated,
        backend="virtual",
        reduction_order="reassociate",
    )
    assert (
        cal_grouped.placement_ranking.kernels[0].movement.movement_weights
        == "cost-program"
    )
    assert cal_grouped.placement_ranking.kernels[0].movement.derived.cost_per_level == (
        Fraction(22731, 65536),
    )

    def scalar_hist(data: uint16[64], hist: uint16[16]):
        for i in range(64):
            b: uint16 = data[i] & 15
            hist[b] = hist[b] + 1

    rec = APUv1Program(
        (APUv1Phase(scalar_hist, name="hist", vectorize=False),),
        name="hist_rec",
    )
    rec_comp = allo.compile(rec, target, apu_v1_cost, backend="virtual")
    rmov = rec_comp.placement_ranking.kernels[0].movement
    assert rmov.status == "not-analyzed"
    assert "APUv1Program executes a verbatim whole-function phase" in rmov.reason
