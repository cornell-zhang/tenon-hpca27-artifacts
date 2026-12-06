# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Minimum-movement layout construction tests for Gemini-II / APU-v2."""

from __future__ import annotations

from fractions import Fraction

import numpy as np

import allo
from allo.ir.types import int8, int32
from allo.pim.apu_g2_composed_contraction import APUG2ComposedContractionProgram
from allo.pim.apu_g2_composed_layout import (
    attest_apu_g2_composed_packing,
    expected_apu_g2_composed_output,
    gather_apu_g2_composed_output,
    pack_apu_g2_composed_operand,
)
from allo.pim.apu_g2_source_route import apu_g2_source_oracle
from allo.pim.apu_g2_typed_program import (
    APUG2ScalarType,
    APUG2TypedOperation,
    APUG2TypedProgram,
)
from allo.pim.costs import apu_g2_cost, with_calibrated_movement_costs
from allo.pim.targets import build_apu_v2_target


def _gemm_32x32x16(A: int8[32, 16], B: int8[16, 32], C: int32[32, 32]):
    for i in range(32):
        for j in range(32):
            acc: int32 = 0
            for k in range(16):
                acc = acc + A[i, k] * B[k, j]
            C[i, j] = acc


def test_apu_g2_plain_source_constructs_balanced_pe_map_and_packs_carriers():
    """On 32 x 32 x 16 int8->int32 GEMM:
    - Canonical row-major APUG2DotTilePlan assigns 1 bit of M and 3 bits of N to
      the 16 PE groups (movement 4096 bytes -> 'not-minimal').
    - Direct construction proves count vector ((2,), (2,), (0,)) (2 bits of M,
      2 bits of N, 0 bits of K -> movement 3072 bytes) is optimal.
    - Supplying layout=tie.layout rewrites APUG2DotTilePlan's LinearLayout,
      changes the packed (4, 65536) physical carriers, layout_fingerprint, and
      Compiled.cmds, passes attest_apu_g2_composed_packing, and round-trips
      exact oracle outputs through gather_apu_g2_composed_output."""
    target = build_apu_v2_target()
    default_comp = allo.compile(_gemm_32x32x16, target, apu_g2_cost, backend="virtual")
    mov = default_comp.placement_ranking.kernels[0].movement
    assert mov.status == "analyzed"
    assert mov.implementation == "construction"
    assert mov.construction_fallback is None
    assert mov.optimality_proven
    assert mov.movement_weights == "uniform"
    assert tuple(mov.construction.count_vectors) == (((2,), (2,), (0,)),)
    assert mov.min_cost == 3072
    assert mov.chosen_cost == 4096
    assert mov.chosen_label == "not-minimal"
    assert mov.realizable_tie_count == mov.tie_count

    tie = mov.ties[0]
    assert tie.realizable
    constructed_comp = allo.compile(
        _gemm_32x32x16,
        target,
        apu_g2_cost,
        backend="virtual",
        layout=tie.layout,
    )
    cmov = constructed_comp.placement_ranking.kernels[0].movement
    assert cmov.chosen_cost == 3072
    assert cmov.chosen_label == "minimal"
    assert cmov.chosen_attains_movement_bound
    assert constructed_comp.compiled.cmds != default_comp.compiled.cmds

    rng = np.random.default_rng(19)
    A = rng.integers(-16, 16, size=(32, 16), dtype=np.int8)
    B = rng.integers(-16, 16, size=(16, 32), dtype=np.int8)
    C = np.zeros((32, 32), dtype=np.int32)

    (pack_def,) = default_comp.pack(A=A, B=B, C=C)
    (pack_con,) = constructed_comp.pack(A=A, B=B, C=C)
    assert not np.array_equal(pack_def["lhs"], pack_con["lhs"])
    assert not np.array_equal(pack_def["rhs"], pack_con["rhs"])

    # Verify packing attestation and exact dot-head gather on the constructed carrier.
    launch_prog = constructed_comp.plan.launches[0].program
    assert launch_prog.row_bit_order is not None
    # Re-create logical [dot_count, K] dots to attest and simulate VL64 dot sums.
    lhs_dots = np.repeat(A, 32, axis=0)
    rhs_dots = np.tile(B.T, (32, 1))
    attestation = attest_apu_g2_composed_packing(
        launch_prog, lhs_dots, rhs_dots, pack_con["lhs"], pack_con["rhs"]
    )
    assert attestation["occupied_lanes"] == 1024 * 16
    assert attestation["dot_heads"] == 1024

    # Simulate physical VL64 group-sum carrier: sum each 16-lane aligned block
    # into its block head (col & ~15), then gather through the constructed layout.
    prod = pack_con["lhs"].astype(np.int64) * pack_con["rhs"].astype(np.int64)
    block_sums = prod.reshape(4, 65536 // 16, 16).sum(axis=2)
    physical_out = np.zeros((4, 65536), dtype=launch_prog.output_type.numpy_dtype)
    physical_out[:, ::16] = block_sums.astype(launch_prog.output_type.numpy_dtype)
    gathered = gather_apu_g2_composed_output(launch_prog, physical_out)
    oracle = apu_g2_source_oracle(
        constructed_comp.contract,
        {"A": A.astype(np.int64), "B": B.astype(np.int64)},
        {},
    )["C"]
    np.testing.assert_array_equal(gathered.astype(np.int64), oracle)


def test_apu_g2_composed_and_typed_records_run_construction_and_perturbation():
    target = build_apu_v2_target()
    i8 = APUG2ScalarType(8, True)
    i20 = APUG2ScalarType(20, True)
    composed = APUG2ComposedContractionProgram(
        (i8, i8), i20, (64,), 16, name="dot64_k16"
    )
    comp_default = allo.compile(composed, target, apu_g2_cost, backend="virtual")
    mov = comp_default.placement_ranking.kernels[0].movement
    assert mov.status == "analyzed"
    assert mov.implementation == "construction"
    assert mov.optimality_proven
    assert tuple(mov.construction.count_vectors) == (((4,), (0,)),)
    assert mov.chosen_label == "minimal"
    assert len(mov.ties) >= 2

    # Force a non-default constructed row-bit permutation on the composed record.
    alt_tie = next(
        t
        for t in mov.ties
        if getattr(
            APUG2ComposedContractionProgram(
                (i8, i8),
                i20,
                (64,),
                16,
                row_bit_order=(0, 1, 5, 4, 3, 2),
            ),
            "row_bit_order",
        )
        is not None
        and t.index > 0
    )
    comp_alt = allo.compile(
        composed, target, apu_g2_cost, backend="virtual", layout=alt_tie.layout
    )
    assert comp_alt.compiled.cmds != comp_default.compiled.cmds
    alt_rec = comp_alt.record
    rng = np.random.default_rng(23)
    lhs = rng.integers(-16, 16, size=(64, 16), dtype=np.int8)
    rhs = rng.integers(-16, 16, size=(64, 16), dtype=np.int8)
    p_def = pack_apu_g2_composed_operand(composed, lhs, 0)
    p_alt = pack_apu_g2_composed_operand(alt_rec, lhs, 0)
    assert not np.array_equal(p_def, p_alt)
    assert (
        expected_apu_g2_composed_output(alt_rec, lhs, rhs).tolist()
        == expected_apu_g2_composed_output(composed, lhs, rhs).tolist()
    )

    # Typed DOT and ADD records also exercise direct construction.
    typed_dot = APUG2TypedProgram(
        APUG2TypedOperation.DOT,
        (i8, i8),
        i20,
        (64, 16),
        reduction_extent=16,
        name="typed_dot64",
    )
    td_comp = allo.compile(typed_dot, target, apu_g2_cost, backend="virtual")
    td_mov = td_comp.placement_ranking.kernels[0].movement
    assert td_mov.implementation == "construction"
    assert td_mov.optimality_proven

    typed_add = APUG2TypedProgram(
        APUG2TypedOperation.ADD, (i8, i8), i8, (64, 16), name="typed_add64"
    )
    ta_comp = allo.compile(typed_add, target, apu_g2_cost, backend="virtual")
    ta_mov = ta_comp.placement_ranking.kernels[0].movement
    assert ta_mov.implementation == "construction"
    assert ta_mov.min_cost == 0

    calibrated = with_calibrated_movement_costs(apu_g2_cost)
    cal_comp = allo.compile(_gemm_32x32x16, target, calibrated, backend="virtual")
    cal_mov = cal_comp.placement_ranking.kernels[0].movement
    assert cal_mov.movement_weights == "cost-program"
    assert cal_mov.derived.cost_per_level == (Fraction(29, 32768),)
