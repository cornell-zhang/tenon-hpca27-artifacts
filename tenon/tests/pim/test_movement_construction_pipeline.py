# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pipeline-level tests for minimum-movement construction, fallbacks, and weights."""

from __future__ import annotations

from fractions import Fraction

import pytest

import allo
from allo.dataflow import region as _df_region
from allo.ir.types import bfloat16, float16 as fp16, int8, int32, int64
from allo.perf import cost, rule
from allo.pim.costs import (
    CALIBRATED_MOVEMENT_COSTS,
    aim_cost,
    apu_g2_cost,
    apu_v1_cost,
    attacc_cost,
    samsung_cost,
    upmem_cost,
    with_calibrated_movement_costs,
)
from allo.pim.layout_construction import construct_min_movement_layout
from allo.pim.layout_search import NoLegalLayoutError
from allo.pim.targets import (
    build_aim_target,
    build_apu_v1_target,
    build_apu_v2_target,
    build_attacc_target,
    build_samsung_target,
    build_upmem_target,
)
from allo.spmw_layout_problem import (
    LayoutDerivationError,
    MovementSelectionPolicy,
    movement_selection_policy,
)
from allo.spmw_target import op, target as _target_dec, unit


def _build_xor_virtual_target():
    @_target_dec("xor_virtual_pe")
    def device():
        @unit(mapping={"pe": 4}, capacity=1)
        def pe():
            sram = allo.mem(name="sram", rows=1024, width=64, ports=2)
            op(
                "MAC",
                src=(sram, sram, sram),
                dst=sram,
                fn=lambda x, y, acc: acc + x * y,
                accumulates=True,
                capacity=1,
            )
            op(
                "ADD",
                src=(sram, sram),
                dst=sram,
                fn=lambda x, y: x + y,
                accumulates=False,
                capacity=1,
            )

    device.owner_levels = ("pe",)
    return device


@cost(target="xor_virtual_pe")
def _xor_virtual_cost(target_spec):
    pe = target_spec.unit("pe")

    @rule(target_spec.op("MAC"))
    def mac_rule(event, ctx):
        ctx.step(cycles=1, occupy=[ctx.use(event.primitive), ctx.use(pe)], name="mac")

    @rule(target_spec.op("ADD"))
    def add_rule(event, ctx):
        ctx.step(cycles=1, occupy=[ctx.use(event.primitive), ctx.use(pe)], name="add")


@_df_region()
def _xor_three_kernel_contraction(A: int8[4], B: int8[4], C: int64[4]):
    @allo.work(mapping=[4], args=[A, B, C])
    def kernel(a: int8[4], b: int8[4], c: int64[4]):
        (i,) = allo.get_wid()
        for j in range(4):
            c[i ^ j] = c[i ^ j] + a[i] * b[j]


@_df_region()
def _xor_two_kernel_adapted(A: int32[4], B: int32[4], C: int32[4]):
    @allo.work(mapping=[4], args=[A, B, C])
    def kernel(a: int32[4], b: int32[4], c: int32[4]):
        (i,) = allo.get_wid()
        for j in range(4):
            c[i ^ j] = c[i ^ j] + a[i] * b[i ^ j]


def test_xor_three_kernel_falls_back_to_bounded_search_through_compile():
    """3-kernel XOR contraction c[i ^ j] += a[i] * b[j] cannot align in GL(4, 2);
    allo.compile catches LayoutConstructionDomainError, records the fallback
    reason, runs Algorithm 1 search, and proves the skewed optimum (24 vs 40)."""
    target = _build_xor_virtual_target()
    compiled = allo.compile(
        _xor_three_kernel_contraction, target, _xor_virtual_cost, backend="virtual"
    )
    (kernel,) = compiled.placement_ranking.kernels
    movement = kernel.movement
    assert movement.status == "analyzed"
    assert movement.implementation == "bounded"
    assert movement.optimality_proven
    assert movement.construction is None
    assert (
        movement.construction_fallback
        == "no verified basis for more than two non-coordinate reuse kernels"
    )
    # Element bytes (1, 1, 8) over 4 elements -> per-access weights (4, 4, 32),
    # 4x the normalized oracle case (6 vs 10 -> 24 vs 40; program layout is 108).
    assert movement.min_cost == 24
    assert movement.program_cost == 108
    assert movement.chosen_cost == 24
    assert movement.chosen_label == "minimal"
    assert movement.chosen_attains_movement_bound
    # Verify the selected work_to_iteration keeps span(5, 10) local at level 0.
    chosen_tie = movement.ties[0]
    local_space = movement.derived.owner_flag(chosen_tie.work_to_iteration)[0]
    assert local_space.contains(5) and local_space.contains(10)


def test_xor_two_kernel_uses_adapted_basis_construction_through_compile():
    """With two non-coordinate kernels (a[i] and b[i ^ j], c[i ^ j]), the
    two-subspace decomposition builds an adapted aligned basis directly."""
    target = _build_xor_virtual_target()
    compiled = allo.compile(
        _xor_two_kernel_adapted, target, _xor_virtual_cost, backend="virtual"
    )
    movement = compiled.placement_ranking.kernels[0].movement
    assert movement.status == "analyzed"
    assert movement.implementation == "construction"
    assert movement.construction_fallback is None
    assert movement.construction.alignment == "adapted"
    assert movement.optimality_proven
    assert movement.chosen_label == "minimal"


@_df_region()
def _small_samsung_gemv(W: fp16[256, 16], x: fp16[16], y: fp16[256]):
    @allo.work(mapping=[16, 8], args=[W, x, y])
    def mv(lw: fp16[256, 16], lx: fp16[16], ly: fp16[256]):
        p, q = allo.get_wid()
        base = (p * 8 + q) * 2
        for r in range(2):
            acc: fp16 = 0
            for k in range(16):
                acc += lw[base + r, k] * lx[k]
            ly[base + r] = acc


def test_illegal_canonical_representative_finds_legal_sibling_in_family():
    """An extra legality constraint that rejects both the program/row
    distributions and the high-bit canonical family member must still find a
    legal sibling inside the same count-vector family without discarding it."""
    target = build_samsung_target()

    # Require owner bit 0 (pseudo_channel bit 0) to take carrier bit 1 (work0[1])
    # and owner bit 4 (pim bit 0) to take carrier bit 7 (loop0[0]), rejecting
    # block/cyclic distributions and the high-bit canonical representative.
    def custom_legality(_derived, matrix):
        cols = tuple(matrix.apply(1 << i) for i in range(matrix.n_cols))
        if cols[:4] == (1 << 1, 1 << 2, 1 << 3, 1 << 7) and cols[4:7] == (
            1 << 0,
            1 << 4,
            1 << 5,
        ):
            return None
        return "requires mixed bit subset {1,2,3,7} x {0,4,5}"

    policy = MovementSelectionPolicy(
        max_family_refinements=2,
        max_legality_probes=512,
        extra_legality=custom_legality,
    )
    with movement_selection_policy(policy):
        compiled = allo.compile(
            _small_samsung_gemv,
            target,
            samsung_cost,
            backend="virtual",
            reduction_order="strict",
        )
    kernel = compiled.placement_ranking.kernels[0]
    movement = kernel.movement
    assert movement.implementation == "construction"
    assert movement.construction_fallback is None
    assert movement.optimality_proven
    assert movement.realizable_tie_count == 1
    assert movement.chosen_label == "minimal"
    (legal_tie,) = [t for t in movement.ties if t.realizable]
    cols = tuple(legal_tie.work_to_iteration.apply(1 << i) for i in range(7))
    assert cols == (1 << 1, 1 << 2, 1 << 3, 1 << 7, 1 << 0, 1 << 4, 1 << 5)


@_df_region()
def _tiny_gemv_4x4(W: int32[4, 4], x: int32[4], y: int32[4]):
    @allo.work(mapping=[4], args=[W, x, y])
    def mv(lw: int32[4, 4], lx: int32[4], ly: int32[4]):
        (dpu,) = allo.get_wid()
        ly[dpu] = 0
        for k in range(4):
            ly[dpu] = ly[dpu] + lw[dpu, k] * lx[k]


def test_non_count_constraint_rejecting_all_count_minima_falls_back_to_search():
    """When a non-count-expressible constraint rejects every layout in the
    unconstrained count-minimal family ((1,), (1,)) (cost 32 bytes), the stage
    falls back to bounded enumeration and selects the constrained legal minimum
    (cost 48 bytes, row-only owner map)."""
    target = _build_xor_virtual_target()

    @_df_region()
    def gemv_4x4(W: int32[4, 4], x: int32[4], y: int32[4]):
        @allo.work(mapping=[4], args=[W, x, y])
        def mv(lw: int32[4, 4], lx: int32[4], ly: int32[4]):
            (pe,) = allo.get_wid()
            for k in range(4):
                ly[pe] = ly[pe] + lw[pe, k] * lx[k]

    # Forbid taking exactly 1 row bit and 1 k bit (the unconstrained count
    # minimum 32); require all k bits (bits 2, 3 -> masks 4, 8) to stay local.
    def no_reduction_owner(derived, matrix):
        local = derived.owner_flag(matrix)[0]
        if local.contains(4) and local.contains(8):
            return None
        return "forbids reduction owner bits"

    policy = MovementSelectionPolicy(extra_legality=no_reduction_owner)
    with movement_selection_policy(policy):
        compiled = allo.compile(gemv_4x4, target, _xor_virtual_cost, backend="virtual")
    movement = compiled.placement_ranking.kernels[0].movement
    assert movement.status == "analyzed"
    assert movement.implementation == "bounded"
    assert (
        movement.construction_fallback
        == "extra legality constraint rejected all aligned count-minimal layouts"
    )
    # Unconstrained optimum was 32 (8 * 4 bytes); constrained optimum is 48 (12 * 4).
    assert movement.construction.cost == 32
    assert movement.min_cost == 48
    assert movement.chosen_cost == 48
    assert movement.chosen_label == "minimal"


def test_tie_and_family_caps_report_exact_truncation_through_compile():
    @_df_region()
    def medium_gemv(W: fp16[1024, 16], x: fp16[16], y: fp16[1024]):
        @allo.work(mapping=[16, 8], args=[W, x, y])
        def mv(lw: fp16[1024, 16], lx: fp16[16], ly: fp16[1024]):
            p, q = allo.get_wid()
            base = (p * 8 + q) * 8
            for r in range(8):
                acc: fp16 = 0
                for k in range(16):
                    acc += lw[base + r, k] * lx[k]
                ly[base + r] = acc

    target = build_samsung_target()
    policy = MovementSelectionPolicy(max_family_refinements=2, max_tie_candidates=3)
    with movement_selection_policy(policy):
        compiled = allo.compile(
            medium_gemv,
            target,
            samsung_cost,
            backend="virtual",
            reduction_order="strict",
        )
    movement = compiled.placement_ranking.kernels[0].movement
    assert movement.implementation == "construction"
    assert movement.optimality_proven
    assert movement.family_refinements == 2
    assert not movement.family_refinements_complete
    # 4 row distributions + 2 disjoint high-bit family refinements = 6 ties; 3 crossed.
    assert movement.tie_count == 6
    assert movement.ties_crossed == 3
    assert any("aligned family refinement incomplete" in n for n in movement.notes)
    assert any(
        "3 of 6 tie classes exceed max_tie_candidates=3" in n for n in movement.notes
    )


def test_no_legal_layout_outcome_through_compile():
    """Both intrinsic strict-reduction local-dimension overflow on APU-v1 and an
    unsatisfiable legality constraint yield NoLegalLayoutError in movement."""
    from allo.pim.costs import apu_v1_cost
    from allo.pim.targets import build_apu_v1_target

    apu_target = build_apu_v1_target()

    def strict_gemv_4x64(W: fp16[4, 64], x: fp16[64], y: fp16[4]):
        for i in range(4):
            y[i] = 0.0
            for k in range(64):
                y[i] = y[i] + W[i, k] * x[k]

    compiled = allo.compile(
        strict_gemv_4x64,
        apu_target,
        apu_v1_cost,
        backend="virtual",
        reduction_order="strict",
    )
    movement = compiled.placement_ranking.kernels[0].movement
    assert movement.status == "not-analyzed"
    assert (
        movement.reason
        == "NoLegalLayoutError: strict reductions do not fit in innermost local storage"
    )
    with pytest.raises(NoLegalLayoutError):
        construct_min_movement_layout(movement.derived.search_problem())

    # Also verify extra_legality rejecting all layouts through bounded fallback.
    vtarget = _build_xor_virtual_target()

    @_df_region()
    def gemv_4x4(W: int32[4, 4], x: int32[4], y: int32[4]):
        @allo.work(mapping=[4], args=[W, x, y])
        def mv(lw: int32[4, 4], lx: int32[4], ly: int32[4]):
            (pe,) = allo.get_wid()
            for k in range(4):
                ly[pe] = ly[pe] + lw[pe, k] * lx[k]

    with movement_selection_policy(
        MovementSelectionPolicy(extra_legality=lambda _d, _m: "all layouts forbidden")
    ):
        vcomp = allo.compile(gemv_4x4, vtarget, _xor_virtual_cost, backend="virtual")
    vmov = vcomp.placement_ranking.kernels[0].movement
    assert vmov.status == "not-analyzed"
    assert (
        vmov.reason
        == "NoLegalLayoutError: extra legality constraint admits no legal layout"
    )


@_df_region()
def _upmem_elementwise_add(X: int32[1024], Y: int32[1024], Z: int32[1024]):
    @allo.work(mapping=[8], args=[X, Y, Z])
    def add_kernel(lx: int32[1024], ly: int32[1024], lz: int32[1024]):
        (dpu,) = allo.get_wid()
        for i in range(128):
            lz[dpu * 128 + i] = lx[dpu * 128 + i] + ly[dpu * 128 + i]


@_df_region()
def _upmem_gemm(A: int32[64, 32], B: int32[32, 32], C: int32[64, 32]):
    @allo.work(mapping=[8], args=[A, B, C])
    def mm(la: int32[64, 32], lb: int32[32, 32], lc: int32[64, 32]):
        (dpu,) = allo.get_wid()
        for i in range(8):
            for j in range(32):
                lc[dpu * 8 + i, j] = 0
                for k in range(32):
                    lc[dpu * 8 + i, j] += la[dpu * 8 + i, k] * lb[k, j]


def test_elementwise_and_gemm_workloads_exercise_direct_construction():
    """Unmasked elementwise ops and 2D GEMMs now run through direct
    construction instead of falling back on op/accumulator arity."""
    target = build_upmem_target()
    add_comp = allo.compile(
        _upmem_elementwise_add, target, upmem_cost, backend="virtual"
    )
    add_mov = add_comp.placement_ranking.kernels[0].movement
    assert add_mov.implementation == "construction"
    assert add_mov.construction_fallback is None
    assert add_mov.min_cost == add_mov.program_cost == 0
    assert add_mov.chosen_label == "minimal"
    assert not add_comp.placement_ranking.kernels[0].movement_rejections

    mm_comp = allo.compile(_upmem_gemm, target, upmem_cost, backend="virtual")
    mm_mov = mm_comp.placement_ranking.kernels[0].movement
    assert mm_mov.implementation == "construction"
    assert mm_mov.construction_fallback is None
    assert mm_mov.optimality_proven


def test_calibrated_movement_costs_bind_cleanly_for_all_six_targets():
    specs = [
        ("samsung_hbm_pim", samsung_cost, build_samsung_target()),
        ("aim", aim_cost, build_aim_target()),
        ("upmem", upmem_cost, build_upmem_target()),
        ("attacc", attacc_cost, build_attacc_target()),
        ("apu_v1", apu_v1_cost, build_apu_v1_target()),
        ("apu_v2", apu_g2_cost, build_apu_v2_target()),
    ]
    for name, spec, target in specs:
        default_bound = spec.bind(target)
        calibrated_spec = with_calibrated_movement_costs(spec)
        calibrated_bound = calibrated_spec.bind(target)
        assert not spec.movement_costs
        assert dict(calibrated_spec.movement_costs) == dict(
            CALIBRATED_MOVEMENT_COSTS[name]
        )
        assert calibrated_bound.fingerprint != default_bound.fingerprint
        for level, expected in CALIBRATED_MOVEMENT_COSTS[name].items():
            assert calibrated_bound.movement_cost_per_byte(level) == expected

    # A cost spec with non-empty movement_costs that omits modeled levels fails closed.
    bad = samsung_cost.with_movement_costs({"wrong_level": Fraction(1, 2)})
    compiled = allo.compile(
        _small_samsung_gemv,
        build_samsung_target(),
        bad,
        backend="virtual",
        reduction_order="strict",
    )
    mov = compiled.placement_ranking.kernels[0].movement
    assert mov.status == "not-analyzed"
    assert "omits coefficients for modeled levels" in mov.reason


def test_aim_narrower_splits_report_active_channel_subgroup_movement():
    @_df_region()
    def balanced_gemv(W: bfloat16[2048, 64], x: bfloat16[64], y: bfloat16[2048]):
        @allo.work(mapping=[32], args=[W, x, y])
        def mv(lw: bfloat16[2048, 64], lx: bfloat16[64], ly: bfloat16[2048]):
            (ch,) = allo.get_wid()
            for i in range(64):
                acc: bfloat16 = 0
                for k in range(64):
                    acc += lw[ch * 64 + i, k] * lx[k]
                ly[ch * 64 + i] = acc

    compiled = allo.compile(
        balanced_gemv,
        build_aim_target(),
        aim_cost,
        backend="virtual",
        reduction_order="reassociate",
    )
    kernel = compiled.placement_ranking.kernels[0]
    labels = {
        placement.extra.get("reduction_partitions", 1): placement.extra.get("movement")
        for _pos, placement in kernel.candidates
    }
    assert labels[1] == "minimal"
    for parts in (2, 4, 8, 16):
        assert f"active-channel subgroup ({parts} of 32 channels" in labels[parts]
        assert "subgroup movement " in labels[parts]
    assert labels[32] == "not-minimal"
