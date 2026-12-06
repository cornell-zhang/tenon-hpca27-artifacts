# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""APU v1 contraction legality and vector-plan candidate generation.

This module is deliberately independent of code generation and runtime.  The
public source route receives the shared semantic facts of the matched program
(:func:`allo.spmw_semantics.analyze_program`, derived from the matcher's
structural analysis) and applies the vector plans' legality to them
(`contraction_analysis_from_facts`); it then materializes named layout
candidates.  No decision depends on a Python function or kernel name.  The
older MLIR-text parser was removed in release round 14: every consumer,
including the typed `APUv1Program` route, obtains contraction facts from the
matcher through `allo.spmw_semantics`.

The accepted analysis core is a dense one-reduction contraction with one or
more parallel output axes.  APU plan generation currently realizes the
two-output-axis matrix form, for floating point, integer bitwise, and packed
XNOR/popcount arithmetic::

    C[i, j] = C[i, j] + A[i, k] * B[k, j]

Commuted add/multiply operands are accepted.  Casts between loads and the
product are transparent.  ``math.ctpop(xori(xori(a, b), all_ones))`` is
recognized structurally as raw XNOR/popcount; it is not silently reinterpreted
as the bipolar ``2*popcount-word_bits`` operation.

This boundary also makes the PolyBench subset precise. GEMM and the GEMM
stages of 2mm/3mm fit the dense rank-2 form. Matrix-vector reductions expressed
with an explicit singleton second output axis use a native spatial-K group
reduction plan; a genuinely rank-1 MLIR result still needs normalization to
that layout. Batched contractions, triangular domains, and multi-stage fusion
remain separate legality and program-composition concerns.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product


class ContractionAnalysisError(ValueError):
    """Base class for conservative contraction-analysis failures."""


class NoContractionError(ContractionAnalysisError):
    """Raised when retained MLIR contains no supported contraction update."""


class IllegalContractionError(ContractionAnalysisError):
    """Raised when an update resembles a contraction but is not vector-safe."""


@dataclass(frozen=True)
class LogicalAxis:
    name: str
    extent: int
    lower_bound: int
    upper_bound: int
    step: int
    reduction: bool
    ssa_name: str


@dataclass(frozen=True)
class ValueAccess:
    value: str
    indices: tuple[str, ...]
    mode: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class ContractionAnalysis:
    function: str
    axes: tuple[LogicalAxis, ...]
    output_axes: tuple[str, ...]
    parallel_axes: tuple[str, ...]
    reduction_axis: str
    lhs: ValueAccess
    rhs: ValueAccess
    accumulator: ValueAccess
    output: ValueAccess
    multiply_operation: str
    combine_operation: str
    numeric_type: str
    packed_word_bits: int | None = None
    product_coefficient: int = 1
    accumulator_coefficient: int = 1
    # How the source initializes the output before accumulating: "carried"
    # (no other store: the caller's values), "zero" (a preceding literal-0
    # fill of every element), or "other" (any other store into the output).
    output_initializer: str = "carried"

    @property
    def axis_extents(self) -> dict[str, int]:
        return {axis.name: axis.extent for axis in self.axes}

    @property
    def values(self) -> tuple[str, str, str]:
        return self.lhs.value, self.rhs.value, self.output.value


@dataclass(frozen=True)
class VectorizationCandidate:
    """A named APU layout plan tied to the proven contraction."""

    name: str
    analysis: ContractionAnalysis
    plan: object


# --------------------------------------------------------------------------- #
# Shared semantic facts -> APU v1 contraction analysis (release gate G9)
# --------------------------------------------------------------------------- #
#
# The public source route no longer re-parses MLIR text.  The matcher's
# structural analysis (`allo.spmw_semantics.analyze_program`) establishes the
# contraction facts once; this adapter applies the APU v1 vector plans'
# legality to them and produces the `ContractionAnalysis` the recipe
# catalog, realizer, cost model and runtime consume.  Every rule below is a
# target restriction (what a GVML value layout can represent), not a
# reinterpretation of the program.


def _apu_v1_access(access, labels, function: str, what: str) -> ValueAccess:
    """A `ValueAccess` over source loop labels; rejects non-plain subscripts."""

    if access.shape is None or access.element is None:
        raise IllegalContractionError(
            f"{function}: {what} {access.memref_name!r} has no retained shape or "
            "element type"
        )
    if len(access.dims) != len(access.shape):
        raise IllegalContractionError(
            f"{function}: {what} {access.memref_name!r} is not indexed in every "
            "dimension"
        )
    if any(dim is None for dim in access.dims):
        raise IllegalContractionError(
            f"{function}: {what} {access.memref_name!r} is subscripted by an "
            "expression that is not a plain loop variable; APU v1 vector plans "
            "address whole buffers by loop axes"
        )
    return ValueAccess(
        value=access.parameter or access.memref_name,
        indices=tuple(labels[dim] for dim in access.dims),
        mode="affine" if access.index_map is not None else "memref",
        dtype=access.element.source_text,
        shape=tuple(access.shape),
    )


def _apu_v1_sink_access(sink, labels, function: str) -> ValueAccess:
    if sink.shape is None or sink.element is None:
        raise IllegalContractionError(
            f"{function}: the result is copied to {sink.memref_name!r}, whose shape "
            "or element type is not retained"
        )
    if len(sink.dims) != len(sink.shape) or any(dim is None for dim in sink.dims):
        raise IllegalContractionError(
            f"{function}: the result is copied to {sink.memref_name!r} at a "
            "subscript that is not a plain loop variable"
        )
    return ValueAccess(
        value=sink.parameter or sink.memref_name,
        indices=tuple(labels[dim] for dim in sink.dims),
        mode="affine",
        dtype=sink.element.source_text,
        shape=tuple(sink.shape),
    )


def contraction_analysis_from_facts(contraction) -> ContractionAnalysis:
    """APU v1 vector legality over one shared `Contraction` fact.

    Accepted: one unguarded ``range(N)`` loop nest with exactly one reduction
    loop; two distinct input buffers subscripted by plain loop variables, both
    indexed by the reduction loop; an accumulator that is either a function
    argument indexed by the result loops (``C[i, j] += ...``, carried or
    zero-filled) or a local scalar copied once into a function argument
    (``acc = 0; ...; C[i, j] = acc``); one element type throughout (a VR lane
    holds one 16-bit type); loop extents equal to the buffer extents (the
    plans transfer whole buffers).  Everything else raises
    :class:`IllegalContractionError` naming the restriction.
    """

    c = contraction
    function = c.function
    if c.roles_unresolved:
        raise IllegalContractionError(
            f"{function}: the loop roles of the contraction are not proven "
            f"({c.roles_unresolved})"
        )
    if c.guards:
        raise IllegalContractionError(
            f"{function}: the contraction is under a condition; APU v1 vector "
            "plans execute every iteration of the loop nest"
        )
    if len(c.inputs) != 2:
        raise IllegalContractionError(
            f"{function}: expected two buffer inputs, found {len(c.inputs)}"
        )
    for loop in c.loops:
        if loop.trip is None or not loop.normalized:
            raise IllegalContractionError(
                f"{function}: loop {loop.label!r} is not 'range(N)' with a constant "
                "N; APU v1 vector plans map whole loop extents onto value layouts"
            )
    labels = {loop.var: loop.label for loop in c.loops}
    if len(set(labels.values())) != len(labels):
        labels = {loop.var: loop.var for loop in c.loops}
    if len(c.reduction_vars) != 1:
        raise IllegalContractionError(
            f"{function}: expected one reduction axis, found "
            f"{[labels[v] for v in c.reduction_vars]}"
        )
    (reduction_var,) = c.reduction_vars
    result_vars = c.result_vars
    if not result_vars:
        raise IllegalContractionError(
            f"{function}: vector contraction needs at least one output axis"
        )

    lhs = _apu_v1_access(c.inputs[0], labels, function, "operand")
    rhs = _apu_v1_access(c.inputs[1], labels, function, "operand")
    acc = c.accumulator
    if acc.local:
        # ``acc: T = 0; for k: acc += ...; C[...] = acc``: the result lives in
        # the single external sink.  The plan computes the sink from zero.
        if c.accumulator_init != "zero":
            raise IllegalContractionError(
                f"{function}: local accumulator {acc.memref_name!r} is initialized "
                f"as {c.accumulator_init!r}"
            )
        sinks = c.external_sinks
        if len(c.sinks) != 1 or len(sinks) != 1:
            raise IllegalContractionError(
                f"{function}: the local accumulator {acc.memref_name!r} is copied "
                f"to {len(c.sinks)} buffer(s); APU v1 vector plans write exactly "
                "one output buffer"
            )
        output = _apu_v1_sink_access(sinks[0], labels, function)
        accumulator = output
        output_initializer = "zero"
        if acc.element is None or acc.element != sinks[0].element:
            raise IllegalContractionError(
                f"{function}: the accumulator {acc.memref_name!r} and its output "
                f"{sinks[0].memref_name!r} have different element types; a VR lane "
                "holds one type"
            )
    else:
        if c.sinks:
            raise IllegalContractionError(
                f"{function}: the result {acc.memref_name!r} is also copied to "
                f"{[s.memref_name for s in c.sinks]}; APU v1 vector plans write the "
                "accumulator buffer only"
            )
        if c.accumulator_init not in ("zero", "carried"):
            raise IllegalContractionError(
                f"{function}: output {acc.memref_name!r} is also written by a store "
                "that is not a preceding literal-0 fill of every element; APU v1 "
                "vector plans support only 'C[...] += ...' onto the caller's output "
                "or after such a fill"
            )
        output = _apu_v1_access(acc, labels, function, "accumulator")
        accumulator = output
        output_initializer = c.accumulator_init

    output_axes = tuple(output.indices)
    if len(set(output_axes)) != len(output_axes):
        raise IllegalContractionError(
            f"{function}: output {output.value}{output_axes} is not indexed by "
            "distinct enclosing loop axes"
        )
    result_labels = tuple(labels[v] for v in result_vars)
    if set(output_axes) != set(result_labels):
        raise IllegalContractionError(
            f"{function}: output {output.value}{output_axes} is not indexed by "
            f"exactly the result loops {result_labels}"
        )
    reduction = labels[reduction_var]
    if reduction not in lhs.indices or reduction not in rhs.indices:
        raise IllegalContractionError(
            f"{function}: both multiplicands must reference reduction axis "
            f"{reduction!r}"
        )
    if c.input_aliases_accumulator:
        raise IllegalContractionError(
            f"{function}: operand {c.input_aliases_accumulator} aliases the output "
            f"{output.value}; a vector plan reads every operand before it writes "
            "the output; write the result to a separate buffer"
        )
    if c.same_buffer or (
        c.inputs[0].value_ref is not None
        and c.inputs[0].value_ref == c.inputs[1].value_ref
    ):
        raise IllegalContractionError(
            f"{function}: both multiplicands {lhs.value}{lhs.indices} and "
            f"{rhs.value}{rhs.indices} read one buffer; pass it as two parameters"
        )
    legal = set(output_axes) | {reduction}
    for access in (lhs, rhs):
        unknown = set(access.indices) - legal
        if unknown:
            raise IllegalContractionError(
                f"{function}: access {access.value}{access.indices} uses "
                f"non-contraction indices {sorted(unknown)}"
            )
    for axis in output_axes:
        if axis not in lhs.indices and axis not in rhs.indices:
            raise IllegalContractionError(
                f"{function}: output axis {axis!r} does not index either input"
            )
    extents = {labels[loop.var]: loop.trip for loop in c.loops}
    for access in (lhs, rhs, output):
        for axis, extent in zip(access.indices, access.shape):
            if extents[axis] != extent:
                raise IllegalContractionError(
                    f"{function}: {access.value}{access.indices} has extent {extent} "
                    f"along {axis!r} but the loop runs {extents[axis]} iterations; "
                    "APU v1 vector plans transfer whole buffers, so loop extents "
                    "must equal the buffer extents"
                )
    numeric = c.numeric
    if numeric is None:
        raise IllegalContractionError(f"{function}: the accumulator type is unknown")
    if {lhs.dtype, rhs.dtype, output.dtype} != {numeric.source_text}:
        raise IllegalContractionError(
            f"{function}: operands {lhs.dtype}, {rhs.dtype} and output "
            f"{output.dtype} mix element types; a VR lane holds one 16-bit type"
        )

    axes = tuple(
        LogicalAxis(
            name=labels[loop.var],
            extent=loop.trip,
            lower_bound=loop.lower,
            upper_bound=loop.upper,
            step=loop.step,
            reduction=loop.var == reduction_var,
            ssa_name=loop.var,
        )
        for loop in c.loops
    )
    return ContractionAnalysis(
        function,
        axes,
        output_axes,
        output_axes,
        reduction,
        lhs,
        rhs,
        accumulator,
        output,
        c.product_operation,
        c.accumulate_operation,
        numeric.source_text,
        numeric.bits if c.product_kind == "popcount" else None,
        output_initializer=output_initializer,
    )


def apu_v1_contraction_analysis(program) -> ContractionAnalysis:
    """The one contraction of a shared `ProgramFacts` the vector plans lower.

    Raises :class:`NoContractionError` when the matched program has no
    contraction (the caller may route it elsewhere) and
    :class:`IllegalContractionError` when it has one the vector plans cannot
    realize, or effects besides it.
    """

    if not program.contractions:
        raise NoContractionError(
            f"{program.function}: the matched program contains no mul-add "
            "contraction"
        )
    if program.foreign_functions:
        raise IllegalContractionError(
            f"{program.function}: matched code also lives in "
            f"{list(program.foreign_functions)}; the vector plans lower one function"
        )
    if len(program.contractions) != 1:
        raise IllegalContractionError(
            f"{program.function}: {len(program.contractions)} contractions were "
            "matched; APU v1 vector plans lower exactly one contraction per "
            "function"
        )
    extra = [m.target_op_name for m in program.other_matches] + [
        e.target_op_name for e in program.epilogues
    ]
    if extra:
        raise IllegalContractionError(
            f"{program.function}: the function also computes {extra}, which the "
            "APU v1 vector plans do not realize alongside the contraction"
        )
    return contraction_analysis_from_facts(program.contractions[0])


def _layout_api():
    # Kept local so the analyzer remains usable while the provisional planning
    # API evolves independently.
    from .apu_v1_layout import (
        APUReduction,
        APUV1Plan,
        AffineTiledLayout,
        IterationLayout,
        PlanOperation,
        OutputBatching,
        OutputTilePlacement,
        TemporalAxis,
        Transfer,
        TransferLayout,
        TransferRouteStep,
        ReuseWindow,
        ValueLayout,
    )

    return (
        APUReduction,
        APUV1Plan,
        AffineTiledLayout,
        IterationLayout,
        PlanOperation,
        OutputBatching,
        OutputTilePlacement,
        TemporalAxis,
        Transfer,
        TransferLayout,
        TransferRouteStep,
        ReuseWindow,
        ValueLayout,
    )


GEMV_TILE_FAMILY = "spatial_gemv_group_reduction"
# Reduction tiles a spatial GEMV may place in one 32K VR; each tile is one
# cost-ranked candidate (``spatial_gemv_group_reduction_k<tile>``).
_GEMV_REDUCTION_TILES = (32, 64, 128, 256, 512, 1024, 2048)
_GEMV_VR_LANES = 32768
# Resident vector tiles of the reduction axis the GEMV realization keeps live.
_GEMV_MAX_RESIDENT_TILES = 10


def _padded_extent(extent):
    return 1 << (int(extent) - 1).bit_length()


def gemv_reduction_tile_domain(analysis: ContractionAnalysis):
    """Legal spatial-GEMV reduction tiles, in the former heuristic order.

    A tile is legal when its padded width divides the 32K VR lanes and the
    reduction axis needs at most ``_GEMV_MAX_RESIDENT_TILES`` resident tiles;
    L3/VR capacity is checked again when each plan is realized.  Each entry is
    ``(tile, padded_tile, resident_tiles, rows_per_vr, matrix_tiles)``.  The
    order (fewest matrix tiles, fewest resident tiles, widest tile) only
    breaks cost ties; selection ranks every entry by the cost program.
    """

    row_axis = analysis.output_axes[0]
    rows = analysis.axis_extents[row_axis]
    reduction_extent = analysis.axis_extents[analysis.reduction_axis]
    entries = {}
    for reduction_tile in _GEMV_REDUCTION_TILES:
        tile = min(reduction_extent, reduction_tile)
        padded_tile = _padded_extent(tile)
        resident_count = (reduction_extent + padded_tile - 1) // padded_tile
        if resident_count > _GEMV_MAX_RESIDENT_TILES:
            continue
        rows_per_vr = _GEMV_VR_LANES // padded_tile
        matrix_tiles = ((rows + rows_per_vr - 1) // rows_per_vr) * resident_count
        entries.setdefault(
            tile, (tile, padded_tile, resident_count, rows_per_vr, matrix_tiles)
        )
    return tuple(
        sorted(entries.values(), key=lambda item: (item[4], item[2], -item[1]))
    )


def _candidate_recipes(analysis: ContractionAnalysis):
    output_axes = analysis.output_axes
    reduction = analysis.reduction_axis
    singleton_gemv = (
        len(output_axes) == 2 and analysis.axis_extents[output_axes[1]] == 1
    )
    gemv_tiles = gemv_reduction_tile_domain(analysis) if singleton_gemv else ()
    if singleton_gemv and not gemv_tiles:
        raise IllegalContractionError(
            "spatial GEMV needs at most ten resident vector tiles"
        )
    return (
        {
            "name": "baseline_spatial_reduction",
            "spatial_axes": output_axes + (reduction,),
            "temporal_axes": (),
            "temporal_strategy": "none",
            "reduction_strategy": "spatial",
            "coalesced": False,
            "broadcast": False,
            "accumulator_block": 1,
            "lookup_storage": "l3",
        },
        {
            "name": "temporal_svp",
            "spatial_axes": output_axes,
            "temporal_axes": (reduction,),
            "temporal_strategy": "svp",
            "reduction_strategy": "temporal",
            "coalesced": False,
            "broadcast": False,
            "accumulator_block": 1,
            "lookup_storage": "l3",
        },
        {
            "name": "temporal_dma_coalescing",
            "spatial_axes": output_axes,
            "temporal_axes": (reduction,),
            "temporal_strategy": "svp",
            "reduction_strategy": "temporal",
            "coalesced": True,
            "broadcast": False,
            "accumulator_block": 1,
            "lookup_storage": "l3",
        },
        {
            "name": "temporal_dma_coalescing_broadcast_friendly",
            "spatial_axes": output_axes,
            "temporal_axes": (reduction,),
            "temporal_strategy": "svp",
            "reduction_strategy": "temporal",
            "coalesced": True,
            "broadcast": True,
            "accumulator_block": 1,
            "lookup_storage": "l3",
        },
        *(
            {
                "name": (
                    "temporal_dma_coalescing_broadcast_friendly_"
                    f"acc{accumulator_block}"
                    + ("_l4" if lookup_storage == "l4" else "")
                ),
                "spatial_axes": output_axes,
                "temporal_axes": (reduction,),
                "temporal_strategy": "svp",
                "reduction_strategy": "temporal",
                "coalesced": True,
                "broadcast": True,
                "accumulator_block": accumulator_block,
                "lookup_storage": lookup_storage,
            }
            for accumulator_block in (2, 4, 8)
            for lookup_storage in ("l3", "l4")
        ),
        *(
            {
                "name": f"{GEMV_TILE_FAMILY}_k{tile}",
                "spatial_axes": output_axes + (reduction,),
                "temporal_axes": (),
                "temporal_strategy": "none",
                "reduction_strategy": "spatial",
                "coalesced": True,
                "broadcast": False,
                "accumulator_block": 1,
                "lookup_storage": "l3",
                "gemv": True,
                "gemv_tile": (tile, rows_per_vr),
                "tile_decision": {
                    "family": GEMV_TILE_FAMILY,
                    "parameter": "reduction_tile",
                    "tile": tile,
                    "candidates": tuple(entry[0] for entry in gemv_tiles),
                    "legality": (
                        "padded tile divides the 32K VR lanes; at most "
                        f"{_GEMV_MAX_RESIDENT_TILES} resident reduction tiles; "
                        "L3/VR capacity re-checked at realization"
                    ),
                    "selection": "cost_ranked",
                },
            }
            for tile, _padded, _resident, rows_per_vr, _matrix in gemv_tiles
        ),
    )


_UNIT_AXIS = "__apu_v1_unit"
_ONE_DIMENSIONAL_SUBSET = (
    "One-dimensional matrix-vector reductions are the next enabled vector subset."
)


def _lift_unit_output_axis(analysis: ContractionAnalysis) -> ContractionAnalysis:
    """Give a 1-D-output contraction a trailing unit output axis.

    ``y[i] += W[i, k] * x[k]`` becomes ``y[i, u] += W[i, k] * x[k, u]`` with
    ``extent(u) == 1``, which is exactly the singleton-GEMV form the existing
    ``spatial_gemv_group_reduction`` recipe plans. The operand without the
    output axis is the vector that receives the unit axis.
    """

    if len(analysis.output_axes) != 1:
        return analysis
    (output_axis,) = analysis.output_axes
    lhs_has = output_axis in analysis.lhs.indices
    rhs_has = output_axis in analysis.rhs.indices
    if lhs_has == rhs_has:
        raise IllegalContractionError(
            "APU v1 plan generation currently requires two output axes; "
            f"analysis discovered {analysis.output_axes}. {_ONE_DIMENSIONAL_SUBSET}"
        )

    def lifted(access: ValueAccess) -> ValueAccess:
        return replace(
            access,
            indices=access.indices + (_UNIT_AXIS,),
            shape=tuple(access.shape) + (1,),
        )

    unit = LogicalAxis(
        name=_UNIT_AXIS,
        extent=1,
        lower_bound=0,
        upper_bound=1,
        step=1,
        reduction=False,
        ssa_name="",
    )
    return replace(
        analysis,
        axes=analysis.axes + (unit,),
        output_axes=analysis.output_axes + (_UNIT_AXIS,),
        parallel_axes=analysis.parallel_axes + (_UNIT_AXIS,),
        output=lifted(analysis.output),
        accumulator=lifted(analysis.accumulator),
        lhs=analysis.lhs if lhs_has else lifted(analysis.lhs),
        rhs=analysis.rhs if rhs_has else lifted(analysis.rhs),
    )


def generate_apu_v1_vectorization_candidates(
    analysis_or_program,
    *,
    recipes=None,
) -> tuple[VectorizationCandidate, ...]:
    """Create MICRO-motivated plans for a proven contraction.

    Takes a `ContractionAnalysis` or the shared `ProgramFacts`
    (:func:`allo.spmw_semantics.analyze_program`) of the matched source.
    """
    if isinstance(analysis_or_program, ContractionAnalysis):
        analysis = analysis_or_program
    else:
        analysis = apu_v1_contraction_analysis(analysis_or_program)
    if analysis.output_initializer == "other":
        # Vector plans either accumulate onto the caller's output or start
        # from zero; any other store into the output would be dropped.
        raise IllegalContractionError(
            f"{analysis.function}: output {analysis.output.value} is also written "
            "by a store that is not a preceding literal-0 fill of every element; "
            "APU v1 vector plans support only 'C[...] += ...' onto the caller's "
            "output or after such a fill"
        )
    analysis = _lift_unit_output_axis(analysis)
    if len(analysis.output_axes) != 2:
        next_subset = (
            "One-dimensional matrix-vector reductions are the next enabled "
            "vector subset."
            if len(analysis.output_axes) == 1
            else "Batched-output contractions require an additional output "
            "layout axis."
        )
        raise IllegalContractionError(
            "APU v1 plan generation currently requires two output axes; "
            f"analysis discovered {analysis.output_axes}. {next_subset}"
        )
    (
        APUReduction,
        APUV1Plan,
        AffineTiledLayout,
        IterationLayout,
        PlanOperation,
        OutputBatching,
        OutputTilePlacement,
        TemporalAxis,
        Transfer,
        TransferLayout,
        TransferRouteStep,
        ReuseWindow,
        ValueLayout,
    ) = _layout_api()
    extents = analysis.axis_extents
    axis_order = tuple(axis.name for axis in analysis.axes)
    total_iterations = 1
    for extent in extents.values():
        total_iterations *= extent
    output_elements = 1
    for axis in analysis.output_axes:
        output_elements *= extents[axis]

    def padded(extent):
        return 1 << (int(extent) - 1).bit_length()

    def spatial_tiles(spatial_axes):
        # Grow a validity-masked power-of-two tile within one 32K VR.  Favor
        # the reduction axis first for the baseline group reduction, then
        # round-robin output axes.  Full problem extents remain in metadata.
        tiles = {axis: 1 for axis in spatial_axes}
        priority = tuple(reversed(spatial_axes))
        for axis in priority:
            while True:
                candidate = min(extents[axis], tiles[axis] * 2)
                if candidate == tiles[axis]:
                    break
                trial = dict(tiles)
                trial[axis] = candidate
                lanes = 1
                for value in trial.values():
                    lanes *= padded(value)
                if lanes <= 32768:
                    tiles = trial
                else:
                    break
        return tiles

    def batched_layout(
        logical_extents,
        tile_extents,
        *,
        within_dim="vr_lane",
        batch_dim="vr_batch",
        physical_within_size=None,
    ):
        from ..spmw_linear_layout import LinearLayout

        names = tuple(logical_extents)
        padded_full = {axis: padded(logical_extents[axis]) for axis in names}
        padded_tile = {axis: padded(tile_extents.get(axis, 1)) for axis in names}
        lane_extent = 1
        for extent in padded_tile.values():
            lane_extent *= extent
        if lane_extent > 32768:
            raise IllegalContractionError(
                f"spatial tile needs {lane_extent} lanes, exceeding one 32K VR"
            )
        batch_extents = {axis: padded_full[axis] // padded_tile[axis] for axis in names}
        batch_extent = 1
        for extent in batch_extents.values():
            batch_extent *= extent

        lane_shift = {}
        batch_shift = {}
        trailing_lane = trailing_batch = 1
        for axis in reversed(names):
            lane_shift[axis] = trailing_lane
            batch_shift[axis] = trailing_batch
            trailing_lane *= padded_tile[axis]
            trailing_batch *= batch_extents[axis]
        bases = {}
        for axis in names:
            tile_bits = padded_tile[axis].bit_length() - 1
            full_bits = padded_full[axis].bit_length() - 1
            vectors = [(lane_shift[axis] << bit, 0) for bit in range(tile_bits)]
            vectors.extend(
                (0, batch_shift[axis] << (bit - tile_bits))
                for bit in range(tile_bits, full_bits)
            )
            bases[axis] = vectors
        carrier = LinearLayout(
            bases,
            (within_dim, batch_dim),
            (lane_extent, batch_extent),
        )
        return AffineTiledLayout(
            carrier,
            logical_extents,
            physical_out_sizes=(
                int(physical_within_size or lane_extent),
                batch_extent,
            ),
        )

    def iteration_layout(recipe):
        if "spatial_tiles" in recipe:
            spatial = dict(recipe["spatial_tiles"])
        elif recipe.get("gemv"):
            row_axis, column_axis = analysis.output_axes
            reduction_tile, rows_per_vr = recipe["gemv_tile"]
            spatial = {
                row_axis: min(extents[row_axis], rows_per_vr),
                column_axis: 1,
                analysis.reduction_axis: reduction_tile,
            }
        else:
            spatial = spatial_tiles(recipe["spatial_axes"])
        tiles = {axis: spatial.get(axis, 1) for axis in axis_order}
        layout = batched_layout(extents, tiles)
        temporal = tuple(
            TemporalAxis(
                axis,
                extents[axis],
                carried_values=(analysis.output.value,),
            )
            for axis in recipe["temporal_axes"]
        )
        return IterationLayout(axis_order, layout, temporal), tiles

    candidates = []
    recipe_list = _candidate_recipes(analysis) if recipes is None else tuple(recipes)
    for recipe in recipe_list:
        planned_iteration_layout, tile_sizes = iteration_layout(recipe)
        if "spatial_tiles" in recipe:
            output_tile_sizes = {
                axis: tile_sizes[axis] for axis in analysis.output_axes
            }
        else:
            output_tile_sizes = spatial_tiles(analysis.output_axes)

        def value_layout(access, *, output=False):
            replicas = (
                ()
                if output
                else tuple(
                    axis for axis in analysis.output_axes if axis not in access.indices
                )
            )
            # Storage follows iteration-axis order, independent of source
            # operand index order.  This keeps the physical lane meaning
            # consistent (row-major output lanes, reduction in vr_batch) and
            # makes replication an actual layout property rather than an ABI
            # transpose.
            varying = set(access.indices) | set(replicas)
            value_axes = tuple(axis for axis in axis_order if axis in varying)
            value_extents = {axis: extents[axis] for axis in value_axes}
            value_tiles = {
                axis: (
                    output_tile_sizes.get(axis, 1)
                    if output
                    else tile_sizes.get(axis, 1)
                )
                for axis in value_axes
            }
            return ValueLayout(
                access.value,
                access.indices,
                replica_axes=replicas,
                layout=batched_layout(value_extents, value_tiles),
            )

        value_layouts = (
            value_layout(analysis.lhs),
            value_layout(analysis.rhs),
            value_layout(analysis.output, output=True),
        )

        row_axis, column_axis = analysis.output_axes
        row_tile = padded(output_tile_sizes[row_axis])
        column_tile = padded(output_tile_sizes[column_axis])
        reduction_tile = padded(tile_sizes.get(analysis.reduction_axis, 1))

        def window(axis, tile):
            return ReuseWindow(axis, tile, extents[axis])

        compute_windows = (
            window(row_axis, row_tile),
            window(column_axis, column_tile),
            window(analysis.reduction_axis, reduction_tile),
        )

        def compact_layout(access, *, out_dim="l4_offset"):
            logical = {axis: extents[axis] for axis in access.indices}
            return AffineTiledLayout.packed(logical, out_dim=out_dim, max_extent=None)

        def endpoint(
            storage,
            access,
            layout,
            *,
            replicas=(),
            role="",
            padded_tile_extents=None,
        ):
            return TransferLayout(
                storage,
                access.indices,
                layout,
                replica_axes=tuple(replicas),
                role=role,
                padded_tile_extents=padded_tile_extents or {},
            )

        def input_transfer(access, compute):
            compute_endpoint = endpoint(
                "compute_vr",
                access,
                compute.layout,
                replicas=compute.replica_axes,
                role="expanded_compute",
            )
            if recipe.get("gemv"):
                if access.value == analysis.lhs.value:
                    gemv_compute_windows = (
                        window(row_axis, padded(tile_sizes[row_axis])),
                        window(column_axis, padded(tile_sizes[column_axis])),
                        window(
                            analysis.reduction_axis,
                            padded(tile_sizes[analysis.reduction_axis]),
                        ),
                    )
                    l4 = endpoint(
                        "l4_expanded",
                        access,
                        compute.layout,
                        replicas=compute.replica_axes,
                        role="packed_gemv_matrix_tiles",
                    )
                    l1 = endpoint(
                        "l1",
                        access,
                        compute.layout,
                        replicas=compute.replica_axes,
                        role="gemv_matrix_dma_staging",
                    )
                    return Transfer(
                        access.value,
                        "in",
                        route=(
                            TransferRouteStep(
                                "dma_l4_l1_32k",
                                l4,
                                l1,
                                executed_at=gemv_compute_windows,
                            ),
                            TransferRouteStep(
                                "load_vr",
                                l1,
                                compute_endpoint,
                                executed_at=gemv_compute_windows,
                            ),
                        ),
                    )

                # Collapse high output-row replica bits in storage. One
                # pre-expanded vector VR is therefore shared by every matrix
                # row tile instead of being materialized once per tile.
                from ..spmw_linear_layout import LinearLayout

                carrier = compute.layout.carrier
                gemv_row_tile = padded(tile_sizes[row_axis])
                row_bits = gemv_row_tile.bit_length() - 1
                resident_bases = {
                    axis: [tuple(vector) for vector in vectors]
                    for axis, vectors in carrier.bases.items()
                }
                resident_bases[row_axis] = resident_bases[row_axis][:row_bits]
                carrier_reduction_batches = max(
                    1,
                    padded(extents[analysis.reduction_axis]) // reduction_tile,
                )
                resident_carrier = LinearLayout(
                    resident_bases,
                    carrier.out_dims,
                    (32768, carrier_reduction_batches),
                )
                resident_layout = AffineTiledLayout(
                    resident_carrier,
                    {
                        **compute.layout.input_extents,
                        row_axis: min(gemv_row_tile, extents[row_axis]),
                    },
                    physical_out_sizes=(32768, carrier_reduction_batches),
                )
                l4 = endpoint(
                    "l4_expanded",
                    access,
                    resident_layout,
                    replicas=compute.replica_axes,
                    role="resident_gemv_vector_image",
                )
                l1 = endpoint(
                    "l1",
                    access,
                    resident_layout,
                    replicas=compute.replica_axes,
                    role="gemv_vector_dma_staging",
                )
                resident = endpoint(
                    "resident_vr",
                    access,
                    resident_layout,
                    replicas=compute.replica_axes,
                    role="resident_gemv_vector",
                )
                vector_window = (window(analysis.reduction_axis, reduction_tile),)
                row_residency = (window(row_axis, gemv_row_tile),)
                return Transfer(
                    access.value,
                    "in",
                    route=(
                        TransferRouteStep(
                            "dma_l4_l1_32k",
                            l4,
                            l1,
                            executed_at=vector_window,
                            resident_across=row_residency,
                        ),
                        TransferRouteStep(
                            "load_vr",
                            l1,
                            resident,
                            executed_at=vector_window,
                            resident_across=row_residency,
                        ),
                    ),
                )
            if not recipe["broadcast"]:
                if recipe["coalesced"]:
                    source = endpoint(
                        "l4_expanded",
                        access,
                        compute.layout,
                        replicas=compute.replica_axes,
                        role="preexpanded_dma_image",
                    )
                    route = (
                        TransferRouteStep(
                            "dma_l4_l1_32k",
                            source,
                            compute_endpoint,
                            temporal_axis=analysis.reduction_axis,
                            executed_at=compute_windows,
                        ),
                    )
                else:
                    source = endpoint(
                        "l4_expanded",
                        access,
                        compute.layout,
                        replicas=compute.replica_axes,
                        role="preexpanded_pio_image",
                    )
                    route = (
                        TransferRouteStep(
                            "direct",
                            source,
                            compute_endpoint,
                            temporal_axis=analysis.reduction_axis,
                            executed_at=compute_windows,
                        ),
                    )
                return Transfer(access.value, "in", route=route)

            replicas = set(compute.replica_axes)
            if column_axis in replicas:
                # A compact row operand is one lookup table per (output-row
                # tile, reduction step).  The unblocked MICRO plan may retain
                # it in L3.  Accumulator-blocked plans lookup directly from L4
                # so dense workloads are not constrained by ARC cache capacity.
                table_slots = 32768 // column_tile
                table_tiles = {
                    axis: (
                        min(table_slots, padded(extents[axis]))
                        if axis == row_axis
                        else 1
                    )
                    for axis in access.indices
                }
                table_layout = batched_layout(
                    {axis: extents[axis] for axis in access.indices},
                    table_tiles,
                    within_dim="lookup_entry",
                    batch_dim="lookup_table",
                    physical_within_size=table_slots,
                )
                l4 = endpoint(
                    "l4",
                    access,
                    table_layout,
                    role="compact_lookup_tables",
                    padded_tile_extents={row_axis: table_slots},
                )
                l3 = endpoint(
                    "l3",
                    access,
                    table_layout,
                    role="resident_lookup_tables",
                    padded_tile_extents={row_axis: table_slots},
                )
                table_windows = (
                    window(row_axis, row_tile),
                    window(column_axis, column_tile),
                    window(analysis.reduction_axis, 1),
                )
                lookup_source = l3 if recipe["lookup_storage"] == "l3" else l4
                route = (
                    *(
                        (
                            TransferRouteStep(
                                "dma_l4_l3",
                                l4,
                                l3,
                                parameters={"whole_operand": True},
                            ),
                        )
                        if recipe["lookup_storage"] == "l3"
                        else ()
                    ),
                    TransferRouteStep(
                        "lookup",
                        lookup_source,
                        compute_endpoint,
                        temporal_axis=analysis.reduction_axis,
                        executed_at=table_windows,
                        parameters={
                            "table_size": table_slots,
                            "group_size": column_tile,
                            "subgroup_size": 1,
                        },
                    ),
                )
                return Transfer(access.value, "in", route=route)

            if row_axis in replicas:
                # Eight contiguous reduction rows share each resident VR.  The
                # packed RHS is loaded once and remains live while all output
                # row batches execute; subgroup duplication expands the chosen
                # 1K row into the 32 row groups of a compute VR.
                rows_per_vr = min(8, padded(extents[analysis.reduction_axis]), row_tile)
                stage_extents = {axis: extents[axis] for axis in access.indices}
                stage_tiles = {
                    axis: (
                        rows_per_vr
                        if axis == analysis.reduction_axis
                        else min(column_tile, padded(extents[axis]))
                    )
                    for axis in access.indices
                }
                l4_layout = batched_layout(
                    stage_extents,
                    stage_tiles,
                    within_dim="l4_chunk_offset",
                    batch_dim="resident_chunk",
                    physical_within_size=32768,
                )
                l1_layout = batched_layout(
                    stage_extents,
                    stage_tiles,
                    within_dim="l1_offset",
                    batch_dim="resident_chunk",
                    physical_within_size=32768,
                )
                duplicate_group_size = rows_per_vr * column_tile
                active_vr_extent = row_tile * column_tile
                if active_vr_extent % duplicate_group_size:
                    raise IllegalContractionError(
                        "resident RHS group must divide the active compute VR"
                    )
                resident_repeats = active_vr_extent // duplicate_group_size
                resident_extents = {
                    "resident_repeat": resident_repeats,
                    **stage_extents,
                }
                resident_tiles = {
                    "resident_repeat": resident_repeats,
                    **stage_tiles,
                }
                resident_layout = batched_layout(
                    resident_extents,
                    resident_tiles,
                    within_dim="vr_lane",
                    batch_dim="resident_vr",
                    physical_within_size=32768,
                )
                l4 = endpoint("l4", access, l4_layout, role="packed_rhs")
                l1 = endpoint("l1", access, l1_layout, role="dma_staging")
                resident = endpoint(
                    "resident_vr",
                    access,
                    resident_layout,
                    replicas=("resident_repeat",),
                    role="resident_rhs",
                )
                load_window = (
                    window(column_axis, column_tile),
                    window(analysis.reduction_axis, rows_per_vr),
                )
                row_residency = (window(row_axis, row_tile),)
                expand_windows = (
                    window(row_axis, row_tile),
                    window(column_axis, column_tile),
                    window(analysis.reduction_axis, 1),
                )
                shared_parameters = {
                    "rows_per_vr": rows_per_vr,
                    "group_size": duplicate_group_size,
                    "subgroup_size": column_tile,
                    "resident_vr_extent": 32768,
                    "active_vr_extent": active_vr_extent,
                    "replication_factor": resident_repeats,
                }
                route = (
                    TransferRouteStep(
                        "dma_l4_l1_32k",
                        l4,
                        l1,
                        executed_at=load_window,
                        resident_across=row_residency,
                        parameters=shared_parameters,
                    ),
                    TransferRouteStep(
                        "load_vr",
                        l1,
                        resident,
                        executed_at=load_window,
                        resident_across=row_residency,
                        parameters=shared_parameters,
                    ),
                    TransferRouteStep(
                        "duplicate_subgroup",
                        resident,
                        compute_endpoint,
                        temporal_axis=analysis.reduction_axis,
                        executed_at=expand_windows,
                        parameters=shared_parameters,
                    ),
                )
                return Transfer(access.value, "in", route=route)
            raise IllegalContractionError(
                f"input {access.value!r} has no output-axis replication to expand"
            )

        output_compute = endpoint(
            "compute_vr",
            analysis.output,
            value_layouts[2].layout,
            role="output_compute",
        )
        output_l4 = endpoint(
            "l4",
            analysis.output,
            value_layouts[2].layout,
            role="tiled_compact_output",
        )
        output_l1 = endpoint(
            "l1",
            analysis.output,
            value_layouts[2].layout,
            role="output_dma_staging",
        )
        output_windows = (
            window(row_axis, row_tile),
            window(column_axis, column_tile),
        )
        output_ingress_route = (
            (
                TransferRouteStep(
                    "dma_l4_l1_32k",
                    output_l4,
                    output_l1,
                    executed_at=output_windows,
                ),
                TransferRouteStep(
                    "load_vr",
                    output_l1,
                    output_compute,
                    executed_at=output_windows,
                ),
            )
            if recipe["coalesced"] and not recipe.get("gemv")
            else (
                TransferRouteStep(
                    "direct",
                    output_l4,
                    output_compute,
                    executed_at=output_windows,
                ),
            )
        )
        output_egress_route = (
            TransferRouteStep(
                (
                    "dma_vr_l4"
                    if recipe["coalesced"] and not recipe.get("gemv")
                    else "direct"
                ),
                output_compute,
                output_l4,
                executed_at=output_windows,
            ),
        )
        transfers = (
            input_transfer(analysis.lhs, value_layouts[0]),
            input_transfer(analysis.rhs, value_layouts[1]),
            Transfer(analysis.output.value, "in", route=output_ingress_route),
            Transfer(analysis.output.value, "out", route=output_egress_route),
        )
        reduction_strategy = APUReduction(
            analysis.reduction_axis,
            kind=recipe["reduction_strategy"],
            group_size=(
                padded(tile_sizes[analysis.reduction_axis])
                if analysis.reduction_axis in tile_sizes
                and recipe["reduction_strategy"] == "spatial"
                else None
            ),
            partial=(
                recipe["reduction_strategy"] == "temporal"
                or tile_sizes.get(analysis.reduction_axis, 1)
                < extents[analysis.reduction_axis]
            ),
        )
        loop_roles = tuple(
            "reduction" if axis == analysis.reduction_axis else "parallel_output"
            for axis in axis_order
        )
        product_primitive = {
            "arith.mulf": "MUL",
            "arith.muli": "MUL",
            "arith.andi": "AND",
            "arith.ori": "OR",
            "arith.xori": "XOR",
            "allo.xnor_popcount": "XNOR_POPCOUNT",
        }[analysis.multiply_operation]
        output_tiles = 1
        for axis in analysis.output_axes:
            tile = tile_sizes.get(axis, 1)
            output_tiles *= (extents[axis] + tile - 1) // tile
        reduction_tile = tile_sizes.get(analysis.reduction_axis, 1)
        reduction_tiles = (
            extents[analysis.reduction_axis] + reduction_tile - 1
        ) // reduction_tile
        binary_primitives = (
            "XOR_16",
            "NOT_16",
            "POPCOUNT_16",
        )
        if recipe["reduction_strategy"] == "spatial":
            vr_batches = output_tiles * reduction_tiles
            vector_compute_calls = vr_batches
            group_reduce_calls = vr_batches
            temporal_steps = reduction_tiles
            product_operations = (
                tuple(
                    PlanOperation(
                        primitive,
                        vector_compute_calls,
                        dtype=analysis.numeric_type,
                        loop_roles=loop_roles,
                    )
                    for primitive in binary_primitives
                )
                if product_primitive == "XNOR_POPCOUNT"
                else (
                    PlanOperation(
                        product_primitive,
                        vector_compute_calls,
                        dtype=analysis.numeric_type,
                        loop_roles=loop_roles,
                    ),
                )
            )
            operations = product_operations + (
                PlanOperation(
                    "GROUP_REDUCE",
                    group_reduce_calls,
                    dtype=analysis.numeric_type,
                    loop_roles=("reduction",),
                ),
            )
        else:
            temporal_steps = extents[analysis.reduction_axis]
            vr_batches = output_tiles * temporal_steps
            vector_compute_calls = vr_batches
            group_reduce_calls = 0
            product_operations = (
                tuple(
                    PlanOperation(
                        primitive,
                        vector_compute_calls,
                        dtype=analysis.numeric_type,
                        loop_roles=loop_roles,
                    )
                    for primitive in binary_primitives
                )
                if product_primitive == "XNOR_POPCOUNT"
                else (
                    PlanOperation(
                        product_primitive,
                        vector_compute_calls,
                        dtype=analysis.numeric_type,
                        loop_roles=loop_roles,
                    ),
                )
            )
            operations = product_operations + (
                PlanOperation(
                    "ADD",
                    vector_compute_calls,
                    dtype=analysis.numeric_type,
                    loop_roles=loop_roles,
                ),
            )
        temporal_trip_count = (
            extents[analysis.reduction_axis]
            if recipe["temporal_axes"]
            else (
                extents[analysis.reduction_axis]
                + tile_sizes[analysis.reduction_axis]
                - 1
            )
            // tile_sizes[analysis.reduction_axis]
        )

        work_counts = {
            axis: (extents[axis] + tile_sizes[axis] - 1) // tile_sizes[axis]
            for axis in analysis.output_axes
        }
        placements = []
        for tile_indices in product(
            *(range(work_counts[axis]) for axis in analysis.output_axes)
        ):
            origin = {
                axis: index * tile_sizes[axis]
                for axis, index in zip(analysis.output_axes, tile_indices)
            }
            iteration_indices = {
                axis: (0 if axis == analysis.reduction_axis else origin[axis])
                for axis in axis_order
            }
            output_coordinate = value_layouts[2].layout.coordinate(**origin)
            placements.append(
                OutputTilePlacement(
                    # Valid logical tiles are a compact execution stream.
                    # The F2 carrier may contain padded outer coordinates;
                    # those are storage capacity, not executable work IDs.
                    work_tile=len(placements),
                    physical_output_batch=output_coordinate["vr_batch"],
                    lane_offset=output_coordinate["vr_lane"],
                    logical_origin=tuple(origin[axis] for axis in analysis.output_axes),
                    logical_shape=tuple(
                        min(tile_sizes[axis], extents[axis] - origin[axis])
                        for axis in analysis.output_axes
                    ),
                )
            )
        placements.sort(key=lambda item: item.work_tile)
        output_batching = OutputBatching(
            analysis.output_axes,
            tuple((axis, extents[axis]) for axis in analysis.output_axes),
            tuple((axis, tile_sizes[axis]) for axis in analysis.output_axes),
            tuple((axis, output_tile_sizes[axis]) for axis in analysis.output_axes),
            analysis.reduction_axis,
            extents[analysis.reduction_axis],
            reduction_tile,
            tuple(placements),
        )
        physical_output_batches = output_batching.physical_output_batches
        if physical_output_batches > value_layouts[2].layout.out_sizes[1]:
            raise IllegalContractionError(
                "output batching exceeds the physical output layout capacity"
            )
        accumulator_block = int(recipe["accumulator_block"])
        if accumulator_block > physical_output_batches:
            continue
        compute_tiles_per_output = output_batching.work_tiles_per_output_batch
        work_steps_per_output = output_batching.work_steps_per_output_batch
        metadata = {
            "analysis": "mlir-access-structure",
            "function": analysis.function,
            "dtype": analysis.numeric_type,
            "numeric_kind": (
                "floating"
                if analysis.numeric_type.startswith(("f", "bf"))
                else "integer"
            ),
            "problem_shape": {
                "M": extents[analysis.output_axes[0]],
                "N": (
                    extents[analysis.output_axes[1]]
                    if len(analysis.output_axes) > 1
                    else 1
                ),
                "K": extents[analysis.reduction_axis],
            },
            "axis_extents": dict(extents),
            "loop_roles": {
                **{axis: "parallel_output" for axis in analysis.output_axes},
                analysis.reduction_axis: "reduction",
            },
            "tile_sizes": {
                **{axis: tile_sizes.get(axis, 1) for axis in axis_order},
            },
            "temporal_trip_count": temporal_trip_count,
            "operation_counts": {
                "scalar_work_items": total_iterations,
                "output_elements": output_elements,
                "output_tiles": physical_output_batches,
                "physical_output_batches": physical_output_batches,
                "work_output_tiles": output_tiles,
                "compute_tiles_per_output": compute_tiles_per_output,
                "reduction_tiles": reduction_tiles,
                "work_steps_per_output": work_steps_per_output,
                "vr_batches": vr_batches,
                "vector_compute_calls": vector_compute_calls,
                "group_reduce_calls": group_reduce_calls,
                "temporal_steps": temporal_steps,
            },
            "scalar_work_items": total_iterations,
            "output_tiles": physical_output_batches,
            "physical_output_batches": physical_output_batches,
            "work_output_tiles": output_tiles,
            "compute_tiles_per_output": compute_tiles_per_output,
            "reduction_tiles": reduction_tiles,
            "work_steps_per_output": work_steps_per_output,
            "vr_batches": vr_batches,
            "vector_compute_calls": vector_compute_calls,
            "group_reduce_calls": group_reduce_calls,
            "temporal_steps": temporal_steps,
            "transfer_facts": {
                "input_values": (analysis.lhs.value, analysis.rhs.value),
                "output_value": analysis.output.value,
                "input_transfer_calls": 2 * vr_batches,
                "output_transfer_calls": physical_output_batches,
                "coalesced": recipe["coalesced"],
                "broadcast_values": tuple(
                    transfer.value for transfer in transfers if transfer.broadcast
                ),
            },
            "accumulator_persistence": {
                "scope": (
                    "work_tile"
                    if compute_tiles_per_output > 1
                    else "physical_output_batch"
                ),
                "reduction_tiles": reduction_tiles,
                "commit": (
                    "scatter_to_physical_output"
                    if compute_tiles_per_output > 1
                    else "egress_after_work_steps"
                ),
            },
            "accumulator_block": accumulator_block,
            **(
                {"tile_decision": recipe["tile_decision"]}
                if "tile_decision" in recipe
                else {}
            ),
            "product_operation": analysis.multiply_operation,
            "packed_word_bits": analysis.packed_word_bits,
            "combine_operation": analysis.combine_operation,
            "accesses": {
                "lhs": {
                    "value": analysis.lhs.value,
                    "indices": analysis.lhs.indices,
                },
                "rhs": {
                    "value": analysis.rhs.value,
                    "indices": analysis.rhs.indices,
                },
                "output": {
                    "value": analysis.output.value,
                    "indices": analysis.output.indices,
                },
            },
        }
        plan = APUV1Plan(
            name=recipe["name"],
            iteration_layout=planned_iteration_layout,
            value_layouts=value_layouts,
            transfers=transfers,
            temporal_strategy=recipe["temporal_strategy"],
            reduction_strategy=reduction_strategy,
            operations=operations,
            metadata=metadata,
            output_batching=output_batching,
            accumulator_block=accumulator_block,
        )
        candidates.append(VectorizationCandidate(recipe["name"], analysis, plan))
    return tuple(candidates)


def build_apu_v1_plan_from_layout(analysis_or_program, layout):
    """Build an :class:`APUV1Plan` directly from an ``mm.``-prefixed LinearLayout
    over ``mm.vr0.lane`` (and ``mm.local``)."""
    if isinstance(analysis_or_program, ContractionAnalysis):
        analysis = _lift_unit_output_axis(analysis_or_program)
    else:
        analysis = _lift_unit_output_axis(
            apu_v1_contraction_analysis(analysis_or_program)
        )
    bases = getattr(layout, "bases", None)
    out_dims = getattr(layout, "out_dims", ())
    if not isinstance(bases, dict) or "mm.vr0.lane" not in bases:
        raise IllegalContractionError(
            "APU v1 vector layout must carry an 'mm.vr0.lane' input basis"
        )
    extents = analysis.axis_extents
    axis_names = tuple(axis.name for axis in analysis.axes if extents[axis.name] > 1)
    dim_map = {f"mm.{name}": name for name in axis_names}
    unknown = [dim for dim in out_dims if dim not in dim_map]
    if unknown:
        raise IllegalContractionError(
            f"APU v1 vector layout has unrecognized output dims {unknown}"
        )
    dim_pos = {
        name: out_dims.index(f"mm.{name}")
        for name in axis_names
        if f"mm.{name}" in out_dims
    }
    counts = {axis.name: 0 for axis in analysis.axes}
    for vec in bases["mm.vr0.lane"]:
        touched = [name for name, pos in dim_pos.items() if int(vec[pos]) != 0]
        if len(touched) != 1:
            raise IllegalContractionError(
                "APU v1 GVML value layouts partition logical axes separately across "
                "VR lanes; cross-axis GF(2) skew is not realizable"
            )
        counts[touched[0]] += 1
    spatial_tiles = {
        axis.name: min(extents[axis.name], 1 << counts[axis.name])
        for axis in analysis.axes
    }
    red_axis = analysis.reduction_axis
    singleton_gemv = (
        len(analysis.output_axes) == 2 and extents[analysis.output_axes[1]] == 1
    )
    if counts[red_axis] == 0:
        recipe = {
            "name": "temporal_constructed_"
            + "x".join(str(spatial_tiles[a]) for a in analysis.output_axes),
            "spatial_axes": analysis.output_axes,
            "spatial_tiles": spatial_tiles,
            "temporal_axes": (red_axis,),
            "temporal_strategy": "svp",
            "reduction_strategy": "temporal",
            "coalesced": True,
            "broadcast": False,
            "accumulator_block": 1,
            "lookup_storage": "l3",
        }
    elif singleton_gemv:
        tile = spatial_tiles[red_axis]
        rows_per_vr = 1 << counts[analysis.output_axes[0]]
        recipe = {
            "name": f"{GEMV_TILE_FAMILY}_k{tile}",
            "spatial_axes": analysis.output_axes + (red_axis,),
            "spatial_tiles": spatial_tiles,
            "temporal_axes": (),
            "temporal_strategy": "none",
            "reduction_strategy": "spatial",
            "coalesced": True,
            "broadcast": False,
            "accumulator_block": 1,
            "lookup_storage": "l3",
            "gemv": True,
            "gemv_tile": (tile, rows_per_vr),
        }
    else:
        suffix = "x".join(
            str(spatial_tiles[a]) for a in (*analysis.output_axes, red_axis)
        )
        recipe = {
            "name": f"spatial_constructed_{suffix}",
            "spatial_axes": analysis.output_axes + (red_axis,),
            "spatial_tiles": spatial_tiles,
            "temporal_axes": (),
            "temporal_strategy": "none",
            "reduction_strategy": "spatial",
            "coalesced": True,
            "broadcast": False,
            "accumulator_block": 1,
            "lookup_storage": "l3",
        }
    built = generate_apu_v1_vectorization_candidates(analysis, recipes=(recipe,))
    if not built:
        raise IllegalContractionError(
            f"constructed layout {spatial_tiles} produced no legal APU v1 plan"
        )
    return built[0]


def generate_apu_v1_plans(analysis_or_program) -> tuple[object, ...]:
    """Return only the immutable :class:`APUV1Plan` values."""

    return tuple(
        candidate.plan
        for candidate in generate_apu_v1_vectorization_candidates(analysis_or_program)
    )


__all__ = [
    "ContractionAnalysisError",
    "NoContractionError",
    "IllegalContractionError",
    "LogicalAxis",
    "ValueAccess",
    "ContractionAnalysis",
    "VectorizationCandidate",
    "apu_v1_contraction_analysis",
    "build_apu_v1_plan_from_layout",
    "contraction_analysis_from_facts",
    "generate_apu_v1_vectorization_candidates",
    "generate_apu_v1_plans",
    "gemv_reduction_tile_domain",
    "GEMV_TILE_FAMILY",
]
