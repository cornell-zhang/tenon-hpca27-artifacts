# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact count optimization on a full carrier with aligned reuse kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from heapq import heapify, heappop, heappush
from itertools import combinations, permutations
from math import factorial, prod

from .gf2 import GF2Matrix, GF2Subspace
from .layout_movement import layout_movement_cost, strict_reduction_kernel
from .layout_search import (
    DEFAULT_MAX_SEARCH_NODES,
    LayoutSearchDomainError,
    LayoutSearchProblem,
    LayoutSearchTermination,
    NoLegalLayoutError,
    _count_vectors,
    _matrix_from_columns,
    _multinomial,
)


class LayoutConstructionDomainError(LayoutSearchDomainError):
    """The aligned full-carrier proof does not apply to this input."""


def _spanned_by_subset(space, basis):
    return sum(space.contains(v) for v in basis) == space.rank


def _aligned_basis(dimension, kernels, supplied):
    standard = GF2Subspace.full(dimension).basis
    if supplied is not None:
        basis = tuple(supplied)
        if len(basis) != dimension or GF2Subspace(dimension, basis).rank != dimension:
            raise ValueError("supplied alignment basis must span the carrier")
        kind = "supplied"
    elif all(_spanned_by_subset(kernel, standard) for kernel in kernels):
        basis, kind = standard, "projective"
    else:
        nontrivial = tuple(dict.fromkeys(k for k in kernels if 0 < k.rank < dimension))
        if len(nontrivial) > 2:
            raise LayoutConstructionDomainError(
                "no verified basis for more than two non-coordinate reuse kernels"
            )
        first = nontrivial[0]
        second = nontrivial[-1]
        common = first.intersection(second)
        basis = (
            common.basis
            + common.basis_extension(within=first).basis
            + common.basis_extension(within=second).basis
            + first.sum(second).basis_extension().basis
        )
        kind = "adapted"
    if len(basis) != dimension or GF2Subspace(dimension, basis).rank != dimension:
        raise AssertionError("aligned basis construction must span the carrier")
    if not all(_spanned_by_subset(kernel, basis) for kernel in kernels):
        raise LayoutConstructionDomainError(
            "a reuse kernel is not spanned by a subset of the alignment basis"
        )
    return basis, kind


@dataclass(frozen=True)
class SignatureClass:
    """An ordered group of interchangeable vectors for the count objective."""

    accesses: tuple[int, ...]
    first_owner_level: int
    vectors: tuple[int, ...]


@dataclass(frozen=True)
class MarginalCountTies:
    """Compact one-level count ties at the last selected marginal price."""

    lower: tuple[int, ...]
    upper: tuple[int, ...]
    total: int

    def __iter__(self):
        widths = tuple(hi - lo for lo, hi in zip(self.lower, self.upper))
        suffix = [0] * (len(widths) + 1)
        for i in range(len(widths) - 1, -1, -1):
            suffix[i] = suffix[i + 1] + widths[i]

        def choices(index, remaining):
            if index == len(widths):
                yield ()
                return
            lo = max(0, remaining - suffix[index + 1])
            hi = min(widths[index], remaining)
            for take in range(lo, hi + 1):
                for rest in choices(index + 1, remaining - take):
                    yield ((self.lower[index] + take,),) + rest

        return choices(0, self.total - sum(self.lower))


@dataclass(frozen=True)
class LayoutFamily:
    """Members formed from a single aligned basis and count vector.

    Owner identity choices are separated from ordering so the caller can
    prioritize distinct assignments when its materialization budget is small.
    Local permutations express alternative packing within this basis.
    """

    classes: tuple[SignatureClass, ...]
    counts: tuple[tuple[int, ...], ...]
    level_bits: tuple[int, ...]

    @property
    def owner_assignments(self) -> int:
        return prod(
            _multinomial(len(group.vectors), counts)
            for group, counts in zip(self.classes, self.counts)
        )

    @property
    def ordered_layouts(self) -> int:
        local = sum(len(group.vectors) for group in self.classes) - sum(self.level_bits)
        return (
            self.owner_assignments
            * factorial(local)
            * prod(factorial(bits) for bits in self.level_bits)
        )

    def matrix(self, columns) -> GF2Matrix:
        flat = tuple(v for level in columns for v in level)
        expected = {v for group in self.classes for v in group.vectors}
        if len(flat) != len(expected) or set(flat) != expected:
            raise ValueError("family member must use each aligned basis vector once")
        if tuple(map(len, columns[:-1])) != self.level_bits:
            raise ValueError("family member has incorrect owner dimensions")
        for group, counts in zip(self.classes, self.counts):
            vectors = set(group.vectors)
            if (
                tuple(len(vectors.intersection(level)) for level in columns[:-1])
                != counts
            ):
                raise ValueError("family member disagrees with its count vector")
        return _matrix_from_columns(flat, len(flat))

    def assignments(self):
        """Lazily yield vector selections with a canonical order in each block."""
        levels = len(self.level_bits)

        def distribute(vectors, counts):
            if not counts:
                yield (vectors,)
                return
            for selected in combinations(vectors, counts[0]):
                rest = tuple(v for v in vectors if v not in selected)
                for tail in distribute(rest, counts[1:]):
                    yield (selected,) + tail

        def select(index, blocks):
            if index == len(self.classes):
                yield tuple(tuple(sorted(block)) for block in blocks)
                return
            group = self.classes[index]
            # Higher vectors first for the canonical representative.
            for option in distribute(group.vectors[::-1], self.counts[index]):
                yield from select(
                    index + 1, tuple(a + b for a, b in zip(blocks, option))
                )

        return select(0, ((),) * (levels + 1))

    def matrices(self, *, ordered: bool = True):
        """Lazily realize distinct layouts within the family."""

        def order_blocks(blocks):
            if not blocks:
                yield ()
                return
            for block in permutations(blocks[0]):
                for rest in order_blocks(blocks[1:]):
                    yield (block,) + rest

        for blocks in self.assignments():
            yield self.matrix(blocks)
        if ordered:
            for blocks in self.assignments():
                orderings = order_blocks(blocks)
                next(orderings)  # canonical member already emitted
                for columns in orderings:
                    yield self.matrix(columns)


@dataclass(frozen=True)
class LayoutConstructionResult:
    """Exact objective bound and compact ties, without backend legality claims."""

    method: str
    alignment: str
    classes: tuple[SignatureClass, ...]
    cost: Fraction
    lower_bound: Fraction
    count_vectors: tuple[tuple[tuple[int, ...], ...], ...] | MarginalCountTies
    termination: LayoutSearchTermination
    states: int
    weights: tuple[tuple[Fraction, ...], ...]
    problem: LayoutSearchProblem = field(repr=False)

    @property
    def count_ties_complete(self) -> bool:
        return self.termination is not LayoutSearchTermination.NODE_BUDGET

    @property
    def optimality_proven(self) -> bool:
        return self.count_ties_complete

    def families(self):
        levels = tuple(level.bit_count for level in self.problem.hierarchy.levels)
        for counts in self.count_vectors:
            yield LayoutFamily(self.classes, counts, levels)

    def evaluate(self, matrix):
        """Cross-check a materialized member against the rank objective."""
        matrix.inverse()
        spaces = tuple(
            matrix.image(self.problem.hierarchy.local_coordinate_space_after(s))
            for s in range(len(self.problem.hierarchy.levels))
        )
        if self.problem.forced_local and not all(
            fixed.is_subspace_of(space)
            for fixed, space in zip(self.problem.forced_local, spaces)
        ):
            raise AssertionError("constructed layout violates a fixed local direction")
        measured = layout_movement_cost(
            self.problem.accesses, self.problem.hierarchy, matrix
        )
        if measured.total != self.cost:
            raise AssertionError("constructed layout rank cost differs from count cost")
        return measured


def _floor_log2_ratio(ratio):
    """Exact floor(log2(ratio)), including values close to a power of two."""
    a, b = ratio.numerator, ratio.denominator
    exp = a.bit_length() - b.bit_length()
    below = a < b << exp if exp >= 0 else a << -exp < b
    return exp - below


def _gemv_counts(capacities, weights, owner_bits):
    x, y = weights
    low = max(0, owner_bits - capacities[1])
    high = min(owner_bits, capacities[0])
    # The floor commutes with division by 2 here because owner_bits is integral.
    floor = (owner_bits + _floor_log2_ratio(y / x)) // 2
    neighbors = sorted({max(low, min(high, z)) for z in (floor, floor + 1)})
    return tuple(((z,), (owner_bits - z,)) for z in neighbors)


def _marginal_counts(capacities, weights, owner_bits):
    heap = [(weight, i, 0) for i, weight in enumerate(weights) if capacities[i]]
    heapify(heap)
    price = Fraction(0)
    for _ in range(owner_bits):
        price, index, selected = heappop(heap)
        if selected + 1 < capacities[index]:
            heappush(heap, (price * 2, index, selected + 1))
    # Every marginal below the cutoff is required. Equal-price prefixes can
    # be split across classes, including arbitrarily long zero-price prefixes.
    lower, upper = [], []
    for capacity, weight in zip(capacities, weights):
        lower.append(sum(weight * (1 << i) < price for i in range(capacity)))
        upper.append(sum(weight * (1 << i) <= price for i in range(capacity)))
    return MarginalCountTies(tuple(lower), tuple(upper), owner_bits)


def _feasible_counts(classes, levels):
    remaining = [len(group.vectors) for group in classes]
    counts = [[] for _ in classes]
    for level, need in enumerate(levels):
        for i, group in enumerate(classes):
            use = min(need, remaining[i]) if group.first_owner_level <= level else 0
            counts[i].append(use)
            remaining[i] -= use
            need -= use
        if need:
            raise NoLegalLayoutError(
                f"fixed local directions leave too few bits for owner level {level}"
            )
    return tuple(tuple(group) for group in counts)


def _enumerate_counts(classes, levels, cost_of, budget):
    incumbent = _feasible_counts(classes, levels)
    best = cost_of(incumbent)
    ties = {incumbent: None}
    states = 0
    complete = True
    capacities = [len(group.vectors) for group in classes]
    suffix = [0] * (len(classes) + 1)
    for i in range(len(classes) - 1, -1, -1):
        suffix[i] = suffix[i + 1] + capacities[i]

    def rec(index, remaining, chosen):
        nonlocal states, best, complete
        if index == len(classes):
            if not any(remaining):
                cost = cost_of(chosen)
                if cost < best:
                    best = cost
                    ties.clear()
                if cost == best:
                    ties[chosen] = None
            return
        eligible = tuple(
            bits if level >= classes[index].first_owner_level else 0
            for level, bits in enumerate(remaining)
        )
        if index + 1 == len(classes):
            # The last class must take the full residual demand.
            options = (
                (remaining,)
                if eligible == remaining and sum(remaining) <= capacities[index]
                else ()
            )
        else:
            options = _count_vectors(capacities[index], eligible)
        for counts in options:
            if budget is not None and states >= budget:
                complete = False
                return
            states += 1
            rest = tuple(r - c for r, c in zip(remaining, counts))
            if sum(rest) <= suffix[index + 1]:
                rec(index + 1, rest, chosen + (counts,))
            if not complete:
                return

    rec(0, levels, ())
    return best, tuple(sorted(ties)), states, complete


def construct_min_movement_layout(
    problem: LayoutSearchProblem,
    *,
    aligned_basis: tuple[int, ...] | None = None,
    max_count_states: int | None = DEFAULT_MAX_SEARCH_NODES,
) -> LayoutConstructionResult:
    """Construct the minimum over algebraically legal linear layouts.

    Arbitrary backend constraints are outside the proof. A masked carrier
    or non-aligned fixed local spaces require the maintained search.
    """
    if max_count_states is not None and (
        type(max_count_states) is not int or max_count_states < 1
    ):
        raise ValueError("max_count_states must be a positive integer or None")
    if problem.is_masked:
        raise LayoutConstructionDomainError(
            "masked active carrier requires owner incidence"
        )
    n = problem.carrier_bits
    levels = tuple(level.bit_count for level in problem.hierarchy.levels)
    if not levels:
        raise LayoutConstructionDomainError("no compute owner levels")
    kernels = tuple(access.kernel for access in problem.accesses)
    basis, alignment = _aligned_basis(n, kernels, aligned_basis)
    strict = strict_reduction_kernel(problem.accesses, n)
    if strict.rank > problem.hierarchy.local_bit_count:
        raise NoLegalLayoutError(
            "strict reductions do not fit in innermost local storage"
        )
    fixed = tuple(space.sum(strict) for space in problem.forced_local) or (
        strict,
    ) * len(levels)
    if not all(_spanned_by_subset(space, basis) for space in fixed):
        raise LayoutConstructionDomainError(
            "fixed local directions are not aligned with the verified basis"
        )
    grouped = {}
    for vector in basis:
        signature = tuple(
            j for j, kernel in enumerate(kernels) if kernel.contains(vector)
        )
        first = sum(space.contains(vector) for space in fixed)
        grouped.setdefault((signature, first), []).append(vector)
    classes = tuple(
        SignatureClass(signature, first, tuple(vectors))
        for (signature, first), vectors in grouped.items()
    )
    weights = tuple(
        tuple(
            access.element_bytes * (1 << (n - kernel.rank)) * coeff
            for coeff in access.cost_per_level
        )
        for kernel, access in zip(kernels, problem.accesses)
    )
    access_groups = tuple(
        tuple(i for i, group in enumerate(classes) if j in group.accesses)
        for j in range(len(kernels))
    )

    def cost_of(counts):
        total = Fraction(0)
        for indices, coeffs in zip(access_groups, weights):
            rank = 0
            for s, coeff in enumerate(coeffs):
                rank += sum(counts[i][s] for i in indices)
                total += coeff * ((1 << rank) - 1)
        return total

    complete = True
    if len(levels) == 1:
        signatures = tuple(
            {j for j in group.accesses if kernels[j].rank != n} for group in classes
        )
        disjoint = sum(map(len, signatures)) == len(set().union(*signatures))
    else:
        disjoint = False
    if disjoint:
        caps = tuple(
            len(group.vectors) if group.first_owner_level == 0 else 0
            for group in classes
        )
        owner_bits = levels[0]
        if sum(caps) < owner_bits:
            raise NoLegalLayoutError("fixed local directions exceed local capacity")
        prices = tuple(
            sum((weights[j][0] for j in sig), Fraction()) for sig in signatures
        )
        if len(classes) == 2 and all(prices):
            method = "gemv"
            options = _gemv_counts(caps, prices, owner_bits)
            best = min(map(cost_of, options))
            ties = tuple(counts for counts in options if cost_of(counts) == best)
            states = len(options)
        else:
            method = "marginal"
            ties = _marginal_counts(caps, prices, owner_bits)
            best = cost_of(next(iter(ties)))
            states = owner_bits
    else:
        method = "enumeration"
        best, ties, states, complete = _enumerate_counts(
            classes, levels, cost_of, max_count_states
        )

    lower = best
    if not complete:
        owner_bits = 0
        lower = Fraction(0)
        for s, bits in enumerate(levels):
            owner_bits += bits
            for kernel, per_level in zip(kernels, weights):
                rank = max(0, owner_bits - (n - kernel.rank))
                lower += per_level[s] * ((1 << rank) - 1)
    return LayoutConstructionResult(
        method,
        alignment,
        classes,
        best,
        lower,
        ties,
        (
            LayoutSearchTermination.EXHAUSTED
            if complete
            else LayoutSearchTermination.NODE_BUDGET
        ),
        states,
        weights,
        problem,
    )
