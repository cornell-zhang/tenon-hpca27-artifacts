# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent flag and matrix checks of full-carrier count construction."""

from fractions import Fraction
from itertools import accumulate, permutations, product

import pytest

from allo.pim.gf2 import GF2Matrix, GF2Subspace
from allo.pim.layout_construction import (
    LayoutConstructionDomainError,
    construct_min_movement_layout,
)
from allo.pim.layout_movement import AccessMode, LayoutAccess
from allo.pim.layout_problem import (
    LocalAxis,
    OwnerAxis,
    OwnerAxisOrigin,
    OwnerHierarchy,
    OwnerLevel,
)
from allo.pim.layout_search import LayoutSearchProblem, NoLegalLayoutError


def _problem(n, levels, kernels, weights, strict=(), fixed=(), active=None):
    hierarchy = OwnerHierarchy(
        tuple(
            OwnerLevel(s, (OwnerAxis(s, 1 << u, OwnerAxisOrigin.MAPPED_UNIT),))
            for s, u in enumerate(levels)
        ),
        (LocalAxis(0, n - sum(levels)),) if n > sum(levels) else (),
    )
    accesses = []
    for j, (basis, prices) in enumerate(zip(kernels, weights)):
        kernel = GF2Subspace(n, basis)
        rows = kernel.nullspace().basis
        accesses.append(
            LayoutAccess(
                str(j),
                GF2Matrix(len(rows), n, rows),
                AccessMode.WRITE_ACCUMULATE if j in strict else AccessMode.READ,
                Fraction(1, 1 << len(rows)),
                prices,
                j not in strict,
            )
        )
    return LayoutSearchProblem(hierarchy, tuple(accesses), fixed, active)


def _span(vectors):
    span = {0}
    for vector in vectors:
        span |= {point ^ vector for point in span}
    return span


def _oracle(problem):
    kernels = [_span(a.kernel.basis) for a in problem.accesses]
    fixed = [_span(space.basis) for space in problem.forced_local]
    strict = set().union(
        *(
            kernel
            for a, kernel in zip(problem.accesses, kernels)
            if a.is_strict_reduction
        )
    )

    def flag_cost(flag):
        result = Fraction(0)
        for s, local in enumerate(flag):
            if not strict <= local or (fixed and not fixed[s] <= local):
                return None
            for a, kernel in zip(problem.accesses, kernels):
                # Test inputs normalize each access's byte footprint to one.
                result += a.cost_per_level[s] * (len(kernel) // len(kernel & local) - 1)
        return result

    def flags():
        dims = problem.hierarchy.local_space_dimensions[1:]
        spaces = [
            [
                _span(subspace.basis)
                for subspace in GF2Subspace.enumerate_subspaces(
                    problem.carrier_bits, d, max_results=2000
                )
            ]
            for d in dims
        ]

        def extend(prefix):
            if len(prefix) == len(dims):
                yield prefix
                return
            for space in spaces[len(prefix)]:
                if not prefix or space <= prefix[-1]:
                    yield from extend((*prefix, space))

        yield from extend(())

    return flag_cost, flags


@pytest.mark.parametrize(
    "n,levels,kernels,weights,strict,fixed,method,alignment",
    [
        (4, (2,), ((1, 2), (4, 8)), ((4,), (4,)), (), (), "gemv", "projective"),
        (
            4,
            (3,),
            ((1,), (2, 4, 8)),
            ((Fraction(1, 10**50),), (Fraction(10**50),)),
            (),
            (),
            "gemv",
            "projective",
        ),
        (
            4,
            (2,),
            ((1, 2), (4, 8)),
            ((Fraction((1 << 101) + 1, 1 << 100),), (Fraction(1, 3),)),
            (),
            (),
            "gemv",
            "projective",
        ),
        (
            6,
            (3,),
            ((1, 2), (4, 8), (16, 32)),
            ((1,), (1,), (1,)),
            (),
            (),
            "marginal",
            "projective",
        ),
        (
            5,
            (1, 2),
            ((1, 2), (4, 8), (16,)),
            ((2, 1), (0, 2), (1, 1)),
            (),
            (),
            "enumeration",
            "projective",
        ),
        (
            5,
            (1, 1, 1),
            ((1, 2), (4, 8), (16,)),
            ((1, 2, 0), (2, 2, 1), (2, 0, 3)),
            (),
            (),
            "enumeration",
            "projective",
        ),
        (
            5,
            (1, 1, 1),
            ((1, 2), (2, 4, 16), (4, 8)),
            ((1, 2, 0), (2, 2, 1), (2, 0, 3)),
            (),
            (),
            "enumeration",
            "projective",
        ),
        (
            4,
            (2,),
            ((1, 2), (4,), (8,)),
            ((0,), (0,), (70,)),
            (),
            (),
            "marginal",
            "projective",
        ),
        (
            4,
            (2,),
            ((1, 2, 4, 8), (), (1, 2)),
            ((2,), (5,), (0,)),
            (),
            (),
            "marginal",
            "projective",
        ),
        (
            4,
            (2, 1),
            ((1, 2), (2, 4), (1, 2)),
            ((1, 1), (1, 0), (3, 1)),
            (),
            (),
            "enumeration",
            "projective",
        ),
        (
            5,
            (1, 1, 1),
            ((3, 4), (3, 8), ()),
            ((3, 1, 0), (1, 5, 2), (0, 0, 1)),
            (0,),
            (),
            "enumeration",
            "adapted",
        ),
        (
            4,
            (1, 1),
            ((1, 2), (4, 8)),
            ((1, 2), (1, 3)),
            (),
            (GF2Subspace(4, (2, 8)), GF2Subspace(4, (8,))),
            "enumeration",
            "projective",
        ),
    ],
)
def test_constructor_matches_independent_flags_and_aligned_permutations(
    n, levels, kernels, weights, strict, fixed, method, alignment
):
    problem = _problem(n, levels, kernels, weights, strict=strict, fixed=fixed)
    result = construct_min_movement_layout(problem)
    assert result.method == method
    assert result.alignment == alignment
    flag_cost, flags = _oracle(problem)
    assert result.cost == min(
        cost for flag in flags() if (cost := flag_cost(flag)) is not None
    )
    assert result.lower_bound == result.cost
    assert result.count_ties_complete

    basis = tuple(vector for group in result.classes for vector in group.vectors)
    offsets = tuple(accumulate(levels))
    intervals = tuple(zip((0, *offsets), (*offsets, n)))
    expected = {}
    for ordered in permutations(basis):
        if flag_cost(tuple(_span(ordered[end:]) for end in offsets)) != result.cost:
            continue
        counts = tuple(
            tuple(
                len(set(ordered[start:end]) & set(group.vectors))
                for start, end in intervals[:-1]
            )
            for group in result.classes
        )
        expected.setdefault(counts, set()).add(ordered)

    assert set(result.count_vectors) == set(expected)
    for family in result.families():
        actual = {
            tuple(layout.apply(1 << bit) for bit in range(n))
            for layout in family.matrices()
        }
        assert len(actual) == family.ordered_layouts
        assert actual == expected[family.counts]
        for matrix in family.matrices(ordered=False):
            assert result.evaluate(matrix).total == result.cost


def test_gemv_reference_examples():
    small = _problem(4, (2,), ((1, 2), (4, 8)), ((4,), (4,)))
    result = construct_min_movement_layout(small)
    assert result.cost == 8
    assert result.count_vectors == (((1,), (1,)),)
    cost, _ = _oracle(small)
    assert cost(({0, 1, 2, 3},)) == cost(({0, 4, 8, 12},)) == 12

    large = _problem(
        22,
        (4, 3),
        (tuple(1 << b for b in range(12)), tuple(1 << b for b in range(12, 22))),
        ((1024, 1024), (4096, 4096)),
    )
    domain = {
        (m, r): 1024 * ((1 << m) + (1 << (m + r)) - 2)
        + 4096 * ((1 << (4 - m)) + (1 << (7 - m - r)) - 2)
        for m, r in product(range(5), range(4))
    }
    assert len(domain) == 20 and min(domain.values()) == 55296
    result = construct_min_movement_layout(large)
    assert result.cost == min(domain.values())
    assert set(result.count_vectors) == {((3, 1), (1, 2)), ((3, 2), (1, 1))}
    for family in result.families():
        result.evaluate(next(family.matrices()))


def test_non_aligned_xor_requires_search_and_can_beat_coordinates():
    problem = _problem(4, (2,), ((1, 2), (4, 8), (5, 10)), ((1,), (1,), (8,)))
    with pytest.raises(LayoutConstructionDomainError, match="no verified basis"):
        construct_min_movement_layout(problem)
    cost, flags = _oracle(problem)
    assert min(cost(flag) for flag in flags()) == 6
    assert min(cost((_span(p[2:]),)) for p in permutations((1, 2, 4, 8))) == 10


def test_mask_infeasibility_and_budget():
    masked = _problem(4, (2,), ((1, 2),), ((1,),), active=(0, 1, 2))
    with pytest.raises(LayoutConstructionDomainError, match="masked"):
        construct_min_movement_layout(masked)
    incompatible_fixed = _problem(
        4, (2,), ((1, 2),), ((1,),), fixed=(GF2Subspace(4, (5,)),)
    )
    with pytest.raises(LayoutConstructionDomainError, match="fixed local directions"):
        construct_min_movement_layout(incompatible_fixed)
    all_local = _problem(4, (1,), ((1, 2, 4, 8),), ((0,),), strict=(0,))
    with pytest.raises(NoLegalLayoutError, match="strict reductions"):
        construct_min_movement_layout(all_local)
    problem = _problem(4, (1, 1), ((1, 2), (4, 8)), ((1, 1), (1, 1)))
    result = construct_min_movement_layout(problem, max_count_states=1)
    assert result.termination.value == "node-budget" and result.states == 1
    assert not result.count_ties_complete
    optimum = construct_min_movement_layout(problem).cost
    assert result.lower_bound <= optimum <= result.cost
    result.evaluate(next(next(result.families()).matrices()))


def test_supplied_basis_is_validated_with_more_than_two_kernels():
    problem = _problem(4, (2,), ((3,), (5,), (8,)), ((1,), (2,), (3,)))
    with pytest.raises(LayoutConstructionDomainError, match="no verified basis"):
        construct_min_movement_layout(problem)
    result = construct_min_movement_layout(problem, aligned_basis=(3, 5, 8, 1))
    assert result.alignment == "supplied"
    cost, flags = _oracle(problem)
    assert result.cost == min(cost(flag) for flag in flags())
    with pytest.raises(ValueError, match="span"):
        construct_min_movement_layout(problem, aligned_basis=(3, 5, 8, 6))
    with pytest.raises(LayoutConstructionDomainError, match="subset"):
        construct_min_movement_layout(problem, aligned_basis=(1, 2, 4, 8))
