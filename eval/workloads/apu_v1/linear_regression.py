# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded Phoenix linear-regression sufficient-statistics workload."""

import allo
from allo.ir.types import uint16


BATCHES = 8
POINTS_PER_BATCH = 4096
STATS = 5


def linear_regression_statistics(
    x: uint16[BATCHES, POINTS_PER_BATCH],
    y: uint16[BATCHES, POINTS_PER_BATCH],
) -> uint16[BATCHES, STATS]:
    stats: uint16[BATCHES, STATS] = 0
    for batch in range(BATCHES):
        for point in allo.reduction(POINTS_PER_BATCH):
            stats[batch, 0] += x[batch, point]
            stats[batch, 1] += y[batch, point]
            stats[batch, 2] += x[batch, point] * x[batch, point]
            stats[batch, 3] += y[batch, point] * y[batch, point]
            stats[batch, 4] += x[batch, point] * y[batch, point]
    return stats


def build():
    phase = allo.APUv1Phase(
        linear_regression_statistics,
        name="phoenix_linear_regression_statistics",
        result_names=("stats",),
        vectorize="required",
    )
    return allo.APUv1Program((phase,), name="phoenix_linear_regression_statistics")
