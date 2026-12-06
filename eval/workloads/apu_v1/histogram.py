# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correct bounded Phoenix histogram workload for APUv1."""

import allo
from allo.ir.types import uint16


ITEMS = 32768
BINS = 256


def histogram(
    values: uint16[ITEMS],
) -> uint16[BINS]:
    counts: uint16[BINS] = 0
    for bin_index in range(BINS):
        for item in allo.reduction(ITEMS):
            if values[item] == bin_index:
                counts[bin_index] += 1
    return counts


def build():
    phase = allo.APUv1Phase(
        histogram,
        name="phoenix_histogram",
        result_names=("counts",),
        vectorize="required",
    )
    return allo.APUv1Program((phase,), name="phoenix_histogram")
