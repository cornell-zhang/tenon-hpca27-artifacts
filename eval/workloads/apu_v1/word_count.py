# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correct fixed-width Phoenix word-frequency workload for APUv1."""

import allo
from allo.ir.types import uint16


TOKENS = 32768
QUERIES = 128
CHUNKS = 3


def word_count(
    tokens: uint16[CHUNKS, TOKENS],
    queries: uint16[CHUNKS, QUERIES],
) -> uint16[QUERIES]:
    counts: uint16[QUERIES] = 0
    for query in range(QUERIES):
        for token in allo.reduction(TOKENS):
            if tokens[0, token] == queries[0, query]:
                if tokens[1, token] == queries[1, query]:
                    if tokens[2, token] == queries[2, query]:
                        counts[query] += 1
    return counts


def build():
    phase = allo.APUv1Phase(
        word_count,
        name="phoenix_word_count",
        result_names=("counts",),
        vectorize="required",
    )
    return allo.APUv1Program((phase,), name="phoenix_word_count")
