# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correct bounded-integer Phoenix matrix-multiply comparison workload."""

import allo
from allo.ir.types import uint16


M = 256
N = 1024
K = 1024


def matrix_multiply(
    left: uint16[M, K],
    right: uint16[K, N],
    result: uint16[M, N],
):
    for row, column in allo.grid(M, N):
        for depth in allo.reduction(K):
            result[row, column] += left[row, depth] * right[depth, column]


def build():
    return matrix_multiply
