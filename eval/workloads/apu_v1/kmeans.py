# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correct Phoenix ``find_clusters`` assignment workload for APUv1."""

import allo
from allo.ir.types import uint16


POINTS = 32768
DIMS = 24
CLUSTERS = 10


def kmeans_assignment(
    points: uint16[POINTS, DIMS],
    centers: uint16[CLUSTERS, DIMS],
    labels: uint16[POINTS],
):
    for point in range(POINTS):
        best_distance: uint16 = 0
        for dim in range(DIMS):
            delta: uint16 = points[point, dim] - centers[0, dim]
            best_distance += delta * delta

        best_center: uint16 = 0
        for center in range(1, CLUSTERS):
            distance: uint16 = 0
            for dim in range(DIMS):
                delta: uint16 = points[point, dim] - centers[center, dim]
                distance += delta * delta
            if distance < best_distance:
                best_distance = distance
                best_center = center
        labels[point] = best_center


def build():
    phase = allo.APUv1Phase(
        kmeans_assignment,
        name="phoenix_kmeans_assignment",
        vectorize="required",
        argument_bounds={"points": (0, 31), "centers": (0, 31)},
    )
    return allo.APUv1Program((phase,), name="phoenix_kmeans_assignment")
