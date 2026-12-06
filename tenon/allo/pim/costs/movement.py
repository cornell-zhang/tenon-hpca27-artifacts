# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-level byte movement coefficients for the maintained PIM cost models.

Default cost specifications (``samsung_cost``, ``aim_cost``, ``upmem_cost``,
``attacc_cost``, ``apu_v1_cost``, ``apu_g2_cost``) keep ``movement_costs``
empty so the layout-construction stage optimizes uniform extra-owner byte
incidence (``movement_weights == "uniform"``, 1 objective unit = 1 extra
owner byte replicated or reduced across that level) before the cycle rules
price each realized candidate's full execution graph.

Callers that want stage-1 layout construction weighted by per-level transfer
rates bind :data:`CALIBRATED_MOVEMENT_COSTS` via
:func:`with_calibrated_movement_costs` (or ``CostSpec.with_movement_costs``).
Every coefficient below states its unit and calibration source; no partial
level coverage is permitted (:func:`allo.spmw_layout_problem._cost_per_level`).
"""

from __future__ import annotations

from fractions import Fraction
from types import MappingProxyType

#: Documented per-byte transfer coefficients (cycles or device ticks per extra
#: owner byte) for every modeled compute level of the six maintained targets.
CALIBRATED_MOVEMENT_COSTS = MappingProxyType(
    {
        # Samsung HBM-PIM (allo/pim/costs/samsung.py): HOST_BURST_CYCLES = 1
        # memory-clock cycle per 32-byte burst across pseudo-channels and PIM
        # blocks (1/32 cycle/byte at both hierarchy levels).
        "samsung_hbm_pim": MappingProxyType(
            {
                "pseudo_channel": Fraction(1, 32),
                "pim": Fraction(1, 32),
            }
        ),
        # SK hynix GDDR6-AiM (allo/pim/costs/aim.py): N_CCD = 2 GDDR6 cycles
        # (1 ns/cycle at rate=2000) per 256-bit (32-byte) burst = 1/16 cycle/byte.
        "aim": MappingProxyType(
            {
                "channel": Fraction(1, 16),
                "bank_group": Fraction(1, 16),
                "bank": Fraction(1, 16),
            }
        ),
        # UPMEM DPU rank (allo/pim/costs/upmem.py): rank scatter/broadcast runs
        # at HOST_WRITE_BYTES_PER_CYCLE = 3 bytes/cycle across DPUs (1/3 DPU
        # cycle/byte); WRAM/MRAM tasklet DMA uses 8-byte minimum transfers
        # (1/8 transfer/byte).
        "upmem": MappingProxyType(
            {
                "dpu": Fraction(1, 3),
                "tasklet": Fraction(1, 8),
            }
        ),
        # AttAcc HBM3-PIM (allo/pim/costs/attacc.py): pseudo-channel bus burst
        # nBL = 2 cycles per 32-byte column = 1/16 HBM3 cycle/byte across
        # channels; bank-group WRGB/MVSB spacing nCCDL = 4 cycles per 32-byte
        # vector = 1/8 HBM3 cycle/byte across PIM units.
        "attacc": MappingProxyType(
            {
                "channel": Fraction(1, 16),
                "pim": Fraction(1, 8),
            }
        ),
        # Gemini-I / APU-v1 (allo/pim/costs/apu_v1.py): DMA_L4_TO_L1_CRUN =
        # 22,731 CRUN per 64 KiB 32K-lane FP16 vector across APUCs;
        # GVML_LOAD_CRUN = 77 CRUN per 64 KiB across VR lanes.
        "apu_v1": MappingProxyType(
            {
                "apuc": Fraction(22731, 65536),
                "vr0.lane": Fraction(77, 65536),
            }
        ),
        # Gemini-II / APU-v2 (allo/pim/costs/apu_g2.py): COPY_L1_TO_MMB
        # attributed pipeline ticks (29 ticks) per 4 x 64K-bit (32 KiB) carrier
        # transfer across the 16 mapped L1 4K-column PE groups.
        "apu_v2": MappingProxyType(
            {
                "pe": Fraction(29, 32768),
            }
        ),
    }
)


def with_calibrated_movement_costs(cost_spec, *, name=None):
    """Attach the target's calibrated per-byte movement coefficients."""
    target_name = getattr(cost_spec, "target_name", None)
    if target_name not in CALIBRATED_MOVEMENT_COSTS:
        raise KeyError(
            f"no calibrated movement coefficients declared for target {target_name!r}"
        )
    return cost_spec.with_movement_costs(
        CALIBRATED_MOVEMENT_COSTS[target_name],
        name=name or f"{cost_spec.name}_calibrated_movement",
    )


__all__ = [
    "CALIBRATED_MOVEMENT_COSTS",
    "with_calibrated_movement_costs",
]
