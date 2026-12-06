<!--- Copyright Allo authors. All Rights Reserved. -->
<!--- SPDX-License-Identifier: Apache-2.0  -->

# Notice for Tenon's Samsung PIMSimulator Integration

This artifact repository does **not** redistribute upstream Samsung PIMSimulator
source files. Instead, `docker/setup_simulators.sh` and
`python -m allo.pim.samsung_simulator build` fetch upstream
<https://github.com/SAITPublic/PIMSimulator> at pinned commit
`3703d1f19c8f027360cc33a3243eb271e3bb6898` during build/setup and apply Tenon's
integration overlay:

| Content | Origin | Terms |
|---|---|---|
| `patches/` | Tenon's five unified-diff patches to upstream files (`src/tests/PIMKernel.h`, `src/tests/PIMKernel.cpp`, `src/tests/PIMCmdGen.h`, `src/tests/PIMCmdGen.cpp`, `src/Burst.h`) | Apply only to an upstream checkout obtained under Samsung's notice |
| `Sconstruct`, `src/pim_driver.cc`, `src/tests/TenonConductor.{h,inc}`, `src/tests/TemporalReduce.inc`, `apply.sh` | Written for Tenon | Apache-2.0 (Allo) |
| `UPSTREAM_MANIFEST.sha256` | SHA-256 checksums of the pinned upstream files | Metadata only |

Upstream Samsung PIMSimulator is governed by Samsung's notice (non-commercial,
personal, or academic research use only; see upstream `LICENSE-PIMSimulator` and
`THIRD_PARTY_LICENSES/PIMSIMULATOR-LICENSE.txt`). The DRAMSim2 components in
upstream carry the BSD 3-Clause license (`LICENSE-DRAMSIM2`).
