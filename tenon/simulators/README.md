<!--- Copyright Allo authors. All Rights Reserved. -->
<!--- SPDX-License-Identifier: Apache-2.0  -->

# Simulator recipes for the Tenon PIM backends

This directory holds the Tenon-side integration overlays and build recipes that
turn pinned upstream simulator checkouts into the simulators Tenon's backends
run. Upstream simulator sources, vendor SDKs, and Docker images are **not**
bundled in this repository; they are fetched at build time (e.g., via
`docker/setup_simulators.sh` or `python -m allo.pim.samsung_simulator build`).
See `PIMSimulator/NOTICE.md` and `THIRD_PARTY_NOTICES.md` for third-party terms.

| Directory | Upstream (pinned commit) | Contents | Build notes |
|---|---|---|---|
| `aim_simulator/` | arkhadem/aim_simulator `0f28a07` (MIT) | `Dockerfile`, `README.md` | Clones upstream at build time |
| `uPIMulator/` | VIA-Research/uPIMulator `870d916` (MIT) | `tenon-upimulator.patch`, `apply.sh`, `Dockerfile`, `README.md` | Clones upstream + UPMEM DPU SDK 2023.1.0 at build time |
| `PIMSimulator/` | SAITPublic/PIMSimulator `3703d1f` (Samsung notice; DRAMSim2 parts BSD) | `UPSTREAM_MANIFEST.sha256`, `patches/`, `Sconstruct`, `src/pim_driver.cc`, `src/tests/TenonConductor.{h,inc}`, `src/tests/TemporalReduce.inc`, `apply.sh`, `README.md`, `NOTICE.md` | Upstream sources are fetched at build time via `python -m allo.pim.samsung_simulator build` or `docker/setup_simulators.sh` |

`ALLO` below and in each README is the root of your `tenon/` directory.
