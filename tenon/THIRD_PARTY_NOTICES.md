<!--- Copyright Allo authors. All Rights Reserved. -->
<!--- SPDX-License-Identifier: Apache-2.0  -->

# Third-party notices

Allo (this package) is licensed under the Apache License 2.0 (`LICENSE`).
The distributions also carry or reference the third-party components below;
their license and notice texts are reproduced verbatim under
`THIRD_PARTY_LICENSES/` and are installed with the wheel under
`allo-<version>.dist-info/licenses/`.  Upstream notices inside individual
files are retained as found.

## Components and texts

| Component | What is shipped | Where | License | Text |
|---|---|---|---|---|
| LLVM / MLIR (`llvm-project`, the `main` branch the bindings were built from; the shared library is versioned `22.0git`) | the MLIR Python bindings (`ir.py`, `passmanager.py`, `execution_engine.py`, `rewrite.py`, `dialects/`, `extras/`, `runtime/`, the TableGen-generated `_*_gen.py` modules), the C API headers under `include/`, the aggregate C API library `libAlloMLIRAggregateCAPI.so` and the `_mlir*.so` extension modules; LLVM's own Support code these contain (the Itanium and Microsoft demanglers, SipHash, SHA-1 as adapted by LLVM) is under this license | the wheel, `allo/_mlir/` (copied by `setup.py`'s `build_ext` from the CMake build; not in the sdist, which rebuilds them) | Apache License 2.0 with LLVM Exceptions | `THIRD_PARTY_LICENSES/LLVM-LICENSE.TXT` |
| LLVM / MLIR dialect scaffolding retained in Allo's own dialect sources | `mlir/lib/Dialect/AlloOps.cpp` and `mlir/lib/Dialect/AlloDialect.cpp` keep the LLVM file header under which they were derived (the other `mlir/` sources are Allo's, Apache-2.0) | the sdist, `mlir/` | Apache License 2.0 with LLVM Exceptions | `THIRD_PARTY_LICENSES/LLVM-LICENSE.TXT` |
| xxHash (Yann Collet), as `llvm::xxHash64` / `xxh3_64bits` in LLVM Support | compiled into `libAlloMLIRAggregateCAPI.so` (symbols `llvm::xxHash64`, `llvm::xxh3_64bits`) | the wheel | BSD 2-Clause | `THIRD_PARTY_LICENSES/XXHASH-LICENSE.txt` (the notice at the head of `llvm/lib/Support/xxhash.cpp`) |
| Unicode, Inc. UTF conversion code, as `llvm::ConvertUTF*` in LLVM Support | compiled into `libAlloMLIRAggregateCAPI.so` (symbols `llvm::ConvertUTF8toUTF16`, `llvm::ConvertUTF16toUTF8`, ...) | the wheel | Unicode copyright and permission notice | `THIRD_PARTY_LICENSES/CONVERTUTF-UNICODE-NOTICE.txt` (the notice at the head of `llvm/lib/Support/ConvertUTF.cpp`) |
| Henry Spencer's regex library, as `llvm_regcomp` / `llvm_regexec` / `llvm_regfree` in LLVM Support | compiled into `libAlloMLIRAggregateCAPI.so` | the wheel | Henry Spencer's license (`llvm/lib/Support/COPYRIGHT.regex`) | `THIRD_PARTY_LICENSES/LLVM-REGEX-COPYRIGHT.txt` |
| BLAKE3 (the BLAKE3 team), as `llvm::BLAKE3` / `llvm_blake3_*` in LLVM Support | compiled into `libAlloMLIRAggregateCAPI.so` | the wheel | CC0 1.0, or alternatively Apache License 2.0 (`llvm/lib/Support/BLAKE3/LICENSE`) | `THIRD_PARTY_LICENSES/BLAKE3-LICENSE.txt` |
| MD5 (Alexander Peslyak, "Solar Designer"), as `llvm::MD5` in LLVM Support | compiled into `libAlloMLIRAggregateCAPI.so` | the wheel | public domain, with the fallback terms in the notice | `THIRD_PARTY_LICENSES/MD5-NOTICE.txt` (the notice at the head of `llvm/lib/Support/MD5.cpp`) |
| nanobind (Wenzel Jakob) | statically embedded in every `allo/_mlir/_mlir_libs/_*.so` extension module (`nanobind::` symbols). Supports nanobind 2.9–2.x (e.g., 2.10.2 / 2.13.0 depending on the LLVM and Python build environments) | the wheel | BSD 3-Clause | `THIRD_PARTY_LICENSES/NANOBIND-LICENSE.txt` |
| robin-map (Thibaut Goetghebuer-Planchon), nanobind's `ext/robin_map` dependency | template instantiations compiled into every `allo/_mlir/_mlir_libs/_*.so` extension module (`tsl::detail_robin_hash::` symbols) | the wheel | MIT | `THIRD_PARTY_LICENSES/ROBIN-MAP-LICENSE.txt` (the notice at the head of `tsl/robin_map.h`) |
| uPIMulator (VIA-Research, commit `870d916334e9ff0b190f555f951a9ec3c4257781`) | Tenon's integration patch `simulators/uPIMulator/tenon-upimulator.patch` and build scripts (upstream sources are fetched at build time, not bundled) | the sdist, `simulators/uPIMulator/` | MIT | `THIRD_PARTY_LICENSES/UPIMULATOR-LICENSE.txt` |
| UPMEM DPU runtime (`dpu-rt`, "Copyright 2020 UPMEM", BSD-style), as bundled by upstream uPIMulator under `golang/uPIMulator/sdk/` | the hunks of `tenon-upimulator.patch` modifying `sdk/stdlib/stdio.c`, `sdk/syslib/dpuruntime.h`, `sdk/` CMake files, and adding `sdk/misc/stdoutBufferState.c` | the sdist, `simulators/uPIMulator/` | BSD 3-Clause (UPMEM's `dpu-rt/LICENSE`) | `THIRD_PARTY_LICENSES/UPMEM-DPU-RT-LICENSE.txt` |
| Samsung PIMSimulator (SAITPublic, commit `3703d1f19c8f027360cc33a3243eb271e3bb6898`) | **Upstream sources are NOT shipped.** Only Tenon's integration overlay (`patches/`, `Sconstruct`, `src/pim_driver.cc`, `src/tests/TenonConductor.{h,inc}`, `src/tests/TemporalReduce.inc`, `apply.sh`, `UPSTREAM_MANIFEST.sha256`, `NOTICE.md`) is shipped; upstream sources are fetched from `SAITPublic/PIMSimulator` at build time under Samsung's notice (`simulators/PIMSimulator/NOTICE.md`) | the sdist, `simulators/PIMSimulator/`; the wheel, `allo/pim/simulators/PIMSimulator/` (overlay only) | Samsung Electronics notice: non-commercial / personal / academic research use only (upstream `LICENSE-PIMSimulator`, reference copy retained) | `THIRD_PARTY_LICENSES/PIMSIMULATOR-LICENSE.txt` |
| DRAMSim2 (Elliott Cooper-Balis, Paul Rosenfeld, Bruce Jacob, University of Maryland) | **Upstream sources are NOT shipped.** Upstream PIMSimulator builds on DRAMSim2 when fetched at build time | fetched with upstream PIMSimulator at build time | BSD 3-Clause (upstream `LICENSE-DRAMSIM2`, reference copy retained) | `THIRD_PARTY_LICENSES/DRAMSIM2-LICENSE.txt` |

## Not shipped, by design

* Upstream Samsung PIMSimulator sources (`SAITPublic/PIMSimulator`) and its
  `data/` / `dump/` inputs: fetched at build time by `docker/setup_simulators.sh`
  or `python -m allo.pim.samsung_simulator build`, never redistributed here.
* Upstream SK hynix AiM simulator (`arkhadem/aim_simulator`), UPMEM
  `uPIMulator` (`VIA-Research/uPIMulator`), UPMEM DPU SDK 2023.1.0, and
  AttAcc / DCC (`SPIN-Research-Group/DCC`): fetched at build time, never
  redistributed here.
* GSI Gemini-I SDK files (`example-gvml`, GVML/GAL/GDL headers and libraries)
  and GSI Gemini-II SDK files, libraries, headers, and binaries: never copied
  into or redistributed with this repository.
* The system libraries the aggregate library links dynamically (`libz`,
  `libzstd`, the C and C++ runtimes) are not bundled; they come from the
  host.

## Checksums of the bundled texts (sha256)

* `THIRD_PARTY_LICENSES/BLAKE3-LICENSE.txt`: `6a94bedb8b707ed97f6e310d0d015ab14e0683ffa0a612b02958581b9cc9fc0e`
* `THIRD_PARTY_LICENSES/CONVERTUTF-UNICODE-NOTICE.txt`: `34f4f9bd10889e31554b8d07edccc41a9d26b6b138da9024020eee6ea6989029`
* `THIRD_PARTY_LICENSES/DRAMSIM2-LICENSE.txt`: `162a7a7ee155774e44235c670daf235cb0cda8c0171da4fc276fe89993cfd421`
* `THIRD_PARTY_LICENSES/LLVM-LICENSE.TXT`: `8d85c1057d742e597985c7d4e6320b015a9139385cff4cbae06ffc0ebe89afee`
* `THIRD_PARTY_LICENSES/LLVM-REGEX-COPYRIGHT.txt`: `0424e57d4303164dc59a8509c20dae0518b853692e5c2b0e98b11816fdbc97c7`
* `THIRD_PARTY_LICENSES/MD5-NOTICE.txt`: `b95327f2bd0adacaed56b02916fc90a9be2ca2ab2324332c6f1217414d5383cb`
* `THIRD_PARTY_LICENSES/NANOBIND-LICENSE.txt`: `f305091a4e57805870b217a28ea4b1f16610eece8457d2370f822a9696b75836`
* `THIRD_PARTY_LICENSES/PIMSIMULATOR-LICENSE.txt`: `357574fbfdc45b7f944619617bc8a00ef690276d6ded0702def3feb9bc772871`
* `THIRD_PARTY_LICENSES/ROBIN-MAP-LICENSE.txt`: `ecbbd4f8369e99a884dc41bf6b3f79a2c1efdadcd2a5ecc03947c09c78759bd1`
* `THIRD_PARTY_LICENSES/UPIMULATOR-LICENSE.txt`: `73de95273ba877b7c8b1037d8c478179fd58ff97169da6683bc10d88b79fd16d`
* `THIRD_PARTY_LICENSES/UPMEM-DPU-RT-LICENSE.txt`: `8f49c23ec6464b86586dde2e0dc2694494d20ff28a45f7337e756b2eda0b498f`
* `THIRD_PARTY_LICENSES/XXHASH-LICENSE.txt`: `99c01ca52b22f5716cb82abf6be14ede0c0dfcdfdcb25f2e138794ea42b761b6`
