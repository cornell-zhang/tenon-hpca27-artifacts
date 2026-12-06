# Copyright Allo authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Self-contained HPCA'27 Artifact Evaluation image for Tenon.
# Builds:
#   Stage 1 (llvm-builder): LLVM/MLIR (pinned commit 6b09f739c4d0) + Tenon wheel
#   Stage 2 (sim-builder):  Samsung PIMSimulator, SK hynix AiM, UPMEM uPIMulator + SDK,
#                           and DCC / Ramulator2-AttAcc
#   Stage 3 (runtime):      Lean Ubuntu 24.04 image with Tenon, all 4 simulators,
#                           and AE evaluation/plotting scripts pre-configured.

ARG JOBS=16
ARG LLVM_COMMIT=6b09f739c4d085dc39eb9ff220c786bc3aa8c7fb
ARG GO_VERSION=1.23.6

# =============================================================================
# Stage 1: Build LLVM/MLIR Python bindings and the Tenon (Allo) wheel
# =============================================================================
FROM ubuntu:24.04 AS llvm-builder
ARG JOBS
ARG LLVM_COMMIT
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git curl build-essential g++ cmake ninja-build \
    python3 python3-dev python3-venv python3-pip \
    zlib1g-dev libzstd-dev libxml2-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/build-venv
ENV PATH="/opt/build-venv/bin:${PATH}"
RUN pip install --no-cache-dir --upgrade pip setuptools wheel \
    "nanobind>=2.9,<3.0" pybind11 numpy PyYAML

WORKDIR /src/llvm-project
RUN git init -q \
    && git remote add origin https://github.com/llvm/llvm-project.git \
    && git fetch --depth 1 origin "${LLVM_COMMIT}" \
    && git checkout -q FETCH_HEAD

RUN cmake -G Ninja -S llvm -B build \
    -DLLVM_ENABLE_PROJECTS="clang;mlir;openmp" \
    -DLLVM_BUILD_EXAMPLES=OFF \
    -DLLVM_TARGETS_TO_BUILD="host" \
    -DCMAKE_BUILD_TYPE=Release \
    -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_INSTALL_UTILS=ON \
    -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
    -DPython3_EXECUTABLE=/opt/build-venv/bin/python3 \
    && ninja -C build -j "${JOBS}"

ENV LLVM_BUILD_DIR=/src/llvm-project/build
ENV PATH="${LLVM_BUILD_DIR}/bin:${PATH}"

# Keep minimal LLVM runtime shared libraries needed by Allo's CPU LLVM backend
RUN mkdir -p /opt/llvm-runtime/lib \
    && cp -L "${LLVM_BUILD_DIR}"/lib/libmlir_runner_utils.so* /opt/llvm-runtime/lib/ \
    && cp -L "${LLVM_BUILD_DIR}"/lib/libmlir_c_runner_utils.so* /opt/llvm-runtime/lib/ \
    && cp -L "${LLVM_BUILD_DIR}"/lib/libomp.so* /opt/llvm-runtime/lib/ || true

WORKDIR /src/tenon
COPY tenon/ /src/tenon/
RUN mkdir -p /opt/wheels \
    && NUM_THREADS="${JOBS}" pip wheel --no-deps --no-build-isolation -w /opt/wheels .

# =============================================================================
# Stage 2: Fetch & build all four PIM simulators at pinned commits
# =============================================================================
FROM ubuntu:24.04 AS sim-builder
ARG JOBS
ARG GO_VERSION
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git curl wget rsync patch pkg-config \
    build-essential gcc-12 g++-12 cmake ninja-build make scons \
    python3 python3-pip \
    libedit2 libtinfo6 libxml2 zlib1g \
    && rm -rf /var/lib/apt/lists/*

# Install Go >= 1.21 for uPIMulator
RUN curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" \
    | tar -C /usr/local -xzf -
ENV PATH="/usr/local/go/bin:${PATH}"

WORKDIR /src/ae
COPY tenon/simulators/ /src/ae/tenon/simulators/
COPY tenon/benchmarks/attacc/scripts/build_ramulator_attacc.sh /src/ae/tenon/benchmarks/attacc/scripts/build_ramulator_attacc.sh
COPY docker/setup_simulators.sh /src/ae/docker/setup_simulators.sh

RUN bash /src/ae/docker/setup_simulators.sh /src/ae/tenon /opt/simulators "${JOBS}"

# =============================================================================
# Stage 3: Clean runtime image for HPCA'27 Artifact Evaluation
# =============================================================================
FROM ubuntu:24.04 AS runtime
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git bash patch pkg-config \
    gcc g++ cmake ninja-build make scons \
    python3 python3-dev python3-venv python3-pip \
    libedit2 libtinfo6 libxml2 zlib1g graphviz \
    && rm -rf /var/lib/apt/lists/*

# Create Python 3.12 virtual environment and install Tenon + eval/plotting tools
RUN python3 -m venv /opt/tenon-venv
ENV PATH="/opt/tenon-venv/bin:${PATH}"

COPY --from=llvm-builder /opt/wheels /tmp/wheels
COPY --from=llvm-builder /opt/llvm-runtime /opt/llvm-runtime
COPY tenon/requirements.txt /tmp/requirements.txt

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /tmp/requirements.txt \
       pytest matplotlib scipy \
    && pip install --no-cache-dir --no-deps /tmp/wheels/allo-*.whl \
    && rm -rf /tmp/wheels /tmp/requirements.txt

# Copy prebuilt simulators and UPMEM SDK
COPY --from=sim-builder /opt/simulators /opt/simulators
COPY --from=sim-builder /opt/upmem-sdk /opt/upmem-sdk
COPY --from=sim-builder /root/uPIMulator /root/uPIMulator

# Copy the AE repository (benchmarks, tests, scripts, paper baselines, HW archive)
WORKDIR /workspace/tenon-hpca27-ae
COPY . /workspace/tenon-hpca27-ae/

# Pre-configure all backend discovery environment variables
ENV LLVM_BUILD_DIR=/opt/llvm-runtime
ENV PIMSIMULATOR_ROOT=/opt/simulators/PIMSimulator
ENV AIM_SIMULATOR_ROOT=/opt/simulators/aim_simulator
ENV TENON_AIM_RAMULATOR2=/opt/simulators/aim_simulator/build/ramulator2
ENV UPIMULATOR_ROOT=/root/uPIMulator
ENV UPIMULATOR_BIN=/root/uPIMulator/build/uPIMulator
ENV TENON_UPMEM_SDK_HOME=/opt/upmem-sdk/upmem-2023.1.0-Linux-x86_64
ENV ATTACC_DCC_ROOT=/opt/simulators/DCC/src
ENV ATTACC_RAMULATOR=/opt/simulators/attacc-native/build/ramulator2
ENV ATTACC_RAMULATOR_LIBDIR=/opt/simulators/attacc-native/src

# Expose tenon/benchmarks on sys.path (after site-packages so the installed wheel
# stays authoritative) and link compiled _mlir bindings into the source tree so
# running pytest inside /workspace/tenon-hpca27-ae/tenon also works seamlessly.
RUN python3 -c "import site, pathlib, allo; \
    sp = pathlib.Path(site.getsitepackages()[0]); \
    (sp / 'tenon_ae.pth').write_text('/workspace/tenon-hpca27-ae/tenon\n'); \
    mlir_src = pathlib.Path(allo.__file__).parent / '_mlir'; \
    mlir_dst = pathlib.Path('/workspace/tenon-hpca27-ae/tenon/allo/_mlir'); \
    mlir_dst.unlink(missing_ok=True); \
    mlir_dst.symlink_to(mlir_src)"

RUN chmod +x /workspace/tenon-hpca27-ae/scripts/*.sh \
    /workspace/tenon-hpca27-ae/docker/*.sh || true

CMD ["/bin/bash"]
