..  Copyright Allo authors. All Rights Reserved.
    SPDX-License-Identifier: Apache-2.0

..  Licensed to the Apache Software Foundation (ASF) under one
    or more contributor license agreements.  See the NOTICE file
    distributed with this work for additional information
    regarding copyright ownership.  The ASF licenses this file
    to you under the Apache License, Version 2.0 (the
    "License"); you may not use this file except in compliance
    with the License.  You may obtain a copy of the License at

..    http://www.apache.org/licenses/LICENSE-2.0

..  Unless required by applicable law or agreed to in writing,
    software distributed under the License is distributed on an
    "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
    KIND, either express or implied.  See the License for the
    specific language governing permissions and limitations
    under the License.

.. _setup:

############
Installation
############

To install and use Allo, we need to first install the latest `LLVM project <https://github.com/cornell-zhang/allo/tree/main/externals>`_. You can choose to use our provided docker or build from source.


Install from Docker
-------------------

To simplify the installation process, we provide a docker image that has already installed the latest LLVM project. Please pull the image from Docker Hub as described below. The LLVM is installed under the :code:`/root/llvm-project` folder in the docker image.

.. code-block:: console

  $ docker pull chhzh123/allo:latest
  $ docker run --rm -it chhzh123/allo:latest
  (docker) $ git clone https://github.com/cornell-zhang/allo.git && cd allo
  (docker) $ python3 -m pip install -v -e .


.. _install-from-source:

Install from Source
-------------------

Please follow the instructions below to build the LLVM project from source. You can also refer to the `official guide <https://mlir.llvm.org/getting_started/>`_ for more details. As the LLVM/MLIR API changes a lot, if you are using a different LLVM version, the Allo package may not work properly. The LLVM version we used can be found in the `externals <https://github.com/cornell-zhang/allo/tree/main/externals>`_ folder.

.. note::

   The current source-installation dependencies target CPython 3.12 on Linux
   x86-64. Use the Docker installation above on other platforms.

Create and activate the Python environment before configuring LLVM. This makes
LLVM and Allo use the same Python interpreter. Keep the repository root in
``ALLO_ROOT`` because the LLVM build takes place several directories below it.

.. code-block:: bash

    git clone --recursive https://github.com/cornell-zhang/allo.git
    cd allo
    export ALLO_ROOT="$(pwd)"

    # Python 3.12 is required by the current dependency set
    conda create -n allo python=3.12
    conda activate allo

    python3 -m pip install --upgrade pip
    python3 -m pip install cmake ninja "nanobind>=2.9,<3.0"

    # Check the tools that will be used for the build
    python3 --version
    cmake --version
    ninja --version
    cc --version
    c++ --version
    python3 -m pip show nanobind

    cd "$ALLO_ROOT/externals/llvm-project"
    mkdir -p build && cd build
    cmake -G Ninja ../llvm \
        -DLLVM_ENABLE_PROJECTS="clang;mlir;openmp" \
        -DLLVM_BUILD_EXAMPLES=ON \
        -DLLVM_TARGETS_TO_BUILD="host" \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLVM_ENABLE_ASSERTIONS=ON \
        -DLLVM_INSTALL_UTILS=ON \
        -DMLIR_ENABLE_BINDINGS_PYTHON=ON \
        -DPython3_EXECUTABLE="$(command -v python3)"
    ninja

    # Export and verify the completed LLVM/MLIR build
    export LLVM_BUILD_DIR="$(pwd)"
    export PATH="$LLVM_BUILD_DIR/bin:$PATH"
    test -x "$LLVM_BUILD_DIR/bin/llvm-config"
    test -f "$LLVM_BUILD_DIR/lib/cmake/mlir/MLIRConfig.cmake"
    "$LLVM_BUILD_DIR/bin/llvm-config" --version

You can now install Allo by running the following commands.

.. code-block:: bash

    cd "$ALLO_ROOT"
    python3 -m pip install -v -e .


Testing
-------

To make sure the installation is successful, you can run the following command to test the Allo package.

.. code-block:: console

  $ python3 -m pytest tests/


Troubleshooting
---------------

For source-build prerequisites, diagnostic commands, and common installation
failures, see :doc:`troubleshooting`.

.. toctree::
   :maxdepth: 1
   :hidden:

   troubleshooting
