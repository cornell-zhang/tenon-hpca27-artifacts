#!/usr/bin/env bash
# Build the HPCA'27 Artifact Evaluation Docker image for Tenon.
# Usage:
#   bash docker/build.sh [IMAGE_TAG] [JOBS]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
IMAGE_TAG="${1:-tenon-hpca27-ae:latest}"
JOBS="${2:-$(nproc)}"

echo "Building ${IMAGE_TAG} (JOBS=${JOBS}) from ${AE_ROOT}..."
docker build \
  -f "${AE_ROOT}/docker/Dockerfile" \
  --build-arg "JOBS=${JOBS}" \
  -t "${IMAGE_TAG}" \
  "${AE_ROOT}"

echo "Built ${IMAGE_TAG}. Run interactively with:"
echo "  docker run --rm -it ${IMAGE_TAG}"
