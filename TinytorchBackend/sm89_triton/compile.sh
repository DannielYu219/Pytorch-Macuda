#!/bin/sh
# Release builder only. The installed runtime loads cubins directly.
set -eu
cd "$(dirname "$0")"
container run --rm --platform linux/arm64 --cpus 4 --memory 5g \
    --mount type=volume,source=torch-macuda-cu130,target=/venv,readonly \
    --mount "type=bind,source=$PWD,target=/src" \
    docker.io/library/python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 \
    /venv/bin/python -Bu /src/compile_kernels.py
