#!/bin/sh
# Run the unpacked artifact, away from the build and source trees.
set -eu
cd "$(dirname "$0")"
dir=$(mktemp -d "$PWD/build/unpacked.XXXXXX")
echo "Checking $dir"
tar xzf ../Tinytorch-sm89-macos-arm64.tar.gz -C "$dir"
cd "$dir/Tinytorch-sm89-macos-arm64"
shasum -a 256 -c SHA256SUMS >../checksums.log
unset PYTHONPATH DYLD_LIBRARY_PATH TINYNV_SOCKET
export PYTHONDONTWRITEBYTECODE=1
./lib/runtime --offline
run_case() {
    log="../$1.log"
    shift
    ./tinycuda "$@" >"$log" 2>&1 || { tail -45 "$log"; exit 1; }
    grep -E '^(PASS|sustained|mm |_[a-z]+_mm |AD103)' "$log" |tail -4
}
run_case vector ./lib/vector
run_case runtime ./lib/runtime
run_case driver ./lib/driver
run_case gemm ./lib/gemm 50
run_case images python3 native/tests/images.py
run_case ops python3 native/tests/torch_ops.py
run_case block python3 native/tests/block.py
run_case torch python3 native/tests/torch_bench.py
echo "Verified $dir"
