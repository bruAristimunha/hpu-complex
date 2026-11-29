#!/bin/bash
# Run inside the Gaudi pod (needs habanalabs-tools: tpc-clang).
set -euo pipefail
cd "$(dirname "$0")"
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
echo "Built build/libfft_tpc_perf_lib.so and build/libhpu_complex_modulus.so"
echo "GC_KERNEL_PATH=$PWD/build/libhpu_complex_modulus.so:$PWD/build/libfft_tpc_perf_lib.so:/usr/lib/habanalabs/libtpc_kernels.so"
