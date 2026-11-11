#!/usr/bin/env bash
set -euo pipefail

: "${1:?Usage: bash build.sh /path/to/cann [output-file]}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cann="$(cd "$1" && pwd)"
out="${2:-$here/build/matmul_v3_bench}"
sdk="$cann"
if [[ -f "$cann/aarch64-linux/include/acl/acl.h" ]]; then
    sdk="$cann/aarch64-linux"
fi
test -f "$sdk/include/acl/acl.h"
mkdir -p "$(dirname "$out")"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra \
    -I"$sdk/include" "$here/matmul_v3_bench.cpp" \
    -L"$sdk/lib64" -Wl,-rpath,"$sdk/lib64" \
    -Wl,-rpath-link,"${ASCEND_DRIVER_LIB:-/usr/local/Ascend/driver/lib64/driver}" \
    -lascendcl -lacl_op_compiler -o "$out"
printf 'Built %s\n' "$out"
