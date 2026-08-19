#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set -euo pipefail

SOC="910b"
ARCH_INFO=$(uname -m)

HAS_PIGZ=0
command -v pigz >/dev/null 2>&1 && HAS_PIGZ=1

NJOBS=${NJOBS:-$(nproc 2>/dev/null || echo 4)}

log_info() {
    echo "=== $1 ==="
}

log_error() {
    echo "Error: $1" >&2
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [--soc <soc_name>] <packages_dir> <output_dir>

Decompress multiple cann-ops-nn-static tar.gz packages and merge filtered
object files into the base SoC package. Only .o files containing
"kernel_ops_source" or matching the current system architecture
(aarch64/x86_64) are merged from non-base packages.

Options:
  --soc <soc_name>  Specify the SoC name (default: 910b)

Arguments:
  packages_dir  Directory containing *.tar.gz packages
  output_dir    Output directory for merged result

Example:
  $(basename "$0") ./build_out ./merged_output
  $(basename "$0") --soc 910b ./build_out ./merged_output
EOF
    exit 0
}

remove_ascend_lower() {
    local input="$1"
    local lower_input=$(echo "$input" | tr '[:upper:]' '[:lower:]')
    local result=${lower_input#ascend}
    if [[ "$result" == "910_93" ]]; then
        result="A3"
    fi
    echo "$result"
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --soc)
                [[ $# -lt 2 ]] && { log_error "--soc requires a value"; usage; }
                SOC=$(remove_ascend_lower "$2")
                shift 2
                ;;
            -h|--help)
                usage
                ;;
            -*)
                log_error "unknown option '$1'"
                usage
                ;;
            *)
                break
                ;;
        esac
    done

    [[ $# -ne 2 ]] && usage

    PACKAGES_DIR="$1"
    OUTPUT_DIR="$2"

    [[ ! -d "$PACKAGES_DIR" ]] && { log_error "packages_dir '$PACKAGES_DIR' does not exist"; exit 0; }

    PACKAGES_DIR=$(realpath "$PACKAGES_DIR")
    mkdir -p "$OUTPUT_DIR"
    OUTPUT_DIR=$(realpath "$OUTPUT_DIR")
}

extract_packages() {
    TMPDIR="$PACKAGES_DIR/tmp_filtered"
    OBJ_WORKDIR="$TMPDIR/.objects"
    rm -rf "$TMPDIR"
    mkdir -p "$OBJ_WORKDIR"
    trap 'rm -rf "${OBJ_WORKDIR:-}"' EXIT

    log_info "Extracting packages"
    shopt -s nullglob
    PKGS=("$PACKAGES_DIR"/*.tar.gz)
    shopt -u nullglob
    PKG_COUNT=${#PKGS[@]}

    [[ $PKG_COUNT -eq 0 ]] && { log_error "no .tar.gz files found in '$PACKAGES_DIR'"; exit 0; }
    echo "  Total packages: $PKG_COUNT"

    local njobs=$NJOBS
    [[ $njobs -gt $PKG_COUNT ]] && njobs=$PKG_COUNT

    if [[ $HAS_PIGZ -eq 1 ]]; then
        printf '%s\0' "${PKGS[@]}" | xargs -0 -r -n 1 -P "$njobs" -I{} \
            tar -x --use-compress-program=pigz -f {} -C "$TMPDIR"
    else
        printf '%s\0' "${PKGS[@]}" | xargs -0 -r -n 1 -P "$njobs" -I{} \
            tar -xzf {} -C "$TMPDIR"
    fi
    echo "  Extracted $PKG_COUNT packages with $njobs parallel jobs (pigz: $HAS_PIGZ)"
}

merge_packages() {
    log_info "Merging filtered packages"

    shopt -s nullglob
    local -a other_dirs=()
    for dir in "$TMPDIR"/cann-ops-nn-static*/; do
        [[ -d "$dir" ]] && other_dirs+=("$dir")
    done
    shopt -u nullglob

    if [[ ${#other_dirs[@]} -eq 0 ]]; then
        log_error "no cann-ops-nn-static-* directories found after extraction"
        exit 0
    fi

    local base_dir
    base_dir=$(compgen -G "$TMPDIR"/cann-${SOC}-ops-nn-static_*/) || true
    base_dir="${base_dir%/}"
    local base_name=$(basename "$base_dir")

    if [[ ! -d "$base_dir" ]]; then
        log_error "base directory for SOC=$SOC $base_dir $base_name not found"
        exit 0
    fi

    log_info "Base directory: $base_name"

    local njobs=$NJOBS
    [[ $njobs -gt ${#other_dirs[@]} ]] && njobs=${#other_dirs[@]}
    echo "  Extracting object files from ${other_dirs[@]} non-base archives with $njobs jobs"
    export OBJ_WORKDIR ARCH_INFO
    printf '%s\0' "${other_dirs[@]}" | xargs -0 -r -n 1 -P "$njobs" bash -c '
        lib="$1/lib64/libcann_nn_static.a"
        [[ -f "$lib" ]] || exit 0
        workdir="$OBJ_WORKDIR/$(basename "$1")"
        mkdir -p "$workdir"
        ar t "$lib" | grep -E "kernel_op_resource|${ARCH_INFO}" > "$workdir/.matched" || true
        if [[ -s "$workdir/.matched" ]]; then
            xargs -a "$workdir/.matched" -I{} ar p "$lib" {} > "$workdir/{}"
            rm -f "$workdir/.matched"
        else
            rm -rf "$workdir"
        fi
    ' _

    package_result "$base_dir" "$base_name"
}

package_result() {
    local base_dir="$1"
    local base_name="$2"

    shopt -s nullglob
    for workdir in "$OBJ_WORKDIR"/*/; do
        [[ -d "$workdir" ]] || continue
        mv -f "$workdir"/*.o "$base_dir/lib64/" 2>/dev/null || true
    done
    shopt -u nullglob

    pushd "$base_dir/lib64" > /dev/null
    shopt -s nullglob
    local o_files=( *.o )
    shopt -u nullglob
    if [[ ${#o_files[@]} -gt 0 ]]; then
        ar rcs libcann_nn_static.a "${o_files[@]}"
        rm -f "${o_files[@]}"
    else
        ar rcs libcann_nn_static.a
    fi
    popd > /dev/null

    pushd "$TMPDIR" > /dev/null
    if [[ $HAS_PIGZ -eq 1 ]]; then
        tar -c --use-compress-program=pigz -f "${base_name}.tar.gz" "$base_name"
    else
        tar -czf "${base_name}.tar.gz" "$base_name"
    fi
    mv -f "${base_name}.tar.gz" "$OUTPUT_DIR"
    popd > /dev/null

    log_info "Done: filtered merged output in $OUTPUT_DIR"
}

main() {
    parse_args "$@"
    extract_packages
    merge_packages
}

main "$@"
