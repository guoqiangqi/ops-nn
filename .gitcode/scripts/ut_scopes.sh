#!/bin/bash
# Copyright (c) 2026 dhltat.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Return 200 only when the native matcher selected no applicable UT target.
# Return 0 requires successful tests and, when requested, fresh coverage data.
run_native_ut() {
    local kind="$1"
    shift
    case "$kind" in ophost|opapi|opgraph) ;; *) return 1 ;; esac
    local builtin=false experimental=false line scope ret ran=false
    [[ -d "${WORKSPACE:-}" && "$WORKSPACE" != / ]] || return 1
    local need_cov=false cov_dir="" info
    local -a scopes=() extra=() reports=() merge_args=()
    [[ " $* " == *" --cov "* ]] && need_cov=true
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="${line%$'\r'}"
        line="${line#"${WORKSPACE}/"}"
        line="${line#./}"
        [[ -z "$line" || "$line" == *.md ]] && continue
        if [[ "$line" == experimental/* ]]; then
            experimental=true
        else
            builtin=true
        fi
    done < "${WORKSPACE}/pr_filelist.txt"
    $builtin && scopes+=(builtin)
    $experimental && scopes+=(experimental)
    if $need_cov; then
        cov_dir=$(mktemp -d "${WORKSPACE}/.ut-${kind}-cov.XXXXXX") || return 1
    fi
    for scope in "${scopes[@]}"; do
        extra=()
        [[ "$scope" == experimental ]] && extra+=(--experimental)
        if $need_cov; then
            info="${WORKSPACE}/build/tests/ut/cov_report/cpp_utest/ops.info"
            if [[ -e "$info" || -L "$info" ]]; then
                [[ -f "$info" && ! -L "$info" ]] || return 1
                mv "$info" "${cov_dir}/${scope}.previous.info" || return 1
            fi
        fi
        bash "${WORKSPACE}/build.sh" -u "--${kind}" "$@" "${extra[@]}" \
            "--cann_3rd_lib_path=${CANN_3RD_LIB_PATH:-/home/jenkins/opensource}" \
            -f "${WORKSPACE}/pr_filelist.txt" -j16
        ret=$?
        if [[ "$ret" -eq 200 ]]; then
            echo "[UT] ${kind}/${scope}: no applicable native UT target (200)"
            continue
        fi
        [[ "$ret" -eq 0 ]] || return "$ret"
        ran=true
        if $need_cov; then
            info="${WORKSPACE}/build/tests/ut/cov_report/cpp_utest/ops.info"
            if [[ ! -s "$info" || -L "$info" ]]; then
                echo "[ERROR] ${kind}/${scope}: tests selected but no fresh coverage artifact"
                return 1
            fi
            cp "$info" "${cov_dir}/${scope}.info" || return 1
            reports+=("${cov_dir}/${scope}.info")
        fi
    done
    $ran || return 200
    if $need_cov; then
        local output="${WORKSPACE}/ut_${kind}_scopes.info"
        if [[ "${#reports[@]}" -eq 1 ]]; then
            cp "${reports[0]}" "$output" || return 1
        else
            for info in "${reports[@]}"; do merge_args+=(-a "$info"); done
            lcov "${merge_args[@]}" -o "$output" || return 1
        fi
    fi
    return 0
}
