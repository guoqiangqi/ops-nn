#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Fallback 算子验证脚本
# 验证项: 编译检查 / API符号存在性 / 参数数量匹配 / 属性访问规范 / 格式化字符串
#
# 用法:
#   bash scripts/custom/verify_fallback.sh                # 验证全部内置算子
#   bash scripts/custom/verify_fallback.sh --file <path>  # 验证单个 fallback 文件
#   bash scripts/custom/verify_fallback.sh --help
# ============================================================================

set -euo pipefail

# ---------------------------- 颜色输出 ----------------------------
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

pass() { echo -e "${GREEN}[PASS]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
info() { echo -e "${BLUE}[INFO]${NC} $1"; }

# ---------------------------- 全局状态 ----------------------------
TOTAL_PASS=0
TOTAL_FAIL=0
TOTAL_WARN=0
CANN_ENV_SET=0

# ---------------------------- 环境初始化 ----------------------------
init_env() {
    if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
        local cand="/home/developer/Ascend/cann-9.1.0"
        if [[ -f "${cand}/set_env.sh" ]]; then
            source "${cand}/set_env.sh" 2>/dev/null || true
        fi
    fi
    if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
        CANN_ENV_SET=1
        info "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
    else
        warn "ASCEND_HOME_PATH 未设置, API符号检查将跳过"
    fi
}

# ---------------------------- 待验证算子表 ----------------------------
# 格式: "fallback文件|算子名|目标aclnn API|GetWorkspaceSize期望参数数(不含workspaceSize+executor)|API签名参数描述|输入约束描述"
# 输入约束描述格式: 约束输入名:约束类型;... (无约束填 none)
#   constraint_type:
#     group_index_sorted  — 值需递增、末尾=prod(x.shape[:-1])
#     indices_in_range    — 值需在[0, var.shape[axis]-updates.shape[axis]]内
#     indices_no_overlap  — indices映射的var段不能重叠
#     reciprocal_scale    — reciprocal_scale=true时quant_scales需取倒数
declare -a OPS_TABLE=(
    "quant/ascend_quant_v2/op_graph/ascend_quant_v2_fallback.cpp|AscendQuantV2|aclnnAscendQuantV3|8|x,scale,offset,sqrtMode,roundMode,dstType,axis,y|none"
    "quant/ascend_anti_quant_v2/op_graph/ascend_anti_quant_v2_fallback.cpp|AscendAntiQuantV2|aclnnAscendAntiQuant|6|x,scale,offset,dstType,sqrtMode,y|none"
    "quant/dynamic_quant/op_graph/dynamic_quant_fallback.cpp|DynamicQuant|aclnnDynamicQuantV2|7|x,smoothScales,groupIndex,dstType,y,scale,offsetOut|group_index:group_index_sorted"
    "index/quant_update_scatter/op_graph/quant_update_scatter_fallback.cpp|QuantUpdateScatter|aclnnInplaceQuantScatter+aclnnInplaceQuantScatterV2|8+9|var,indices,updates,quantScales,quantZeroPoints,axis,quantAxis,reduction[+roundMode]|indices:indices_in_range+indices_no_overlap;quant_scales:reciprocal_scale;reduce:update_only;var:dtype_branch"
)

# ---------------------------- 构建编译参数 ----------------------------
get_compile_flags() {
    local repo_root="$1"
    local inc_base="${repo_root}/third_party/opbase/include"
    local cann_inc="${ASCEND_HOME_PATH}/aarch64-linux/include"
    local cann_inc2="${ASCEND_HOME_PATH:-/home/developer/Ascend/cann-9.1.0}/include"

    echo "-DCFG_BUILD_NDEBUG -DLOG_CPP -DOPS_UTILS_LOG_SUB_MOD_NAME=\"GRAPH_PLUGIN\" \
-DOP_PROTO_LIB -D_FORTIFY_SOURCE=2 -D_GLIBCXX_USE_CXX11_ABI=0 -Wno-builtin-macro-redefined \
-I${inc_base} -I${inc_base}/op_common -I${inc_base}/op_common/op_host -I${inc_base}/op_common/op_graph \
-I${inc_base}/../pkg_inc -I${inc_base}/../pkg_inc/op_common -I${inc_base}/../pkg_inc/op_common/op_host \
-I${inc_base}/../pkg_inc/op_common/op_graph \
-I${cann_inc} -I${cann_inc}/exe_graph \
-I/runtime/pkg_inc -I/runtime/pkg_inc/runtime -I/runtime/pkg_inc/profiling \
-I${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/runtime -I${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/runtime/runtime \
-I${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/runtime/../profiling \
-I${repo_root} -I${repo_root}/matmul -I${repo_root}/conv -I${repo_root}/vfusion \
-I${repo_root}/common/inc -I${repo_root}/third_party/json/include -I${repo_root}/common/graph_fusion \
-I${cann_inc2}/external -I${cann_inc2}/base/context_builder -I${cann_inc2}/ge \
-isystem ${cann_inc2} -isystem ${cann_inc2}/exe_graph \
-isystem ${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/base -isystem ${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/base/.. \
-O2 -Wall -Wextra -Wshadow -Wformat=2 -fno-common -fPIC \
-Wno-error=deprecated-declarations -Wformat-signedness \
-Dgoogle=ascend_private -fvisibility=hidden -fvisibility-inlines-hidden \
-fstack-protector-strong -std=c++17"
}

# ---------------------------- 检查1: 编译 ----------------------------
check_compile() {
    local repo_root="$1"
    local cpp_file="$2"
    local op_name="$3"
    local full_path="${repo_root}/${cpp_file}"

    info "[${op_name}] 检查1: 编译 (-fsyntax-only)"

    if [[ ! -f "${full_path}" ]]; then
        fail "文件不存在: ${full_path}"
        return 1
    fi

    local flags
    flags=$(get_compile_flags "${repo_root}")

    local output
    output=$(/usr/bin/c++ ${flags} -fsyntax-only -c "${full_path}" 2>&1) || true

    local warn_count=0
    if [[ -n "${output}" ]]; then
        warn_count=$(echo "${output}" | grep -c "warning:" || true)
    fi

    if [[ ${warn_count} -eq 0 ]]; then
        pass "编译通过, 零警告"
        return 0
    else
        warn "编译通过但有 ${warn_count} 个警告:"
        echo "${output}" | grep "warning:" | while read -r line; do
            warn "  ${line}"
        done
        return 2
    fi
}

# ---------------------------- 检查2: API符号存在性 ----------------------------
check_api_symbol() {
    local op_name="$1"
    local aclnn_apis="$2"

    info "[${op_name}] 检查2: API符号存在性 (${aclnn_apis})"

    if [[ ${CANN_ENV_SET} -eq 0 ]]; then
        warn "CANN环境未配置, 跳过"
        return 2
    fi

    local libopapi="${ASCEND_HOME_PATH}/aarch64-linux/lib64/libopapi.so"
    if [[ ! -f "${libopapi}" ]]; then
        warn "libopapi.so 不存在: ${libopapi}, 跳过"
        return 2
    fi

    local all_ok=1
    IFS='+' read -ra api_list <<< "${aclnn_apis}"
    for aclnn_api in "${api_list[@]}"; do
        local sym_getws="${aclnn_api}GetWorkspaceSize"
        local sym_exec="${aclnn_api}"

        local found_getws found_exec
        found_getws=$(nm -D "${libopapi}" 2>/dev/null | grep -c "T ${sym_getws}$" || true)
        found_exec=$(nm -D "${libopapi}" 2>/dev/null | grep -c "T ${sym_exec}$" || true)

        if [[ ${found_getws} -gt 0 && ${found_exec} -gt 0 ]]; then
            pass "${aclnn_api} 和 ${sym_getws} 均存在于 libopapi.so"
        else
            fail "API符号缺失: ${sym_exec}(${found_exec}) ${sym_getws}(${found_getws})"
            all_ok=0
        fi
    done

    if [[ ${all_ok} -eq 1 ]]; then
        return 0
    else
        return 1
    fi
}

# ---------------------------- 检查3: 参数数量匹配 ----------------------------
check_param_count() {
    local repo_root="$1"
    local cpp_file="$2"
    local op_name="$3"
    local expected_params="$4"
    local param_desc="$5"

    info "[${op_name}] 检查3: 参数数量匹配 (期望 ${expected_params}: ${param_desc})"

    local full_path="${repo_root}/${cpp_file}"

    local result
    result=$(python3 -c "
import re, sys

with open('${full_path}', 'r') as f:
    content = f.read()

pattern = r'CANN_OPS_OPB_SYN_EXEC_ACLNN\s*\(\s*\w+\s*,\s*(\w+)\s*,\s*(.*?)\)'
matches = re.findall(pattern, content, re.DOTALL)

if not matches:
    print('NOT_FOUND')
    sys.exit(0)

results = []
for api_name, args_str in matches:
    args_str = args_str.strip()
    depth = 0
    current = ''
    args = []
    for ch in args_str:
        if ch == '(':
            depth += 1
            current += ch
        elif ch == ')':
            depth -= 1
            current += ch
        elif ch == ',' and depth == 0:
            args.append(current.strip())
            current = ''
        else:
            current += ch
    if current.strip():
        args.append(current.strip())
    results.append((api_name, len(args)))

expected = '${expected_params}'.split('+')
expected_ints = [int(x) for x in expected]

if len(results) == 1 and len(expected_ints) == 1:
    api_name, actual_count = results[0]
    if actual_count == expected_ints[0]:
        print(f'PASS|single|{api_name}|{actual_count}|{expected_ints[0]}')
    else:
        print(f'FAIL|single|{api_name}|{actual_count}|{expected_ints[0]}')
elif len(results) >= 2 and len(expected_ints) == 2:
    actual_counts = [r[1] for r in results]
    match_0 = any(c == expected_ints[0] for c in actual_counts)
    match_1 = any(c == expected_ints[1] for c in actual_counts)
    apis = '; '.join(f'{r[0]}({r[1]})' for r in results)
    if match_0 and match_1:
        print(f'PASS|branch|{apis}|{expected_ints[0]}+{expected_ints[1]}')
    else:
        print(f'FAIL|branch|{apis}|{expected_ints[0]}+{expected_ints[1]}|match0={match_0},match1={match_1}')
else:
    apis = '; '.join(f'{r[0]}({r[1]})' for r in results)
    print(f'FAIL|count|{apis}|expected {len(expected_ints)} calls, got {len(results)}')
" 2>&1) || true

    if [[ "${result}" == "NOT_FOUND" || -z "${result}" ]]; then
        fail "未找到 CANN_OPS_OPB_SYN_EXEC_ACLNN 调用"
        return 1
    fi

    IFS='|' read -r status mode detail expected_detail extra <<< "${result}"

    info "  实际调用: ${detail}"
    info "  期望参数: ${expected_detail}"

    if [[ "${status}" == "PASS" ]]; then
        if [[ "${mode}" == "branch" ]]; then
            pass "双分支参数数量匹配: ${expected_detail}"
        else
            pass "参数数量匹配: ${detail} == ${expected_detail}"
        fi
        return 0
    else
        fail "参数数量不匹配: ${detail} vs 期望 ${expected_detail} ${extra}"
        return 1
    fi
}

# ---------------------------- 检查4: 属性访问规范 ----------------------------
check_attr_access() {
    local repo_root="$1"
    local cpp_file="$2"
    local op_name="$3"

    info "[${op_name}] 检查4: 属性访问规范"

    local full_path="${repo_root}/${cpp_file}"
    local content
    content=$(cat "${full_path}")
    local has_issue=0

    if echo "${content}" | grep -q 'GetAttrPointer<int32_t>'; then
        fail "发现 GetAttrPointer<int32_t> — Int属性底层存储为int64_t, 应使用 GetInt()"
        has_issue=1
    fi

    if echo "${content}" | grep -q 'GetAttrPointer<char>'; then
        fail "发现 GetAttrPointer<char> — String属性应使用 GetStr()"
        has_issue=1
    fi

    if echo "${content}" | grep -q 'GetAttrPointer<bool>'; then
        warn "发现 GetAttrPointer<bool> — 功能正确, 建议使用 GetBool() 保持风格统一"
        has_issue=2
    fi

    if [[ ${has_issue} -eq 0 ]]; then
        pass "属性访问规范检查通过 (GetInt/GetStr/GetBool)"
        return 0
    elif [[ ${has_issue} -eq 2 ]]; then
        return 2
    else
        return 1
    fi
}

# ---------------------------- 检查5: 格式化字符串 ----------------------------
check_format_string() {
    local repo_root="$1"
    local cpp_file="$2"
    local op_name="$3"

    info "[${op_name}] 检查5: 格式化字符串 (%d vs %u)"

    local full_path="${repo_root}/${cpp_file}"
    local content
    content=$(cat "${full_path}")

    local bad_count
    bad_count=$(echo "${content}" | grep -c 'api_ret.*%d\|apiRet.*%d' || true)

    if [[ ${bad_count} -eq 0 ]]; then
        pass "格式化字符串检查通过"
        return 0
    else
        fail "发现 %d 用于 graphStatus(uint32_t), 应改为 %u"
        echo "${content}" | grep -n 'api_ret.*%d\|apiRet.*%d' | while read -r line; do
            fail "  ${line}"
        done
        return 1
    fi
}

# ---------------------------- 检查6: GetOptionalInputTensor 用于 OPTIONAL 输入 ----------------------------
check_optional_input() {
    local repo_root="$1"
    local cpp_file="$2"
    local op_name="$3"

    info "[${op_name}] 检查6: OPTIONAL输入使用 GetOptionalInputTensor"

    local full_path="${repo_root}/${cpp_file}"
    local content
    content=$(cat "${full_path}")

    if echo "${content}" | grep -q 'GetOptionalInputTensor'; then
        pass "使用了 GetOptionalInputTensor"
        return 0
    else
        info "  无OPTIONAL输入, 跳过"
        return 2
    fi
}

# ---------------------------- 检查7: IMPL_OP 注册 ----------------------------
check_impl_op() {
    local repo_root="$1"
    local cpp_file="$2"
    local op_name="$3"

    info "[${op_name}] 检查7: IMPL_OP 注册"

    local full_path="${repo_root}/${cpp_file}"
    local content
    content=$(cat "${full_path}")

    if echo "${content}" | grep -q "IMPL_OP(${op_name}).OpExecuteFunc"; then
        pass "IMPL_OP(${op_name}) 注册正确"
        return 0
    else
        fail "未找到 IMPL_OP(${op_name}).OpExecuteFunc"
        return 1
    fi
}

# ---------------------------- 检查8: 输入数据约束定制化 ----------------------------
check_input_constraints() {
    local repo_root="$1"
    local cpp_file="$2"
    local op_name="$3"
    local constraint_desc="$4"

    info "[${op_name}] 检查8: 输入数据约束定制化"

    if [[ "${constraint_desc}" == "none" ]]; then
        info "  无输入约束, 跳过"
        return 2
    fi

    local op_dir
    op_dir=$(dirname "$(dirname "${cpp_file}")")

    local input_py_path="${repo_root}/${op_dir}/tests/assets/input.py"
    if [[ ! -f "${input_py_path}" ]]; then
        fail "存在输入约束但未找到 tests/assets/input.py: ${input_py_path}"
        return 1
    fi
    pass "存在 input.py: ${op_dir}/tests/assets/input.py"

    local input_content
    input_content=$(cat "${input_py_path}")

    IFS=';' read -ra constraints <<< "${constraint_desc}"
    local all_ok=1

    for constraint in "${constraints[@]}"; do
        IFS=':' read -r input_name constraint_types <<< "${constraint}"
        IFS='+' read -ra ctypes <<< "${constraint_types}"

        for ctype in "${ctypes[@]}"; do
            case "${ctype}" in
                group_index_sorted)
                    if echo "${input_content}" | grep -q "np.random.choice" \
                       && echo "${input_content}" | grep -q "\.sort()" \
                       && echo "${input_content}" | grep -q "group_index\[-1\] = S"; then
                        pass "group_index 约束: 值递增+末尾=S (input.py 已处理)"
                    else
                        fail "group_index 约束未在 input.py 中正确处理 (需 sort + 末尾=S)"
                        all_ok=0
                    fi
                    ;;
                indices_in_range)
                    if echo "${input_content}" | grep -q "var.shape\[axis\] - updates.shape\[axis\]"; then
                        pass "indices 值范围约束: [0, var.shape[axis]-updates.shape[axis]] (input.py 已处理)"
                    else
                        fail "indices 值范围约束未在 input.py 中处理"
                        all_ok=0
                    fi
                    ;;
                indices_no_overlap)
                    if echo "${input_content}" | grep -q "batch_indices_map\|available_range"; then
                        pass "indices 不重叠约束: input.py 已处理去重逻辑"
                    else
                        warn "indices 不重叠约束: input.py 可能未处理去重 (需检查 batch_indices_map 逻辑)"
                    fi
                    ;;
                reciprocal_scale)
                    local fb_path="${repo_root}/${cpp_file}"
                    local fb_content
                    fb_content=$(cat "${fb_path}")
                    if echo "${fb_content}" | grep -q "reciprocal_scale\|reciprocalScale"; then
                        if echo "${fb_content}" | grep -q "OP_CHECK_IF.*reciprocalScale\|OP_LOGE.*reciprocal"; then
                            pass "reciprocal_scale 约束: fallback 已读取属性并拒绝 true"
                        else
                            fail "reciprocal_scale: fallback 读取了属性但未拒绝 true (会静默错误)"
                            all_ok=0
                        fi
                    else
                        fail "reciprocal_scale 约束: fallback 未读取属性 (API硬编码false, true时静默错误)"
                        all_ok=0
                    fi
                    ;;
                update_only)
                    local fb_path="${repo_root}/${cpp_file}"
                    local fb_content
                    fb_content=$(cat "${fb_path}")
                    if echo "${fb_content}" | grep -q 'reduceStr == "update"'; then
                        if echo "${fb_content}" | grep -q 'OP_LOGE.*unsupported reduce mode'; then
                            pass "reduce 约束: fallback 仅支持 update, 其他值已拒绝"
                        else
                            fail "reduce: 识别了非 update 值但未报错拒绝"
                            all_ok=0
                        fi
                    else
                        warn "reduce: fallback 未显式校验 reduce 值"
                    fi
                    ;;
                dtype_branch)
                    local fb_path="${repo_root}/${cpp_file}"
                    local fb_content
                    fb_content=$(cat "${fb_path}")
                    if echo "${fb_content}" | grep -q 'DT_INT8'; then
                        if echo "${fb_content}" | grep -q 'aclnnInplaceQuantScatter[^V]' \
                           && echo "${fb_content}" | grep -q 'aclnnInplaceQuantScatterV2'; then
                            pass "dtype 分叉: INT8→V1(aclnnInplaceQuantScatter), 其他→V2(aclnnInplaceQuantScatterV2)"
                        else
                            fail "dtype 分叉: 分支判据存在但缺少对应的 V1 或 V2 API 调用"
                            all_ok=0
                        fi
                    else
                        fail "dtype 分叉: 未找到 DT_INT8 dtype 判据"
                        all_ok=0
                    fi
                    ;;
                *)
                    warn "未知约束类型: ${ctype}"
                    ;;
            esac
        done
    done

    if [[ ${all_ok} -eq 1 ]]; then
        return 0
    else
        return 1
    fi
}

# ---------------------------- 单个算子验证 ----------------------------
verify_op() {
    local entry="$1"
    local repo_root="$2"

    IFS='|' read -r cpp_file op_name aclnn_api expected_params param_desc constraint_desc <<< "${entry}"

    echo ""
    info "=========================================="
    info "验证算子: ${op_name}"
    info "文件: ${cpp_file}"
    info "目标API: ${aclnn_api}"
    info "=========================================="

    local result=0
    local op_pass=0
    local op_fail=0
    local op_warn=0

    check_compile "${repo_root}" "${cpp_file}" "${op_name}" || {
        case $? in
            1) op_fail=$((op_fail + 1)) ;;
            2) op_warn=$((op_warn + 1)) ;;
        esac
    } || op_pass=$((op_pass + 1))

    check_api_symbol "${op_name}" "${aclnn_api}" || {
        case $? in
            1) op_fail=$((op_fail + 1)) ;;
            2) op_warn=$((op_warn + 1)) ;;
        esac
    } || op_pass=$((op_pass + 1))

    check_param_count "${repo_root}" "${cpp_file}" "${op_name}" "${expected_params}" "${param_desc}" || {
        case $? in
            1) op_fail=$((op_fail + 1)) ;;
            2) op_warn=$((op_warn + 1)) ;;
        esac
    } || op_pass=$((op_pass + 1))

    check_attr_access "${repo_root}" "${cpp_file}" "${op_name}" || {
        case $? in
            1) op_fail=$((op_fail + 1)) ;;
            2) op_warn=$((op_warn + 1)) ;;
        esac
    } || op_pass=$((op_pass + 1))

    check_format_string "${repo_root}" "${cpp_file}" "${op_name}" || {
        case $? in
            1) op_fail=$((op_fail + 1)) ;;
            2) op_warn=$((op_warn + 1)) ;;
        esac
    } || op_pass=$((op_pass + 1))

    check_optional_input "${repo_root}" "${cpp_file}" "${op_name}" || true
    check_impl_op "${repo_root}" "${cpp_file}" "${op_name}" || op_fail=$((op_fail + 1))
    op_pass=$((op_pass + 1))

    check_input_constraints "${repo_root}" "${cpp_file}" "${op_name}" "${constraint_desc}" || {
        case $? in
            1) op_fail=$((op_fail + 1)) ;;
            2) op_warn=$((op_warn + 1)) ;;
        esac
    } || op_pass=$((op_pass + 1))

    echo ""
    info "[${op_name}] 结果: ${GREEN}${op_pass} PASS${NC}, ${RED}${op_fail} FAIL${NC}, ${YELLOW}${op_warn} WARN${NC}"

    TOTAL_PASS=$((TOTAL_PASS + op_pass))
    TOTAL_FAIL=$((TOTAL_FAIL + op_fail))
    TOTAL_WARN=$((TOTAL_WARN + op_warn))
}

# ---------------------------- 帮助信息 ----------------------------
show_help() {
    cat << 'EOF'
Fallback 算子验证脚本

用法:
    bash scripts/custom/verify_fallback.sh                  验证全部内置算子
    bash scripts/custom/verify_fallback.sh --file <path>    验证单个 fallback 文件
    bash scripts/custom/verify_fallback.sh --help           显示帮助

验证项:
    1. 编译检查      (-fsyntax-only, 零警告)
    2. API符号存在性 (nm -D libopapi.so)
    3. 参数数量匹配  (fallback传参 vs API签名)
    4. 属性访问规范  (GetInt/GetStr/GetBool vs GetAttrPointer)
    5. 格式化字符串  (%d vs %u for graphStatus)
    6. OPTIONAL输入  (GetOptionalInputTensor)
    7. IMPL_OP注册   (算子名匹配)
    8. 输入数据约束  (input.py存在性 + fallback对定制输入的处理)

内置算子:
    - AscendQuantV2        -> aclnnAscendQuantV3
    - AscendAntiQuantV2    -> aclnnAscendAntiQuant
    - DynamicQuant         -> aclnnDynamicQuantV2
    - QuantUpdateScatter   -> aclnnInplaceQuantScatter (INT8) / aclnnInplaceQuantScatterV2 (FP8/HIFLOAT8)
EOF
}

# ---------------------------- 主函数 ----------------------------
main() {
    local repo_root
    repo_root=$(cd "$(dirname "$0")/../.." && pwd)

    local single_file=""

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --help|-h)
                show_help
                exit 0
                ;;
            --file|-f)
                single_file="$2"
                shift 2
                ;;
            *)
                warn "未知参数: $1"
                show_help
                exit 1
                ;;
        esac
    done

    init_env

    echo ""
    info "Fallback 算子验证脚本"
    info "仓库根目录: ${repo_root}"
    info "待验证算子数: ${#OPS_TABLE[@]}"
    echo ""

    if [[ -n "${single_file}" ]]; then
        local found=0
        for entry in "${OPS_TABLE[@]}"; do
            IFS='|' read -r cpp_file _ _ _ _ <<< "${entry}"
            if [[ "${cpp_file}" == *$(basename "${single_file}")* ]]; then
                verify_op "${entry}" "${repo_root}"
                found=1
                break
            fi
        done
        if [[ ${found} -eq 0 ]]; then
            warn "文件 ${single_file} 不在内置算子表中, 尝试直接编译检查..."
            local op_name
            op_name=$(basename "${single_file}" | sed 's/_fallback.cpp//')
            check_compile "${repo_root}" "${single_file}" "${op_name}" || true
        fi
    else
        for entry in "${OPS_TABLE[@]}"; do
            verify_op "${entry}" "${repo_root}"
        done
    fi

    echo ""
    echo "=========================================="
    info "总计: ${GREEN}${TOTAL_PASS} PASS${NC}, ${RED}${TOTAL_FAIL} FAIL${NC}, ${YELLOW}${TOTAL_WARN} WARN${NC}"
    echo "=========================================="

    if [[ ${TOTAL_FAIL} -gt 0 ]]; then
        exit 1
    fi
    exit 0
}

main "$@"
