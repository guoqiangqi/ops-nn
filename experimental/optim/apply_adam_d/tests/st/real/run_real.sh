#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. CANN Open Software License 2.0.
# ApplyAdamD 真实 NPU ST 执行（route=st_real, kernel 直调 <<<>>>, Atlas 910B3）。
#   1) gen   : 生成 dtype 量化输入 + CPU FP32-internal golden + cases_func.txt
#   2) build : ASC/bisheng 编译 runner（6 模板实例 = 6 TilingKey）
#   3) run   : 真实 NPU 逐 case 执行，写 out/<case>/{var,m,v}.bin
#   4) verify: NPU 输出 vs golden 比对（spec 阈值），写 results/st_real_result.json
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ST_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
LOG="${ST_DIR}/results/st_real_run.log"
mkdir -p "${ST_DIR}/results"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    for f in /usr/local/Ascend/cann-9.0.0/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        [ -f "$f" ] && source "$f" && break
    done
fi
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

# 部署的自定义算子包（custom_nn vendor）库路径（部署证据；kernel 直调真机执行）
CUST_VENDOR="${AAD_CUSTOM_OPP:-/home/zhj-container/aad_custom_opp/vendors/custom_nn}"
if [ -f "${CUST_VENDOR}/bin/set_env.bash" ]; then
    source "${CUST_VENDOR}/bin/set_env.bash"
    echo "custom_opp: ${CUST_VENDOR}"
fi

{
echo "======== ApplyAdamD 真实 NPU ST (route=st_real) ========"
echo "时间: $(date)"
npu-smi info | head -8 || true

echo "---- [1/4] 生成输入 + golden ----"
python3 "${SCRIPT_DIR}/st_real_driver.py" gen

echo "---- [2/4] ASC 编译 runner (--npu-arch=dav-2201) ----"
rm -rf "${BUILD_DIR}"; mkdir -p "${BUILD_DIR}"; cd "${BUILD_DIR}"
cmake .. > cmake_cfg.log 2>&1
make -j"$(nproc)"

echo "---- [3/4] 真实 NPU 执行 ----"
"${BUILD_DIR}/aad_st_real" "${SCRIPT_DIR}"

echo "---- [4/4] 比对 + 汇总 st_real_result.json ----"
set +e
python3 "${SCRIPT_DIR}/st_real_driver.py" verify
VR=$?
set -e
echo "verify exit=${VR}"
echo "======== 结束: $(date) ========"
exit ${VR}
} 2>&1 | tee "${LOG}"
exit ${PIPESTATUS[0]}
