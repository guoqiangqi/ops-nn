#!/bin/bash
# ===========================================================================
# SituMxQuant 性能测试一键执行脚本
# 
# 用法:
#   bash run_situ_mx_quant_perf.sh [SOC_VERSION] [OUTPUT_DIR]
#
# 默认: SOC_VERSION=ascend950, OUTPUT_DIR=./perf_result_situ_mx_quant
#
# 功能:
#   1. 编译算子包 (--pkg --soc=ascend950 --ops=situ_mx_quant)
#   2. 安装算子包
#   3. 编译性能测试可执行文件 (--run_example)
#   4. 运行性能测试 (ACL Event 计时)
#   5. 使用 msprof 采集性能数据
#   6. 输出结果汇总
#
# 前提: 已 source CANN 环境变量
# ===========================================================================

set -e

# 参数解析
SOC_VERSION=${1:-ascend950}
OUTPUT_DIR=${2:-$(pwd)/perf_result_situ_mx_quant}
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "============================================================"
echo "  SituMxQuant 性能测试一键执行脚本"
echo "  SoC: ${SOC_VERSION}"
echo "  输出目录: ${OUTPUT_DIR}"
echo "  项目根目录: ${PROJECT_ROOT}"
echo "============================================================"

# 检查环境
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[ERROR] ASCEND_HOME_PATH 未设置，请先 source CANN 环境变量"
    exit 1
fi
echo "[INFO] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

# 创建输出目录
mkdir -p "${OUTPUT_DIR}"

# ==================== Step 1: 编译算子包 ====================
echo ""
echo "========== Step 1: 编译算子包 =========="
cd "${PROJECT_ROOT}"
bash build.sh --pkg --soc=${SOC_VERSION} --ops=situ_mx_quant -j16 2>&1 | tail -5

if [ ! -f ./build_out/cann-ops-nn-custom_linux-*.run ]; then
    echo "[ERROR] 编译失败，未找到 run 包"
    exit 1
fi
echo "[SUCCESS] 算子包编译成功"

# ==================== Step 2: 安装算子包 ====================
echo ""
echo "========== Step 2: 安装算子包 =========="
./build_out/cann-ops-nn-custom_linux-*.run 2>&1 | tail -3
echo "[SUCCESS] 算子包安装成功"

# 设置环境变量
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${LD_LIBRARY_PATH}

# ==================== Step 3: 编译并运行 example ====================
echo ""
echo "========== Step 3: 编译并运行精度验证 =========="
bash build.sh --run_example situ_mx_quant eager cust --vendor_name=custom 2>&1 | tail -8

# ==================== Step 4: 查找性能测试可执行文件 ====================
echo ""
echo "========== Step 4: 查找性能测试可执行文件 =========="
PERF_BIN=$(find ${PROJECT_ROOT}/build -name "test_perf_situ_mx_quant" -o -name "test_perf_aclnn_situ_mx_quant" -type f 2>/dev/null | head -1)

if [ -z "${PERF_BIN}" ]; then
    # 如果 --run_example 没有编译 perf 文件，手动编译
    echo "[INFO] 手动编译性能测试可执行文件..."
    PERF_SRC="${PROJECT_ROOT}/quant/situ_mx_quant/examples/arch35/test_perf_aclnn_situ_mx_quant.cpp"
    PERF_BIN="${OUTPUT_DIR}/test_perf_situ_mx_quant"
    
    # 直接用 g++ 编译
    g++ -std=c++17 -O2 -o "${PERF_BIN}" \
        "${PERF_SRC}" \
        -I${ASCEND_HOME_PATH}/include \
        -I${ASCEND_HOME_PATH}/include/aclnn \
        -I${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/include \
        -L${ASCEND_HOME_PATH}/lib64 \
        -lascendcl -lnnopbase -lopapi_math -lopapi_nn \
        -L${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib -lcust_opapi \
        -Wl,-rpath,${ASCEND_HOME_PATH}/lib64 \
        -Wl,-rpath,${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib
    echo "[INFO] 编译完成: ${PERF_BIN}"
fi

if [ ! -f "${PERF_BIN}" ]; then
    echo "[ERROR] 未找到或编译性能测试可执行文件失败"
    exit 1
fi
echo "[SUCCESS] 性能测试可执行文件: ${PERF_BIN}"

# ==================== Step 5: 运行性能测试 ====================
echo ""
echo "========== Step 5: 运行性能测试 (ACL Event 计时) =========="
PERF_OUTPUT="${OUTPUT_DIR}/perf_aclnn_result.txt"
"${PERF_BIN}" 2>&1 | tee "${PERF_OUTPUT}"
echo "[SUCCESS] 性能测试完成，结果保存至: ${PERF_OUTPUT}"

# ==================== Step 6: msprof 采集 ====================
echo ""
echo "========== Step 6: msprof 性能数据采集 =========="
MSPROF_DIR="${OUTPUT_DIR}/msprof_result"
mkdir -p "${MSPROF_DIR}"

PERF_BIN_DIR=$(dirname "${PERF_BIN}")
cd "${PERF_BIN_DIR}"

msprof --application="${PERF_BIN}" --output="${MSPROF_DIR}" 2>&1 | tail -10

# 查找 msprof 输出
MSPROF_OUTPUT_DIR=$(find "${MSPROF_DIR}" -name "mindstudio_profiler_output" -type d 2>/dev/null | head -1)
if [ -n "${MSPROF_OUTPUT_DIR}" ]; then
    echo ""
    echo "========== msprof 算子统计 =========="
    cat "${MSPROF_OUTPUT_DIR}/op_statistic_"*.csv 2>/dev/null || echo "[WARN] 未找到 op_statistic 文件"
    
    echo ""
    echo "========== msprof 算子详细 (前5行) =========="
    head -6 "${MSPROF_OUTPUT_DIR}/op_summary_"*.csv 2>/dev/null || echo "[WARN] 未找到 op_summary 文件"
else
    echo "[WARN] 未找到 msprof 输出目录"
fi

# ==================== 汇总 ====================
echo ""
echo "============================================================"
echo "  性能测试完成！"
echo "  ACL 计时结果: ${PERF_OUTPUT}"
echo "  msprof 数据:   ${MSPROF_DIR}"
echo "============================================================"
