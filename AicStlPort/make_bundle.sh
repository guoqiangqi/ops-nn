#!/bin/bash
# ============================================================================
# make_bundle.sh - 从本机(跳板机)已安装的 CANN 包组装 "纯 device 环境" STL 检测最小 bundle
#
# 用法:
#   ./make_bundle.sh [CANN_ROOT] [输出目录]
#     CANN_ROOT  默认 /workspace/chengziyang/Ascend/cann-9.3.0
#     输出目录   默认 ./bundle
#
# 产物结构(即迁移单位, 整目录打包拷往目标环境):
#   bundle/
#   ├── stl_standalone              # 独立可执行(由 src/stl_standalone.cpp 编出)
#   ├── run.sh                      # 目标环境启动脚本
#   ├── lib/                        # CANN 运行时 48 个 .so (arch 与 CANN 包一致)
#   ├── tools/aml/lib64/aicore_stl/ # AML 三层 .so + mx.bin
#   ├── data/platform_config/       # SoC->芯片类型映射
#   └── opp/built-in/op_impl/aicpu/aicpu_kernel/  # PrecisionCompare 比对算子
#
# 注意:
#   1. 目标环境 CPU 架构必须与 CANN_ROOT 包架构一致(x86_64-linux / aarch64-linux);
#      若目标是 aarch64: 用同版本 aarch64 CANN 包作 CANN_ROOT, 脚本自动用交叉编译器
#      (优先 CXX 环境变量, 其次系统 aarch64-linux-gnu-g++, 最后 CANN 自带 tools/hcc).
#   2. aarch64 CANN 包获取: 下载 Ascend-cann-toolkit_9.3.0_linux-aarch64.run 后
#      本机免安装解压: ./Ascend-cann-toolkit_*.run --extract=<目录>, 用解压产物作 CANN_ROOT;
#      或直接 rsync 任一台装有同版本 CANN 的 aarch64 主机的整个 CANN 目录.
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CANN_ROOT="${1:-/workspace/chengziyang/Ascend/cann-9.3.0}"
OUT_DIR="${2:-${SCRIPT_DIR}/bundle}"

# ---------- 定位 CANN 的 arch lib / data 目录 ----------
ARCH_LIB=""
ARCH_DIR=""
for d in x86_64-linux aarch64-linux; do
    if [ -d "${CANN_ROOT}/${d}/lib64" ]; then
        ARCH_LIB="${CANN_ROOT}/${d}/lib64"
        ARCH_DIR="${CANN_ROOT}/${d}"
        break
    fi
done
if [ -z "$ARCH_LIB" ]; then
    echo "[ERROR] ${CANN_ROOT} 下未找到 x86_64-linux/lib64 或 aarch64-linux/lib64" >&2
    exit 1
fi
# platform_config 在部分版本位于 <arch>/data/ 下, 部分版本位于顶层 data/ 下
PLATFORM_CFG=""
for d in "${ARCH_DIR}/data/platform_config" "${CANN_ROOT}/data/platform_config"; do
    [ -d "$d" ] && PLATFORM_CFG="$d" && break
done
if [ -z "$PLATFORM_CFG" ]; then
    echo "[ERROR] ${CANN_ROOT} 下未找到 data/platform_config (顶层或 <arch>/data/)" >&2
    exit 1
fi
echo "[INFO] CANN_ROOT     = ${CANN_ROOT}"
echo "[INFO] ARCH_LIB      = ${ARCH_LIB}"
echo "[INFO] PLATFORM_CFG  = ${PLATFORM_CFG}"

# ---------- 按 CANN 包架构选择编译器 ----------
TARGET_ARCH="$(basename "$(dirname "${ARCH_LIB}")")"   # x86_64-linux / aarch64-linux
HOST_ARCH="$(uname -m)"
if [ -z "${CXX:-}" ]; then
    # 跳板机场景: 主机架构与 CANN 包架构一致(如 aarch64 主机 + aarch64 CANN) -> 原生 g++ 优先
    if { [ "${TARGET_ARCH}" = "x86_64-linux" ] && [ "${HOST_ARCH}" = "x86_64" ]; } || \
       { [ "${TARGET_ARCH}" = "aarch64-linux" ] && [ "${HOST_ARCH}" = "aarch64" ]; }; then
        if command -v g++ >/dev/null 2>&1; then
            CXX="g++"
        elif [ -x "${CANN_ROOT}/tools/hcc/bin/aarch64-target-linux-gnu-g++" ]; then
            CXX="${CANN_ROOT}/tools/hcc/bin/aarch64-target-linux-gnu-g++"
        else
            echo "[ERROR] 未找到本机编译器 g++, 请设 CXX=<g++路径>" >&2
            exit 1
        fi
    else
        # x86_64 主机交叉编译 aarch64: 系统 aarch64 g++ -> CANN 自带 hcc 交叉工具链
        if command -v aarch64-linux-gnu-g++ >/dev/null 2>&1; then
            CXX="aarch64-linux-gnu-g++"
        elif [ -x "${CANN_ROOT}/tools/hcc/bin/aarch64-target-linux-gnu-g++" ]; then
            CXX="${CANN_ROOT}/tools/hcc/bin/aarch64-target-linux-gnu-g++"
        elif [ -x "/workspace/chengziyang/Ascend/cann-9.3.0/tools/hcc/bin/aarch64-target-linux-gnu-g++" ]; then
            CXX="/workspace/chengziyang/Ascend/cann-9.3.0/tools/hcc/bin/aarch64-target-linux-gnu-g++"
        else
            echo "[ERROR] 未找到 aarch64 编译器, 请设 CXX=<aarch64-g++路径>" >&2
            exit 1
        fi
    fi
fi
echo "[INFO] TARGET_ARCH   = ${TARGET_ARCH}"
echo "[INFO] CXX           = ${CXX}"

# ---------- 前置存在性检查 ----------
STL_DIR="${CANN_ROOT}/tools/aml/lib64/aicore_stl"
for f in "${STL_DIR}/libaml_aicore_stl.so" \
         "${STL_DIR}/ascend950_aicore_stl/libaml_stl_ascend950.so" \
         "${STL_DIR}/ascend950_aicore_stl/libaml_stl_kernel_ascend950.so" \
         "${STL_DIR}/ascend950_aicore_stl/mx.bin" \
         "${ARCH_LIB}/libacl_rt.so" \
         "${PLATFORM_CFG}" \
         "${CANN_ROOT}/opp/built-in/op_impl/aicpu/aicpu_kernel/config/aicpu_kernel.json"; do
    [ -e "$f" ] || { echo "[ERROR] 缺少必需文件: $f" >&2; exit 1; }
done

# ---------- 运行时 .so 闭包(LD_DEBUG 实测 + DT_NEEDED 递归解析) ----------
RUNTIME_LIBS=(
    libacl_rt.so libascendalog.so libascendcl.so libascend_dump.so libascend_ml.so
    libascend_protobuf.so.3.13.0.0 libascend_trace.so libascend_watchdog.so libccl_dpu.so
    libc_sec.so libdummy_tls.so liberror_manager.so libexe_graph.so libge_common_base.so
    libgraph_base.so libgraph.so libhccl_alg.so libhccl_compat.so libhccl_legacy.so
    libhccl_plf.so libhccl.so libhccl_v2.so libhcomm.so liblowering.so libmetadef.so
    libmmpa.so libmsprofiler.so libnnopbase.so libopapi_math.so libopapi_nn.so
    libopapi_oam.so libopapi_transformer.so libopp_registry.so libplatform.so libprofapi.so
    libprofimpl.so libra_hdc.so libra_peer.so libra.so libregister.so librs.so
    libruntime_common.so libruntime.so libruntime_v200.so libtls_adp.so libtopoaddrinfo.so
    libtsdclient.so libunified_dlog.so
)

# ---------- 组装 ----------
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/lib" "${OUT_DIR}/tools/aml/lib64" "${OUT_DIR}/data" "${OUT_DIR}/opp/built-in/op_impl/aicpu/aicpu_kernel/config" "${OUT_DIR}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib"

echo "[INFO] 拷贝 CANN 运行时库 (${#RUNTIME_LIBS[@]} 个)..."
for so in "${RUNTIME_LIBS[@]}"; do
    if [ ! -e "${ARCH_LIB}/${so}" ]; then
        # 版本号后缀库(如 libascend_protobuf.so.3.13.0.0)做通配兜底
        base="${so%%.*}"
        found="$(compgen -G "${ARCH_LIB}/${base}.so.*" | head -1 || true)"
        if [ -z "${found}" ]; then
            echo "[ERROR] CANN 包中缺少 ${so}" >&2
            exit 1
        fi
        echo "[WARN] ${so} 未精确匹配, 使用 ${found##*/}"
        so="${found##*/}"
    fi
    cp -L "${ARCH_LIB}/${so}" "${OUT_DIR}/lib/"
done

echo "[INFO] 拷贝 AML STL 三层库 + mx.bin..."
mkdir -p "${OUT_DIR}/tools/aml/lib64/aicore_stl/ascend950_aicore_stl"
cp -L "${STL_DIR}/libaml_aicore_stl.so" "${OUT_DIR}/tools/aml/lib64/aicore_stl/"
for f in libaml_stl_ascend950.so libaml_stl_kernel_ascend950.so mx.bin; do
    cp -L "${STL_DIR}/ascend950_aicore_stl/${f}" "${OUT_DIR}/tools/aml/lib64/aicore_stl/ascend950_aicore_stl/"
done
# 注: 源码仓 ops/*.o 与 plugin/libascend_mix_test.so 运行时均不需要(kernel 已内嵌), 不携带

echo "[INFO] 拷贝 data/platform_config..."
cp -rL "${PLATFORM_CFG}" "${OUT_DIR}/data/platform_config"

echo "[INFO] 拷贝 opp AiCpu 比对算子(PrecisionCompare)..."
cp -L "${CANN_ROOT}/opp/built-in/op_impl/aicpu/aicpu_kernel/config/aicpu_kernel.json" \
      "${OUT_DIR}/opp/built-in/op_impl/aicpu/aicpu_kernel/config/"
cp -L "${CANN_ROOT}"/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/Ascend/libcpu_kernels_v*.so \
      "${OUT_DIR}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/" 2>/dev/null || \
    cp -rL "${CANN_ROOT}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/Ascend" \
      "${OUT_DIR}/opp/built-in/op_impl/aicpu/aicpu_kernel/lib/"

echo "[INFO] 编译 stl_standalone..."
"${CXX}" -O2 -o "${OUT_DIR}/stl_standalone" "${SCRIPT_DIR}/src/stl_standalone.cpp" -ldl

echo "[INFO] 生成 run.sh..."
cat > "${OUT_DIR}/run.sh" <<'RUNEOF'
#!/bin/bash
# AICore STL SDC 检测 - 纯 device 环境独立启动脚本
# 用法: ./run.sh [device_id] [group]
#   group 省略或 "all": 完整检测(Mix+Aic+Aiv)
#   group: mix|aic|aiv 或逗号组合(如 aic,aiv 表示跳过 mix)
# 退出码: 0=PASS, 非0=异常(看输出与 ~/ascend/log plog)
set -e
BUNDLE="$(cd "$(dirname "$0")" && pwd)"
DEVICE_ID="${1:-0}"
GROUP="${2:-all}"

# 驱动库路径(目标环境已装驱动; 若路径不同改这里)
DRIVER_LIB="/usr/local/Ascend/driver/lib64"

export ASCEND_HOME_PATH="$BUNDLE"
export ASCEND_OPP_PATH="$BUNDLE/opp"
export LD_LIBRARY_PATH="$BUNDLE/lib:${DRIVER_LIB}:${DRIVER_LIB}/common:${DRIVER_LIB}/driver"
export STL_SO="$BUNDLE/tools/aml/lib64/aicore_stl/libaml_aicore_stl.so"

mkdir -p "$HOME/ascend/log" 2>/dev/null || true
exec "$BUNDLE/stl_standalone" "$DEVICE_ID" "$GROUP"
RUNEOF
chmod +x "${OUT_DIR}/run.sh"

echo "[INFO] 完成. 产物: ${OUT_DIR}"
du -sh "${OUT_DIR}"
echo
echo "[INFO] 本机自检(可选): cd ${OUT_DIR} && ./run.sh <device_id>"
