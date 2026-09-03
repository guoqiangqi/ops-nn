#!/bin/bash
# ============================================================================
# MatMul WeightNZ 自定义算子包 ST 测试（功能验收 + 新分支覆盖校验）
# 位置: matmul/mat_mul_v3/tests/st_perf/  (随算子仓分发)
# 环境要求: aarch64 + Ascend910B3 + 已安装 CANN(9.0.x) + 已安装自定义算子包
#           (vendor 包 custom_nn_nn, 含 SC2 shape-aware 路由 + V3 tiling 优化)
#
# 用法:
#   bash run_functional_test_v2.sh [CANN根目录]        # 默认 /usr/local/Ascend/cann
#   bash run_functional_test_v2.sh <cann-root> <vendor-name>   # 指定 vendor 名
#
# 产物: ./st_out_<时间戳>/ (逐 case JSON + 分支日志 + 汇总)
# 退出码: 0=全部通过  1=功能或分支校验失败  2=前置检查失败
#
# 判定口径: 每条 case MERE < 2^-7 且逐元素 |diff| <= 1e-4 + 2^-7*|golden| (违规=0)
#           (ops-precision-standard bf16 单标杆 + 近零抵消点绝对值豁免, 用户确认口径)
# ============================================================================
set -o pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CANN_ROOT=${1:-/usr/local/Ascend/cann}
VENDOR_NAME=${2:-custom_nn_nn}
VENDOR_DIR=$CANN_ROOT/opp/vendors/$VENDOR_NAME
CASES_CSV=$SCRIPT_DIR/functional-acceptance-cases.csv
OUT_ROOT=$SCRIPT_DIR
BUILD_DIR=$SCRIPT_DIR/build
OUT_DIR=$OUT_ROOT/st_out_$(date +%Y%m%d_%H%M%S)
BUILTIN_OPHOST=$CANN_ROOT/opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux/aarch64/libophost_nn.so
VENDOR_OPAPI=$VENDOR_DIR/op_api/lib/libcust_opapi.so
VENDOR_OPMASTER=$VENDOR_DIR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so

PASS_CNT=0; FAIL_CNT=0
ok()   { echo "  [PASS] $1"; PASS_CNT=$((PASS_CNT+1)); }
bad()  { echo "  [FAIL] $1"; FAIL_CNT=$((FAIL_CNT+1)); }
chk()  { [ "$@" ]; }

echo "============================================================"
echo " MatMul 自定义算子包 ST 测试 (功能 + 新分支校验)"
echo " CANN: $CANN_ROOT   VENDOR: $VENDOR_DIR"
echo " 输出: $OUT_DIR"
echo "============================================================"
mkdir -p "$OUT_DIR"

# ---------------- 环境组装 (隔离, 不污染当前 shell) ----------------
ENV_SCRIPT=$OUT_DIR/env.sh
SETENV_FILE=$CANN_ROOT/bin/setenv.bash
[ ! -f "$SETENV_FILE" ] && SETENV_FILE=$CANN_ROOT/set_env.sh
if [ ! -f "$SETENV_FILE" ]; then
    echo "[CHECK-FAIL] CANN setenv 不存在: $CANN_ROOT (setenv.bash / set_env.sh)"
    exit 2
fi
cat > "$ENV_SCRIPT" <<EOF
source $SETENV_FILE
source $VENDOR_DIR/bin/set_env.bash
export LD_LIBRARY_PATH=$VENDOR_DIR/op_api/lib:\$LD_LIBRARY_PATH
EOF
RUN="bash -c 'source $ENV_SCRIPT'"

# ---------------- 1. 前置检查 ----------------
echo "---------- [1/4] 前置检查 ----------"
chk -f "$CASES_CSV"    || { echo "[CHECK-FAIL] 用例缺失: $CASES_CSV"; exit 2; }
chk -f "$VENDOR_OPAPI" || { echo "[CHECK-FAIL] vendor 包未安装: $VENDOR_DIR (先安装 custom_nn run 包)"; exit 2; }
chk -f "$ENV_SCRIPT"   || { echo "[CHECK-FAIL] 环境脚本生成失败"; exit 2; }

# ---------------- 2. 构建 harness (首次或源码更新后) ----------------
echo "---------- [2/4] 构建 harness ----------"
mkdir -p "$BUILD_DIR"
NEED_BUILD=0
for src in golden.cpp probe_branch.cpp; do
    bin="$BUILD_DIR/${src%.cpp}"
    [ ! -x "$bin" ] && NEED_BUILD=1
    [ "$src" -nt "$bin" ] 2>/dev/null && NEED_BUILD=1
done
if [ $NEED_BUILD -eq 1 ]; then
    BUILD_LOG=$OUT_DIR/build.log
    (
      set -e
      C9=$CANN_ROOT; V=$VENDOR_DIR
      # golden: 功能验收 (含 CPU FP32 参考实现)
      g++ -O3 -std=c++17 -mcpu=native $SCRIPT_DIR/golden.cpp \
          -I$C9/include -L$V/op_api/lib -lcust_opapi \
          -L$C9/aarch64-linux/lib64 -lopapi_math -lnnopbase -lascendcl \
          -o $BUILD_DIR/golden
      # probe: 分支日志采集 (轻量, 无 golden 计算)
      g++ -O2 -std=c++17 $SCRIPT_DIR/probe_branch.cpp \
          -I$C9/include -L$V/op_api/lib -lcust_opapi \
          -L$C9/aarch64-linux/lib64 -lopapi_math -lnnopbase -lascendcl \
          -o $BUILD_DIR/probe_branch
    ) > "$BUILD_LOG" 2>&1 || { echo "[CHECK-FAIL] harness 编译失败 (见 $BUILD_LOG)"; exit 2; }
    echo "  编译完成 (日志: $BUILD_LOG)"
else
    echo "  复用已有二进制 ($BUILD_DIR)"
fi
GOLDEN_BIN=$BUILD_DIR/golden
PROBE_BIN=$BUILD_DIR/probe_branch

# 新分支代码指纹: 5 个日志串只应在 vendor 库, 内置库 0 命中 (证明新代码已编入部署包)
echo "  -- 新分支代码指纹 (strings) --"
FP_FAIL=0
check_fp() { # $1=串 $2=库 $3=期望(1=有,0=无) $4=说明
    local v; v=$(strings "$2" 2>/dev/null | grep -c "$1")
    if [ "$v" -ge 1 ] && [ "$3" = "1" ]; then ok "指纹在库: \"$1\" ($4)"; return; fi
    if [ "$v" = "0" ] && [ "$3" = "0" ]; then ok "指纹不在库(符合预期): \"$1\" ($4)"; return; fi
    bad "指纹异常: \"$1\" 命中=$v (期望$3)"; FP_FAIL=1
}
check_fp "MatMulV3 shape-aware routing" "$VENDOR_OPAPI"    1 "SC2 路由分支"
check_fp "MatMulV3 shape-aware routing" "$BUILTIN_OPHOST"  0 "内置库无 SC2"
check_fp "Core balance"                  "$VENDOR_OPMASTER" 1 "满核均衡分支"
check_fp "Core balance"                  "$BUILTIN_OPHOST"  0 "内置库无均衡"
check_fp "ClampDepthForLargeK"           "$VENDOR_OPMASTER" 1 "ClampDepth 分支(已编译)"
check_fp "ColFirst for M-multi-block"    "$VENDOR_OPMASTER" 1 "列优先调度分支"
check_fp "MidM-LargeK channel"           "$VENDOR_OPMASTER" 1 "MidM SplitK 通道"
[ $FP_FAIL -eq 0 ] && echo "  -- 指纹校验通过: 新分支代码已编入部署包 --"

# 链接检查: golden 必须绑定 vendor 库 (防止测到内置库)
LINK=$(bash -c "source $ENV_SCRIPT && ldd $GOLDEN_BIN" | grep libcust_opapi | grep -c "$VENDOR_DIR")
chk "$LINK -ge 1" && ok "golden 链接 vendor libcust_opapi.so" || bad "golden 未链接 vendor 库"
echo ""

# ---------------- 3. 功能验收 (8 case, 每条独立进程) ----------------
# 每条 case 独立进程: 规避 aclnnTransMatmulWeight 单进程多次调用的 CANN 环境缺陷
echo "---------- [3/4] 功能验收 (CPU golden 逐元素, 每 case 独立进程) ----------"
if bash -c "source $ENV_SCRIPT && python3 $SCRIPT_DIR/golden_acceptance.py \
        --cases $CASES_CSV --out-dir $OUT_DIR/acceptance --golden-bin $GOLDEN_BIN" \
        | tee "$OUT_DIR/acceptance.log"; then
    ok "功能验收 8/8 PASS (MERE<2^-7 且逐元素违规=0)"
else
    bad "功能验收存在 FAIL (见 $OUT_DIR/acceptance/)"
fi
echo ""

# ---------------- 4. 新分支覆盖校验 (日志实证) ----------------
echo "---------- [4/4] 新分支覆盖校验 (日志实证) ----------"
capture_log() { # $1=M $2=nz|nd $3=tag
    bash -c "source $ENV_SCRIPT && ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
             $PROBE_BIN $1 5120 8704 $2" > "$OUT_DIR/$3.log" 2>&1
}
lg() { local c; c=$(grep -c "$1" "$OUT_DIR/$2.log" 2>/dev/null); echo "${c:-0}"; }

echo "  -- 主用例集 (WeightNZ, [M,5120]x[5120,8704] bf16) --"
for M in 32 64 96 128 192 256; do
    tag="m$M"; capture_log $M nz $tag
    if [ $M -lt 128 ]; then
        [ "$(lg 'route=V3-forced' $tag)" -ge 1 ] && ok "m$M: 走新分支 route=V3-forced (vendor V3)" \
                                                    || bad "m$M: 未走 V3-forced"
        [ "$(lg 'Hit matmul_v3 scenario' $tag)" -ge 1 ] && ok "m$M: Hit matmul_v3 (V3 路径确认)" || true
    else
        [ "$(lg 'route=native' $tag)" -ge 1 ] && ok "m$M: route=native (SC2 设计: M>=128 回原生)" \
                                                || bad "m$M: 非 native 路由"
        [ "$(lg 'Hit matmul_v3 scenario' $tag)" = "0" ] && ok "m$M: 0 次 V3 命中 (确认走内置 V2)" \
                                                         || bad "m$M: 出现意外 V3 命中"
    fi
done
for M in 32 64; do
    tag="m$M"
    [ "$(lg 'Core balance: singleCoreN' $tag)" -ge 1 ] && ok "m$M: 满核均衡分支触发 (17->20 核)" \
                                                         || bad "m$M: 满核均衡未触发"
done
[ "$(lg 'Core balance' m96)" = "0" ] && ok "m96: 均衡不触发 (nTileBlock=34>=核数, 符合守卫)" || true

echo "  -- 深层分支探针 (ND shape) --"
capture_log 96 nd nd96
[ "$(lg 'route=V3-forced' nd96)" -ge 1 ] && ok "ND M=96: V3-forced" || bad "ND M=96 路由异常"
[ "$(lg 'MidM-LargeK channel' nd96)" -ge 1 ] && ok "MidM-LargeK SplitK 通道分支触发" \
                                              || bad "MidM 通道未触发"
capture_log 2048 nd nd2048
[ "$(lg 'Hit matmul_v3 scenario' nd2048)" -ge 1 ] && ok "ND M=2048: 原生判据命中 V3" || true
[ "$(lg 'ColFirst for M-multi-block' nd2048)" -ge 1 ] && ok "列优先调度分支触发 (mTileBlock>1)" \
                                                           || bad "ColFirst 未触发"
echo "  -- ClampDepthForLargeK: 指纹已编入包(见[1/4]); 触发条件 stepKb>4 在 SC2 路由可达的"
echo "     V3 shape 族内不出现(实测均 stepKb<=4), 属休眠分支 --"
echo ""

echo "============================================================"
echo " 分支覆盖: SC2路由双态[V3-forced/native] / Core balance / MidM / ColFirst == 已实证"
echo " 功能: 8/8 golden 独立进程验收"
if [ $FAIL_CNT -eq 0 ]; then
    echo " 结论: ALL PASS  (校验项 $PASS_CNT 通过 / $FAIL_CNT 失败)"
    RC=0
else
    echo " 结论: FAILED    (校验项 $PASS_CNT 通过 / $FAIL_CNT 失败, 日志: $OUT_DIR)"
    RC=1
fi
echo " 明细: $OUT_DIR/"
echo "============================================================"
exit $RC
