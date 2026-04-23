#!/bin/bash
# TTK 二进制模式测试 rms_norm_s_dynamic_mx_quant (ascend950 仿真)
# 参考: /mnt/workspace/w00947675/aadop/ttk_setup_guide.md
#
# Usage: bash run_ttk.sh [testcase_name]

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CSV="$SCRIPT_DIR/rms_norm_s_dynamic_mx_quant.csv"
RESULT_CSV="$SCRIPT_DIR/ttk_result.csv"
LOG_FILE="$SCRIPT_DIR/ttk_run.log"

# ============ 环境变量（参考 ttk_setup_guide Step 0）============
WORKSPACE=/mnt/workspace/w00947675
CANN_HOME=$WORKSPACE/Ascend/cann-9.0.0
TTK_DIR=$WORKSPACE/opstest/ttk
OPS_REPO=$WORKSPACE/ops-nn_410

OP_NAME=rms_norm_s_dynamic_mx_quant
OP_CLASS=RmsNormSDynamicMxQuant
SOC=ascend950

REPO_BASE=ops_nn
VENDOR_NAME=custom_nn

BUILTIN=$CANN_HOME/opp/built-in/op_impl/ai_core/tbe
VENDOR_TBE=$CANN_HOME/opp/vendors/$VENDOR_NAME/op_impl/ai_core/tbe

# ============ Step 3: 创建 opp/vendors 软链接 ============
echo "[Step 3] 创建 opp/vendors 软链接"
ln -sf $CANN_HOME/vendors/$VENDOR_NAME $CANN_HOME/opp/vendors/$VENDOR_NAME 2>/dev/null
ls -la $CANN_HOME/opp/vendors/$VENDOR_NAME > /dev/null && echo "  OK" || echo "  WARN: 软链接创建失败"

# ============ Step 4: 链接到 built-in 路径 ============
echo "[Step 4] 链接到 built-in 路径"

# 4a. kernel binary
mkdir -p $BUILTIN/kernel/$SOC/$REPO_BASE/ 2>/dev/null
chmod u+w $BUILTIN/kernel/$SOC/$REPO_BASE/ 2>/dev/null
ln -sf $VENDOR_TBE/kernel/$SOC/$OP_NAME $BUILTIN/kernel/$SOC/$REPO_BASE/$OP_NAME 2>/dev/null
echo "  4a kernel binary: $(ls -d $BUILTIN/kernel/$SOC/$REPO_BASE/$OP_NAME 2>/dev/null && echo OK || echo FAIL)"

# 4b. kernel config json
mkdir -p $BUILTIN/kernel/config/$SOC/$REPO_BASE/ 2>/dev/null
chmod u+w $BUILTIN/kernel/config/$SOC/$REPO_BASE/ 2>/dev/null
cp -f $VENDOR_TBE/kernel/config/$SOC/${OP_NAME}_apt.json $BUILTIN/kernel/config/$SOC/$REPO_BASE/ 2>/dev/null
echo "  4b kernel config: $(ls $BUILTIN/kernel/config/$SOC/$REPO_BASE/${OP_NAME}_apt.json 2>/dev/null && echo OK || echo FAIL)"

# 4c. dynamic impl
mkdir -p $BUILTIN/impl/$REPO_BASE/dynamic/ 2>/dev/null
chmod u+w $BUILTIN/impl/$REPO_BASE/dynamic/ 2>/dev/null
ln -sf $VENDOR_TBE/${VENDOR_NAME}_impl/dynamic/${OP_NAME}_apt.py $BUILTIN/impl/$REPO_BASE/dynamic/ 2>/dev/null
echo "  4c dynamic impl: $(ls $BUILTIN/impl/$REPO_BASE/dynamic/${OP_NAME}_apt.py 2>/dev/null && echo OK || echo FAIL)"

# 4d. ascendc 源码
mkdir -p $BUILTIN/impl/$REPO_BASE/ascendc/ 2>/dev/null
chmod u+w $BUILTIN/impl/$REPO_BASE/ascendc/ 2>/dev/null
ln -sf $VENDOR_TBE/${VENDOR_NAME}_impl/ascendc/$OP_NAME $BUILTIN/impl/$REPO_BASE/ascendc/ 2>/dev/null
echo "  4d ascendc src: $(ls -d $BUILTIN/impl/$REPO_BASE/ascendc/$OP_NAME 2>/dev/null && echo OK || echo FAIL)"

# ============ Step 5: 注册 binary_info_config.json ============
echo "[Step 5] 注册 binary_info_config.json"

export CANN_HOME SOC VENDOR_NAME OP_NAME OP_CLASS REPO_BASE
python3 - <<'PYEOF'
import json, os

CANN_HOME    = os.environ["CANN_HOME"]
SOC          = os.environ["SOC"]
VENDOR_NAME  = os.environ["VENDOR_NAME"]
OP_NAME      = os.environ["OP_NAME"]
OP_CLASS     = os.environ["OP_CLASS"]
REPO_BASE    = os.environ["REPO_BASE"]

BUILTIN    = f"{CANN_HOME}/opp/built-in/op_impl/ai_core/tbe"
VENDOR_TBE = f"{CANN_HOME}/opp/vendors/{VENDOR_NAME}/op_impl/ai_core/tbe"

config_path = f"{BUILTIN}/kernel/config/{SOC}/{REPO_BASE}/binary_info_config.json"
os.chmod(config_path, 0o644) if os.path.exists(config_path) else None
apt_path    = f"{VENDOR_TBE}/kernel/config/{SOC}/{OP_NAME}_apt.json"

if not os.path.exists(config_path):
    print(f"  WARN: {config_path} not found, creating new")
    config = {}
else:
    with open(config_path) as f:
        config = json.load(f)

if not os.path.exists(apt_path):
    print(f"  ERROR: {apt_path} not found")
    exit(1)

with open(apt_path) as f:
    apt = json.load(f)

binary_list = []
for item in apt["binList"]:
    sk = item.get("simplifiedKey", [])
    jp = item["binInfo"]["jsonFilePath"]
    binary_list.append({
        "coreType": 2,
        "simplifiedKey": sk,
        "binPath": jp.replace(".json", ".o"),
        "jsonPath": jp
    })

# params 按本算子的 _def.cpp 定义
config[OP_CLASS] = {
    "dynamicRankSupport": True,
    "simplifiedKeyMode": 0,
    "optionalInputMode": "gen_placeholder",
    "optionalOutputMode": "gen_placeholder",
    "params": {
        "inputs": [
            {"name": "x", "index": 0, "paramType": "required"},
            {"name": "gamma", "index": 1, "paramType": "required"},
            {"name": "smooth_scale", "index": 2, "paramType": "optional"}
        ],
        "outputs": [
            {"name": "y", "index": 0, "paramType": "required"},
            {"name": "mxscale", "index": 1, "paramType": "required"}
        ],
        "attrs": [
            {"name": "epsilon"},
            {"name": "scale_alg"},
            {"name": "round_mode"},
            {"name": "dst_type"}
        ]
    },
    "binaryList": binary_list
}

with open(config_path, 'w') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
print(f"  Added {OP_CLASS} with {len(binary_list)} binary entries to {config_path}")
PYEOF

# ============ Step 6: 跑 TTK ============
echo ""
echo "=========================================="
echo "Running TTK"
echo "=========================================="
echo "CSV:    $CSV"
echo "Result: $RESULT_CSV"
echo "Log:    $LOG_FILE"

cd $TTK_DIR
source $CANN_HOME/set_env.sh 2>/dev/null
source $CANN_HOME/aarch64-linux/bin/setenv.bash 2>/dev/null
source $CANN_HOME/vendors/$VENDOR_NAME/bin/set_env.bash 2>/dev/null
export ASCEND_ROOT=$CANN_HOME
export ASCEND_OPP_KERNEL_PATH=$ASCEND_ROOT

TTK_CMD="bash run.sh $CSV $RESULT_CSV -b=release -s=false -d=false -c=false --1982model --warmup=false --dump-on-fail"

if [ -n "${1:-}" ]; then
    TTK_CMD="$TTK_CMD -t $1"
fi

echo "Command: $TTK_CMD"
echo ""

$TTK_CMD 2>&1 | tee "$LOG_FILE"
rc=${PIPESTATUS[0]}

echo ""
echo "=========================================="
echo "TTK Exit Code: $rc"
echo "=========================================="

# 输出结果摘要
if [ -f "$RESULT_CSV" ]; then
    echo ""
    echo "Per-case results:"
    python3 -c "
import csv
with open('$RESULT_CSV') as f:
    reader = csv.DictReader(f)
    for row in reader:
        name = row.get('testcase_name', '?')
        bin_prec = row.get('bin_precision', '?')
        prec_status = row.get('precision_status', '?')
        perf = row.get('bin_perf_us', '?')
        print(f'  {name}: precision={bin_prec}, status={prec_status}, perf={perf}us')
" 2>/dev/null || echo "  (无法解析结果 CSV)"
else
    echo "WARNING: 未生成结果 CSV"
fi

echo ""
echo "--- Log tail ---"
tail -30 "$LOG_FILE"
