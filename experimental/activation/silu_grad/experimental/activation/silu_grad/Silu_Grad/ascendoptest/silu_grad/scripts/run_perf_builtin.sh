#!/usr/bin/env bash
set -euo pipefail

# 直接写死绝对路径
SUITE_DIR="/root/wzy/Silu_Grad/Silu_Grad/ascendoptest/silu_grad"
ASCENDOPTEST_DIR="/root/wzy/Silu_Grad/Silu_Grad/ascendoptest"

VENDORS_DIR="/usr/local/Ascend/ascend-toolkit/latest/opp/vendors"
CUSTOMIZE_DIR="${VENDORS_DIR}/customize"
CUSTOMIZE_BACKUP_DIR="${VENDORS_DIR}/customize.__builtin_perf_backup__"

restore_customize_dir() {
  if [[ -d "${CUSTOMIZE_BACKUP_DIR}" && ! -e "${CUSTOMIZE_DIR}" ]]; then
    mv "${CUSTOMIZE_BACKUP_DIR}" "${CUSTOMIZE_DIR}"
  fi
}
trap restore_customize_dir EXIT

if [[ -e "${CUSTOMIZE_BACKUP_DIR}" ]]; then
  echo "Found stale builtin perf backup: ${CUSTOMIZE_BACKUP_DIR}" >&2
  exit 1
fi

if [[ -d "${CUSTOMIZE_DIR}" ]]; then
  echo "Temporarily hiding deployed custom OPP to force builtin TBE baseline..."
  mv "${CUSTOMIZE_DIR}" "${CUSTOMIZE_BACKUP_DIR}"
fi

# 生成测试用例
python3 "${SUITE_DIR}/scripts/gen_silu_grad_cases.py"

# 确保 builtin 用例文件存在
if [ ! -f "${SUITE_DIR}/cases/silu_backward_builtin_cases.json" ]; then
    cp "${SUITE_DIR}/cases/silu_grad_custom_cases.json" "${SUITE_DIR}/cases/silu_backward_builtin_cases.json"
fi

# 确保 prototype 文件存在
if [ ! -f "${SUITE_DIR}/prototypes/silu_backward_builtin.json" ]; then
    cat > "${SUITE_DIR}/prototypes/silu_backward_builtin.json" << 'JSONEOF'
[
  {
    "op": "SiluGrad",
    "input_desc": [
      {
        "name": "dy",
        "param_type": "required",
        "format": ["ND"],
        "type": ["float16", "float32", "bf16"]
      },
      {
        "name": "x",
        "param_type": "required",
        "format": ["ND"],
        "type": ["float16", "float32", "bf16"]
      }
    ],
    "output_desc": [
      {
        "name": "dx",
        "param_type": "required",
        "format": ["ND"],
        "type": ["float16", "float32", "bf16"]
      }
    ]
  }
]
JSONEOF
fi

# 运行内置算子性能测试
python3 "${ASCENDOPTEST_DIR}/run_test.py" \
  -i "${SUITE_DIR}/prototypes/silu_backward_builtin.json" \
  -c "${SUITE_DIR}/cases/silu_backward_builtin_cases.json" \
  -a "${SUITE_DIR}/aclnn_builtin_perf" \
  --op-type builtin \
  --msprof \
  --op \
  -d "${SUITE_DIR}/prof/builtin" \
  -k SiluGrad \
  --build