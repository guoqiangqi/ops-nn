#!/bin/bash
# Reproducible ATK runner for the experimental ApplyAdamD operator.
#   ./run_atk.sh accuracy            # kernel (NPU, deployed op via aclop single-op) vs cpu (fp32 golden)
#   ./run_atk.sh performance_device  # kernel device perf vs npu baseline (perf may be N/A if no baseline)
# Prereqs (see docs/atk-report.md):
#   * experimental custom_nn package installed to a writable opp and ASCEND_CUSTOM_OPP_PATH pointed at it.
#   * ATK >= 26.4 in the active python env.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
TASK="${1:-accuracy}"; shift || true

# --- CANN + custom-op env ---
source /usr/local/Ascend/cann-9.0.0/set_env.sh >/dev/null 2>&1 || true
export ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.0.0
export ASCEND_OPP_PATH=$ASCEND_HOME_PATH/opp
# experimental custom ApplyAdamD (writable install) — makes the custom op dispatchable via aclop
if [ -f /home/zhj-container/aad_custom_opp/vendors/custom_nn/bin/set_env.bash ]; then
  source /home/zhj-container/aad_custom_opp/vendors/custom_nn/bin/set_env.bash >/dev/null 2>&1 || true
fi

# --- TF shadow ---
# ATK eagerly imports atb_backend -> tensorflow at startup; TF coexisting with torch_npu segfaults
# this box. ApplyAdamD has no TF/ATB path, so we shadow `tensorflow` to a clean ImportError.
export PYTHONPATH="$HERE/_shadow:$PYTHONPATH"

if [ "$TASK" = "performance_device" ] || [ "$TASK" = "performance_e2e" ]; then
  export ATK_BIND_CPU_TYPE=2
  atk node --backend kernel --devices 0 \
      node --backend npu --devices 1 \
      task -c "$HERE/atk_ApplyAdamD.json" -p "$HERE/executor_ApplyAdamD.py" --task "$TASK" "$@"
else
  atk node --backend kernel --devices 0 \
      node --backend cpu \
      task -c "$HERE/atk_ApplyAdamD.json" -p "$HERE/executor_ApplyAdamD.py" --task "$TASK" "$@"
fi
