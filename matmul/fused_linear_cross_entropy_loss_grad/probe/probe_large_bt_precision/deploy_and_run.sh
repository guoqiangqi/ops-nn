#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details when using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# ============================================================================
# probe_large_bt_precision — 本地部署+远程执行封装
# 打包工程 → 经 npu_ssh 通道上传远程主机 /home/w30038782/（挂载进容器同路径）→ 容器内构建运行
# 用法（本地）：bash deploy_and_run.sh [build|run|all]
# ============================================================================
set -euo pipefail

PROJ_LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ_NAME="probe_large_bt_precision"
PROJ_REMOTE="/home/w30038782/${PROJ_NAME}"
MODE="${1:-all}"
SSH=/tmp/opencode/npu_ssh.sh

TMP=/tmp/opencode/${PROJ_NAME}
rm -rf "${TMP}"; mkdir -p "${TMP}"

# 1) 打包（排除 build/ 与 case 数据，仅源码+脚本）
TARBALL="${TMP}/${PROJ_NAME}.tgz"
tar -czf "${TARBALL}" -C "$(dirname "${PROJ_LOCAL}")" \
    --exclude="${PROJ_NAME}/build" \
    --exclude="${PROJ_NAME}/logs" \
    "${PROJ_NAME}"

# 2) 生成远程执行脚本：解码 tar → 容器内运行 run_container.sh
B64=$(base64 -w0 "${TARBALL}")
cat > "${TMP}/remote_run.sh" <<EOF
set -euo pipefail
cd /home/w30038782
rm -rf "${PROJ_NAME}"
echo '${B64}' | base64 -d | tar xzf -
docker exec w30038782 bash -c 'source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null; cd ${PROJ_REMOTE} && bash run_container.sh ${MODE}'
EOF

echo "=== upload + run (mode=${MODE}) ==="
bash "${SSH}" "${TMP}/remote_run.sh"
