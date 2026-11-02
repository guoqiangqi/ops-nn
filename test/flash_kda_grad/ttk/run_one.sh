#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# flash_kda_grad × ttk —— 同缓存对比 + L2 误差比（一条命令）
#
# golden  = CPU FP32 逐 token 递推后 autograd
# 判据    = ttk 自带 cross_check，level 由 spec.py 声明为 L2
# 三方    = 同机 CPU（xpu-server），没起会自动拉起
#
# 用法：
#   bash run_one.sh                        # 5 条用例全跑
#   bash run_one.sh -t bnsd_s130           # 只跑一条（后续参数透传给 ttk）
#   KDA_DEVICES=0,1 bash run_one.sh        # device 0 恢复后再放开
#   KDA_OUT=/tmp/l2.csv bash run_one.sh    # 结果换路径

export KDA_ROOT=${KDA_ROOT:-/home/c00947324/CODE/cannbot-dsl_1883}
export KDA_ASSETS=${KDA_ROOT}/test/flash_kda_grad/ttk
export KDA_CASES=${KDA_CASES:-${KDA_ASSETS}/cases/cases_bnsd.csv}
export KDA_OUT=${KDA_OUT:-$(pwd)/findbug.csv}
export KDA_DEVICES=${KDA_DEVICES:-1}      # device 0 当前异常（TsdOpen failed），先只用 1
export KDA_SEED=${KDA_SEED:-20261027}     # 固定 seed：同 CSV 可复现同一份输入，否则每次随机、比值抖动

export PATH=/opt/conda/envs/wk_py312/bin:$PATH     # 唯一带 torch/torch_npu 的 python
source /usr/local/Ascend/cann/set_env.sh           # 不 source：torch 导入 / xpu-server 子进程都会失败
export PYTHONPATH=${KDA_ASSETS}:${PYTHONPATH:-}

# ttk 根：优先 /root/ttk-tool（CODE 目录下的副本被清理过）
if [ -d /root/ttk-tool/ttk ]; then TTK_REPO=/root/ttk-tool; else TTK_REPO=/home/c00947324/CODE/ops-test-kit; fi
cd "${TTK_REPO}" || exit 2

# cross_check 需要三方服务（同机 CPU 即可）；端口不通就起一个
if ! (exec 3<>/dev/tcp/127.0.0.1/9090) 2>/dev/null; then
    echo "[xpu] 启动 xpu-server 127.0.0.1:9090"
    setsid nohup python3 -m ttk.remote.server.xpu_server --port 9090 \
        > /tmp/xpu_9090.log 2>&1 < /dev/null &
    sleep 8
fi

python3 -m ttk e2e \
  -i "${KDA_CASES}" \
  --plugin "${KDA_ASSETS}/flash_kda_grad_ttk/spec.py" \
  --config "${KDA_ASSETS}/ttk.conf.yaml" \
  --devices "${KDA_DEVICES}" \
  --pc 1 \
  --proc-no-reuse \
  --proc-timeout 3000 \
  --warmup=false \
  --run 1 \
  --seed "${KDA_SEED}" \
  -o "${KDA_OUT}" \
  "$@"
