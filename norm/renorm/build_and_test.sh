#!/bin/bash
# Renorm 编译验证脚本 - 在远程NPU机器上执行
# 使用: bash build_and_test.sh

set -e

echo "=== Renorm 编译验证 ==="

# 环境初始化
conda activate rrh
source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn
export LD_LIBRARY_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}

cd /opt/rrh/code/ops-nn

# 全量编译
echo "=== 开始全量编译 ==="
rm -rf build build_out
bash build.sh --ops=renorm --soc=ascend910b -j8 --pkg 2>&1 | tail -50

# 检查编译结果
if [ $? -eq 0 ]; then
    echo "=== 编译成功 ==="
else
    echo "=== 编译失败 ==="
    exit 1
fi

# 安装
echo "=== 安装 ==="
cd build_out
unset ASCEND_CUSTOM_OPP_PATH
./cann-ops-nn-custom_linux-aarch64.run --force 2>&1 | tail -10

# 精度验证
echo "=== 精度验证 ==="
cd /opt/rrh/code/ops-nn/norm/renorm
source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn
export LD_LIBRARY_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}

python3 tests/test_renorm_all.py 2>&1

echo "=== 完成 ==="
