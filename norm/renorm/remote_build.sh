#!/bin/bash
# Renorm 远程编译验证脚本
# 通过 SSH 在远程 NPU 机器上执行编译和测试

REMOTE_HOST="npu_user1@192.168.13.241"
REMOTE_PASS="KEueOcOerriTg61y"
REMOTE_CMD='
cd /opt/rrh/code/ops-nn
source /home/npu_user1/r00858213/zhengbao/0625/cann/set_env.sh
conda activate rrh

echo "=== 开始全量编译 ==="
rm -rf build build_out
bash build.sh --ops=renorm --soc=ascend910b -j8 --pkg 2>&1 | tail -80

if [ $? -ne 0 ]; then
    echo "=== 编译失败 ==="
    exit 1
fi

echo "=== 编译成功，开始安装 ==="
cd build_out
unset ASCEND_CUSTOM_OPP_PATH
./cann-ops-nn-custom_linux-aarch64.run --force 2>&1 | tail -10

echo "=== 安装完成，开始精度验证 ==="
cd /opt/rrh/code/ops-nn/norm/renorm
source /home/npu_user1/r00858213/zhengbao/0625/cann/set_env.sh
export ASCEND_CUSTOM_OPP_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn
export LD_LIBRARY_PATH=/opt/rrh/zhengbao/0609/cann-9.1.0/opp/vendors/custom_nn/op_api/lib/:${LD_LIBRARY_PATH}

python3 tests/test_renorm_all.py 2>&1

echo "=== 验证完成 ==="
'

# 使用 expect 自动输入密码
expect -c "
spawn ssh -o StrictHostKeyChecking=no $REMOTE_HOST \"$REMOTE_CMD\"
expect {
    \"password:\" { send \"$REMOTE_PASS\r\"; exp_continue }
    eof
}
"
