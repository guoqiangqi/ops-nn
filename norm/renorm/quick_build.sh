#!/bin/bash
# quick_build.sh — renorm kernel 快速编译脚本
# 4 个功能：1.复制kernel源码到build目录 2.执行opc编译 3.检查二进制文件 4.复制到build_out并安装
# 用法: bash quick_build.sh [fp32|fp16|bf16|all]

set -e
SRC_DIR=/opt/rrh/code/ops-nn
BUILD_DIR=$SRC_DIR/build/binary/ascend910b
BUILD_OUT=$SRC_DIR/build_out
KERNEL_DEST=$BUILD_OUT/opp/vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend910b/renorm

source /opt/rrh/zhengbao/0609/ascend-toolkit/set_env.sh
export ASCEND_GLOBAL_LOG_LEVEL=3

# 1. 复制 kernel 源码到 build 目录
mkdir -p $BUILD_DIR/src/arch35/common
cp -r $SRC_DIR/norm/renorm/op_kernel/* $BUILD_DIR/src/

OPC_SRC=$BUILD_DIR/src/renorm.py
export BUILD_KERNEL_SRC=$BUILD_DIR/src/renorm.cpp
OUTPUT_DIR=/tmp/renorm_opc_out
mkdir -p $OUTPUT_DIR

TARGET=${1:-all}

# 2-4: 编译 + 检查 + 复制到 build_out 并安装
compile_one() {
    local DTYPE=$1
    local PARAM_JSON=$2
    local BIN_NAME=$3
    echo "[INFO] Compiling $DTYPE..."
    rm -rf $OUTPUT_DIR/*
    opc $OPC_SRC --main_func=renorm --input_param=$PARAM_JSON --soc_version=Ascend910B1 --output=$OUTPUT_DIR --impl_mode=high_performance --op_mode=dynamic --simplified_key_mode=0
    # 3. 检查二进制文件
    if [ ! -f "$OUTPUT_DIR/${BIN_NAME}.o" ] || [ ! -f "$OUTPUT_DIR/${BIN_NAME}.json" ]; then
        echo "[ERROR] $DTYPE binary not generated!"
        ls -la $OUTPUT_DIR/
        exit 1
    fi
    # 4. 复制到 build_out 打包目录
    mkdir -p $KERNEL_DEST
    cp $OUTPUT_DIR/${BIN_NAME}.o $KERNEL_DEST/
    cp $OUTPUT_DIR/${BIN_NAME}.json $KERNEL_DEST/
    echo "[OK] $DTYPE kernel copied to build_out"
}

if [ "$TARGET" == "fp32" ] || [ "$TARGET" == "all" ]; then
    compile_one fp32 $BUILD_DIR/gen/renorm/Renorm_1256fb427252eee2462eaada54e75499_param.json Renorm_1256fb427252eee2462eaada54e75499
fi
if [ "$TARGET" == "fp16" ] || [ "$TARGET" == "all" ]; then
    compile_one fp16 $BUILD_DIR/gen/renorm/Renorm_dda2f6716e52355cb0d94d7dbc514d84_param.json Renorm_dda2f6716e52355cb0d94d7dbc514d84
fi
if [ "$TARGET" == "bf16" ] || [ "$TARGET" == "all" ]; then
    compile_one bf16 $BUILD_DIR/gen/renorm/Renorm_9b7966e936873ea64320fa5b115c7b56_param.json Renorm_9b7966e936873ea64320fa5b115c7b56
fi

# 安装到 CANN vendor 目录
cd $BUILD_OUT
unset ASCEND_CUSTOM_OPP_PATH
./cann-ops-nn-custom_linux-aarch64.run --force 2>&1 | tail -3

echo "[DONE] Quick build + install completed."
