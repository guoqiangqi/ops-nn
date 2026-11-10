#!/bin/bash
# device 环境执行 add_demo: 复用 STL bundle 的运行时(lib/platform_config), 与 STL 完全同栈
# 用法: ./run_device.sh [add_demo路径] [bundle路径] [device_id]
#   add_demo 路径默认 ./build/add_demo (从跳板机拷来的 aarch64 可执行)
#   bundle  路径默认 ../bundle (即 STL 移植包)
set -e

DEMO="${1:-./build/add_demo}"
BUNDLE="${2:-../bundle}"
DEV="${3:-0}"

BUNDLE="$(cd "$BUNDLE" && pwd)"
export ASCEND_HOME_PATH="$BUNDLE"
export ASCEND_OPP_PATH="$BUNDLE/opp"
export LD_LIBRARY_PATH="$BUNDLE/lib:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver"

exec "$DEMO" "$DEV"
