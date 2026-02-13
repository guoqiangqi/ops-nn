#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# tilting key校验脚本

set -e

usage() {
  echo "用法: $0 --ops=<op_name> --tiling_key=<key1,key2,...> --ops_dir=<path_to_ops>"
  echo "示例: $0 --ops=mat_mul_v3 --tiling_key=API_LEVEL,A_TRANS --ops_dir=/path/to/ops"
}

OPS_NAME=""
TILING_KEYS=""
OPS_DIR=""

while [ $# -gt 0 ]; do
  case "$1" in
    --ops=*)
      OPS_NAME="${1#*=}"
      ;;
    --tiling_key=*)
      TILING_KEYS="${1#*=}"
      ;;
    --ops_dir=*)
      OPS_DIR="${1#*=}"
      ;;
    *)
      echo "未知参数: $1"
      usage
      exit 1
      ;;
  esac
  shift
done

if [ -z "$OPS_NAME" ] || [ -z "$OPS_DIR" ]; then
  echo "错误: 必须提供 --ops 和 --ops_dir 参数"
  usage
  exit 1
fi

MAPPING_FILE="$(dirname "$0")/op_mapping.json"
PARSER_SCRIPT="$(dirname "$0")/parse_tiling_keys.py"

if [ ! -f "$MAPPING_FILE" ]; then
  echo "错误: 映射文件不存在: $MAPPING_FILE"
  exit 1
fi

if [ ! -f "$PARSER_SCRIPT" ]; then
  echo "错误: 解析脚本不存在: $PARSER_SCRIPT"
  exit 1
fi

if [ ! -d "$OPS_DIR" ]; then
  echo "错误: ops目录不存在: $OPS_DIR"
  exit 1
fi

echo "开始校验tiling key..."

if [ -n "$TILING_KEYS" ]; then
  validation_result=$(python3 "$PARSER_SCRIPT" "$OPS_NAME" "$OPS_DIR" "$MAPPING_FILE" "$TILING_KEYS" 2>&1)
  validation_exit_code=$?

  if [ $validation_exit_code -ne 0 ]; then
    echo "错误: $validation_result"
    exit 1
  else
    echo "$validation_result"
  fi
else
  echo "未提供tiling_key参数，仅显示可用参数"
  python3 "$PARSER_SCRIPT" "$OPS_NAME" "$OPS_DIR" "$MAPPING_FILE"
fi

echo "tiling key校验完成"