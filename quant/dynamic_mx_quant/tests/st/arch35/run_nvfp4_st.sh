#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
set -e
: "${WORK_DIR:?Set WORK_DIR to the current workflow directory}"
source "$WORK_DIR/运行环境.sh"
export WORK_DIR
export TMPDIR="$WORK_DIR/1-runtime/tmp" TMP="$WORK_DIR/1-runtime/tmp" TEMP="$WORK_DIR/1-runtime/tmp"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$WORK_DIR/1-runtime/cache" CCACHE_DIR="$WORK_DIR/1-runtime/cache/ccache"
export ASCEND_CACHE_PATH="$WORK_DIR/1-runtime/cache/ascend"
export ASCEND_PROCESS_LOG_PATH="$WORK_DIR/1-runtime/device-logs"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CCACHE_DIR" "$ASCEND_CACHE_PATH" "$ASCEND_PROCESS_LOG_PATH"
entry_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$PYTHON" "$entry_dir/../../assets/nvfp4_record.py" --st "$@"
