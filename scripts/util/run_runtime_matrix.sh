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
# 全量运行期校验：对清单中的每个算子，跑两种依赖场景。
#
#   场景 L（本地依赖）：默认 ASCEND_OPP_PATH，本地 CANN 的算子可见；
#                       只把 A 的自包含包挂到 ASCEND_CUSTOM_OPP_PATH。
#                       —— 验证"依赖在本地 CANN 存在时 A 能调用成功"。
#   场景 C（自定义依赖）：额外把依赖算子的自包含包（vendor 名 xxx）也挂上；
#                       —— 验证"依赖以自定义 vendor 安装时 A 能调用成功"。
#
# 用法：
#   run_runtime_matrix.sh --list <file "cat op"> --pkg-dir <results 目录> --out <输出目录> [--custom-deps <依赖包安装根>]
#
# 说明：
#   * 一个算子若无 test_aclnn_*.cpp 则回退 test_geir_*.cpp；两者都没有记为 NO_EXAMPLE；
#   * 每个算子的结果写入 <out>/<op>.json（含场景、示例类型、返回码、输出尾部）；
#   * 依赖包由调用方预先构建并安装到 <deps 安装根>/<dep>/install。
set -u

LIST=""
PKG_DIR=""
OUT=""
DEPS_ROOT=""
C=${CANN_HOME:-/usr/local/Ascend/cann-9.3.0}
REPO=""

while [ $# -gt 0 ]; do
  case "$1" in
    --list) LIST=$2; shift 2 ;;
    --pkg-dir) PKG_DIR=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --custom-deps) DEPS_ROOT=$2; shift 2 ;;
    --repo) REPO=$2; shift 2 ;;
    *) shift ;;
  esac
done

if [ -z "$LIST" ] || [ -z "$PKG_DIR" ] || [ -z "$OUT" ]; then
  echo "usage: run_runtime_matrix.sh --list <file> --pkg-dir <dir> --out <dir> [--custom-deps <dir>] [--repo <repo>]"
  exit 2
fi
[ -z "$REPO" ] && REPO=$(cd "$(dirname "$0")/../.." && pwd)
source "$C/set_env.sh" >/dev/null 2>&1 || true
mkdir -p "$OUT"

run_dep_direct() {
  dep=$1
  dep_vendor=$2
  EX=$(find "$REPO" -path "*/$dep/examples/*" -name "test_aclnn_*.cpp" 2>/dev/null | head -1)
  if [ -z "$EX" ]; then
    echo "{\"op\":\"$dep\",\"scenario\":\"C1\",\"result\":\"NO_EXAMPLE\"}" >> "$OUT/$dep.jsonl"
    return
  fi
  export ASCEND_CUSTOM_OPP_PATH="$dep_vendor"
  export LD_LIBRARY_PATH="$dep_vendor/op_api/lib:$C/lib64:${LD_LIBRARY_PATH:-}"
  BIN=/tmp/rt_dep_${dep}
  if ! g++ "$EX" -I "$dep_vendor/op_api/include" -I "$C/include" -I "$C/include/aclnnop" \
      -L "$dep_vendor/op_api/lib" -L "$C/lib64" \
      -lcust_opapi -lopapi_math -lacl_rt -lnnopbase -o "$BIN" 2>"$OUT/$dep.C1.compile.err"; then
    echo "{\"op\":\"$dep\",\"scenario\":\"C1\",\"result\":\"COMPILE_FAIL\"}" >> "$OUT/$dep.jsonl"
    return
  fi
  ( cd /tmp && timeout 300 "$BIN" >"$OUT/$dep.C1.out" 2>&1 )
  rc=$?
  res=RUN_FAIL
  [ $rc -eq 0 ] && res=RUN_PASS
  echo "{\"op\":\"$dep\",\"scenario\":\"C1\",\"rc\":$rc,\"result\":\"$res\"}" >> "$OUT/$dep.jsonl"
}


run_case() {
  op=$1; cat=$2; scenario=$3; extra_vendor=$4
  V=$(ls -d "$PKG_DIR"/$op/install/vendors/*_nn 2>/dev/null | head -1)
  if [ -z "$V" ]; then
    echo "{\"op\":\"$op\",\"cat\":\"$cat\",\"scenario\":\"$scenario\",\"result\":\"NO_PACKAGE\"}" >> "$OUT/$op.jsonl"
    return
  fi
  # 选择示例：优先 aclnn，其次 geir
  EX=$(find "$REPO/$cat/$op/examples" -name "test_aclnn_*.cpp" 2>/dev/null | head -1)
  MODE=aclnn
  if [ -z "$EX" ]; then
    EX=$(find "$REPO/$cat/$op/examples" -name "test_geir_*.cpp" 2>/dev/null | head -1)
    MODE=geir
  fi
  if [ -z "$EX" ]; then
    echo "{\"op\":\"$op\",\"cat\":\"$cat\",\"scenario\":\"$scenario\",\"result\":\"NO_EXAMPLE\"}" >> "$OUT/$op.jsonl"
    return
  fi

  CPATH="$V"
  [ -n "$extra_vendor" ] && CPATH="$V:$extra_vendor"
  export ASCEND_CUSTOM_OPP_PATH="$CPATH"
  export LD_LIBRARY_PATH="$V/op_api/lib:${extra_vendor:+$extra_vendor/op_api/lib:}$C/lib64:${LD_LIBRARY_PATH:-}"

  BIN=/tmp/rt_${op}_${scenario}
  if [ "$MODE" = "aclnn" ]; then
    g++ "$EX" -I "$V/op_api/include" -I "$C/include" -I "$C/include/aclnnop" \
        -L "$V/op_api/lib" -L "$C/lib64" \
        -lcust_opapi -lopapi_math -lacl_rt -lnnopbase -o "$BIN" 2>"$OUT/$op.$scenario.compile.err"
  else
    g++ "$EX" -I "$V/op_api/include" -I "$C/include" -I "$C/include/aclnnop" \
        -L "$C/lib64" -lgraph -lge_runner -lgraph_base -lge_compiler -lc_sec -lacl_rt -lnnopbase -o "$BIN" 2>"$OUT/$op.$scenario.compile.err"
  fi
  if [ $? -ne 0 ]; then
    echo "{\"op\":\"$op\",\"cat\":\"$cat\",\"scenario\":\"$scenario\",\"mode\":\"$MODE\",\"result\":\"COMPILE_FAIL\"}" >> "$OUT/$op.jsonl"
    return
  fi
  ( cd /tmp && timeout 300 "$BIN" >"$OUT/$op.$scenario.out" 2>&1 )
  rc=$?
  res=RUN_FAIL
  [ $rc -eq 0 ] && res=RUN_PASS
  echo "{\"op\":\"$op\",\"cat\":\"$cat\",\"scenario\":\"$scenario\",\"mode\":\"$MODE\",\"rc\":$rc,\"result\":\"$res\"}" >> "$OUT/$op.jsonl"
}

while read -r cat op; do
  [ -z "$op" ] && continue
  run_case "$op" "$cat" L ""

  # 场景 C：从 A 的包内保留的依赖目录里挑"一个"依赖算子，
  # 使用它自己独立打包（同样式自包含包）后安装出的 vendor 目录。
  if [ -n "$DEPS_ROOT" ]; then
    A_VENDOR=$(ls -d "$PKG_DIR"/$op/install/vendors/*_nn 2>/dev/null | head -1)
    DEP_NAME=""
    if [ -n "$A_VENDOR" ]; then
      for d in "$A_VENDOR"/op_impl/ai_core/tbe/*_impl/ascendc/*/; do
        [ -d "$d" ] || continue
        n=$(basename "$d")
        case "$n" in
          common|inc) continue ;;
        esac
        [ "$n" = "$op" ] && continue
        DEP_NAME="$n"
        break
      done
    fi
    if [ -z "$DEP_NAME" ]; then
      echo "{\"op\":\"$op\",\"cat\":\"$cat\",\"scenario\":\"C2\",\"result\":\"NO_DEPENDENCY\"}" >> "$OUT/$op.jsonl"
    else
      DEP_VENDOR=$(ls -d "$DEPS_ROOT/$DEP_NAME/install/vendors/"*_nn 2>/dev/null | head -1)
      if [ -z "$DEP_VENDOR" ] || [ ! -d "$DEP_VENDOR" ]; then
        echo "{\"op\":\"$op\",\"cat\":\"$cat\",\"scenario\":\"C2\",\"dep\":\"$DEP_NAME\",\"result\":\"NO_DEP_PACKAGE\"}" >> "$OUT/$op.jsonl"
      else
        # C1：直接调用依赖算子 B（验证 vendor B 本身可用）
        run_dep_direct "$DEP_NAME" "$DEP_VENDOR"
        # C2：调用 A，A 内部调用 B（验证 A + vendor B 组合可用）
        run_case "$op" "$cat" C2 "$DEP_VENDOR"
      fi
    fi
  fi
done < "$LIST"

echo "done: $(ls "$OUT"/*.jsonl 2>/dev/null | wc -l) ops in $OUT"
