#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -e

COMPILED_OPS=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --ops=*)
      COMPILED_OPS=${1#*=}
      ;;
  esac
  shift
done

echo "=== Check environment ==="
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')
PYTHON_MAJOR=$(python3 -c 'import sys; print(sys.version_info.major)')
PYTHON_MINOR=$(python3 -c 'import sys; print(sys.version_info.minor)')
if [ "$PYTHON_MAJOR" -lt 3 ] || [ "$PYTHON_MAJOR" -eq 3 -a "$PYTHON_MINOR" -lt 8 ]; then
    echo "Error: Python version must be >= 3.8"
    exit 1
fi
echo "Python version: $PYTHON_MAJOR.$PYTHON_MINOR"

TORCH_VERSION=$(python3 -c 'import torch; print(torch.__version__)')
TORCH_MAJOR=$(echo "$TORCH_VERSION" | cut -d. -f1 | sed 's/[^0-9]//g')
TORCH_MINOR=$(echo "$TORCH_VERSION" | cut -d. -f2 | sed 's/[^0-9]//g')
if [ "$TORCH_MAJOR" -lt 2 ] || [ "$TORCH_MAJOR" -eq 2 -a "$TORCH_MINOR" -lt 6 ]; then
    echo "Error: PyTorch version must be >= 2.6"
    exit 1
fi
echo "PyTorch version: $TORCH_VERSION"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPS_NN_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
EXPERIMENTAL_DIR="$OPS_NN_DIR/experimental"
EXPERIMENTAL_TMP_DIR="$SCRIPT_DIR/experimental_tmp"
ASCEND_OPS_DIR="$SCRIPT_DIR/ascend_ops"
ASCEND_OPS_TMP_DIR="$SCRIPT_DIR/tmp"
BUILD_OUT_DIR="$OPS_NN_DIR/build_out"

echo "=== Copy experimental files to experimental_tmp ==="
rm -rf "$EXPERIMENTAL_TMP_DIR"
mkdir -p "$EXPERIMENTAL_TMP_DIR"

if [ -n "$COMPILED_OPS" ]; then
  echo "=== Copy specified ops: $COMPILED_OPS ==="
  for op in ${COMPILED_OPS//,/ }; do
    found=false
    for category_dir in "$EXPERIMENTAL_DIR"/*/; do
      category_name=$(basename "$category_dir")
      if [ -d "$category_dir$op" ]; then
        mkdir -p "$EXPERIMENTAL_TMP_DIR/$category_name"
        cp -r "$category_dir$op" "$EXPERIMENTAL_TMP_DIR/$category_name/"
        found=true
        break
      fi
    done
    if [ "$found" = false ]; then
      echo "Warning: $op not found in $EXPERIMENTAL_DIR, skipping"
    fi
  done
else
  echo "=== Copy all experimental ops ==="
  cp -r "$EXPERIMENTAL_DIR"/* "$EXPERIMENTAL_TMP_DIR/"
fi

echo "=== Copy python files to ascend_ops ==="
rm -rf "$ASCEND_OPS_TMP_DIR"
mkdir -p "$ASCEND_OPS_TMP_DIR"
if [ -f "$ASCEND_OPS_DIR/__init__.py" ]; then
    cp "$ASCEND_OPS_DIR/__init__.py" "$ASCEND_OPS_TMP_DIR/__init__.py.backup"
fi
if [ -f "$ASCEND_OPS_DIR/ops.py" ]; then
    cp "$ASCEND_OPS_DIR/ops.py" "$ASCEND_OPS_TMP_DIR/ops.py.backup"
fi

for python_dir in "$EXPERIMENTAL_TMP_DIR"/*/*/src/python; do
    if [ -d "$python_dir" ] && [ -n "$(ls -A "$python_dir" 2>/dev/null)" ]; then
        cp -r "$python_dir"/* "$ASCEND_OPS_DIR/"
    fi
done

echo "=== Build project ==="
echo "=== Clean ==="
cd "$SCRIPT_DIR"
python3 setup.py clean

echo "=== Build wheel ==="
python3 -m build --wheel --no-isolation

echo "=== Move wheel to build_out ==="
mkdir -p "$BUILD_OUT_DIR"
mv "$SCRIPT_DIR/dist/"*.whl "$BUILD_OUT_DIR/"

echo "=== Clean up temporary directory ==="
rm -rf "$EXPERIMENTAL_TMP_DIR"
rm -rf "$ASCEND_OPS_DIR"/*.py
if [ -f "$ASCEND_OPS_TMP_DIR/__init__.py.backup" ]; then
    cp "$ASCEND_OPS_TMP_DIR/__init__.py.backup" "$ASCEND_OPS_DIR/__init__.py"
    rm "$ASCEND_OPS_TMP_DIR/__init__.py.backup"
fi
if [ -f "$ASCEND_OPS_TMP_DIR/ops.py.backup" ]; then
    cp "$ASCEND_OPS_TMP_DIR/ops.py.backup" "$ASCEND_OPS_DIR/ops.py"
    rm "$ASCEND_OPS_TMP_DIR/ops.py.backup"
fi
if [ -d "$ASCEND_OPS_TMP_DIR" ]; then
    rm -rf "$ASCEND_OPS_TMP_DIR"
fi

echo "=== Build completed successfully ==="