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

set -e
S=$1; OP=$2; OUT=$3
G=$S/es_nn_build/generated_code
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CANN=${CANN_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.3.0}}
python3 "$HERE/prune_es_gen.py" --gen-dir $G --op $OP >/dev/null
/usr/bin/c++ -D_GLIBCXX_USE_CXX11_ABI=0 \
  -I$G -I$S/es_packages/include/es_nn -I$CANN/include/ge -I$CANN/include/external -isystem $CANN/include \
  -O2 -Wall -Wextra -fno-common -fPIC -fstack-protector-all -std=c++17 \
  -Wno-free-nonheap-object -Wno-error=deprecated-declarations -Wformat-signedness \
  -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack -s -shared -Wl,-soname,libes_nn.so \
  -o "$OUT" $G/es_nn_all_in_one.cpp \
  -L$CANN/lib64 $CANN/lib64/libeager_style_graph_builder_base.so $CANN/lib64/libc_sec.so
echo "[es-regen] $OUT"
