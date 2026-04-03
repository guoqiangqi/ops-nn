#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -e

while [[ $# -gt 0 ]]; do
    case $1 in
    -l | --linker)
        linker=$2
        shift 2
        ;;
    *)
        break
        ;;
    esac
done

for arg in "$@"
do
    echo -n "${linker} -m aicorelinux -Ttext=0 ${arg} -o ${arg}"
    # template kernel text sections will be named as .text.<mangle> like .text._Z11hello_worldILi300EhEvT0_f
    # to remain consistent with none template kernels, merge them into .text
    ${linker} -m aicorelinux -Ttext=0 ${arg} -o ${arg}
done
