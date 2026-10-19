# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_kernel_sources(
    KERNEL_SRC conv2d_demo.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
    # tbe's ccec.py adds no aicore stack flags for ascend950 (910B gets 32768); keep the kernel
    # stack explicit here. See README "已知问题" for the runtime stack-mapping caveat.
    OPTIONS "-mllvm -cce-aicore-stack-size=32768" "-mllvm -cce-aicore-function-stack-size=32768" "-mllvm -cce-aicore-addr-transform" "--cce-no-dcache-flush"
)
