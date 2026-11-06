# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# A5(regbase 系)芯片走 arch35 独立实现入口(共享 scatter_list.cpp 的入口已按
# __NPU_ARCH__==3510 编译期让位); 其余芯片默认编译共享入口
add_kernel_sources(
    KERNEL_SRC arch35/scatter_list.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
)
