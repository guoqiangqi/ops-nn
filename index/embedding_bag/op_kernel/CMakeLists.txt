# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# A5(arch35) 使用 arch35 目录下的 embedding_bag_apt.cpp 作为 kernel 入口（不含 GatherDMA，
# GatherParams/GatherDataCopy 为 arch92 专属 API，在 950 上编译不过）
add_kernel_sources(
    KERNEL_SRC arch35/embedding_bag_apt.cpp
    COMPUTE_UNITS ascend310p ascend910 ascend910_93 ascend910b kirinx90 kirin9030 ascend950 ascend350
)
# A6(arch92) 使用 arch92 目录下的入口，复用 arch35 公共实现并启用 GatherDMA（tiling key 210/211）
add_kernel_sources(
    KERNEL_SRC arch92/embedding_bag_apt.cpp
    COMPUTE_UNITS ascend960dt
)
