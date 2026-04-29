# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(elu_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/arch35/elu_tiling_arch35.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/elu_infershape.cpp
        )
    AddOpTestCase(elu_apt "ascend950pr_9599" "-DDTYPE_X=half" "${elu_tiling_files}")
endif()