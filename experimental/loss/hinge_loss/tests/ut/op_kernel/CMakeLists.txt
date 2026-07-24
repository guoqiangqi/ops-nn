# ----------------------------------------------------------------------------
# This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
# and is contributed to the CANN Open Software.
#
# Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
# All Rights Reserved.
#
# Authors (accounts):
# - Shi Xiangyang <@shi-xiangyang225>
# - Su Tonghua <@sutonghua>
#
# This program is free software: you can redistribute it and/or modify it.
# Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# See the LICENSE file at the root of the repository for the full text of the License.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(hinge_loss_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/hinge_loss_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/hinge_loss_infershape.cpp
    )
    AddOpTestCase(hinge_loss "ascend910B1" "-DDTYPE_PREDICT=float" "${hinge_loss_tiling_files}")
endif()
