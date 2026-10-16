# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(mlp_symmetric_matmul "ascend910B1" "")

    # UT supplies its own single-core test entry instantiated from the kernel headers. Do not compile the
    # copied production entry into the same CPU-simulator target, otherwise TmSim would launch AIV
    # processes for the Cube/MIX production metadata.
    set(mlp_symmetric_matmul_copied_kernel
        ${ASCEND_KERNEL_SRC_DST}/mlp_symmetric_matmul/mlp_symmetric_matmul.cpp)
    set_source_files_properties(${mlp_symmetric_matmul_copied_kernel} PROPERTIES HEADER_FILE_ONLY TRUE)
endif()
