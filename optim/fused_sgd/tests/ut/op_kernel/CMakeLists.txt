# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# Two SoC targets. Each build only compiles the SoC matching ASCEND_COMPUTE_UNIT,
# so the base (A2/A3, arch22) and arch35 (A5) kernel UT never collide.
#   - ascend910B1 (arch22): base test_fused_sgd.cpp drives the extern "C" entry with a
#     fixed DTYPE_X (A2/A3 golden-compare UT, unchanged).
#   - ascend950pr_9599 (arch35 / DAV_3510): MULTI_KERNEL_TARGET picks up only
#     arch35/test_fused_sgd.cpp, which drives dtype via a local template wrapper
#     (fp32/fp16/bf16 in one TU) — matches the optim-sibling apply_ftrl / quant_batch_matmul_v3
#     precedent for compile-time-dtype-routed RegBase kernels.
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(fused_sgd "ascend910B1" "-DDTYPE_X=float")
    AddOpTestCase(fused_sgd "ascend950pr_9599" "" "MULTI_KERNEL_TARGET")
endif()
