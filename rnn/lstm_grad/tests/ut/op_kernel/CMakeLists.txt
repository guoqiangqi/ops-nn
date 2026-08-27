# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# The compile options are NOT optional and NOT a tuning knob: the pair asserts AIC:AIV == 2, matching
# the KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2) line in the kernel entry and the OPTIONS in
# op_kernel/CMakeLists.txt. Without them the L0C -> UB drain no-ops and the UB -> L1 feedback degrades
# to a GM round trip, so the kernel under test would not be the kernel that ships.
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # `lstm` is named as a DEPENDENCY so that its kernel sources are staged next to this operator's:
    # the shared cube / vector / sync helpers live in rnn/lstm/op_kernel/arch35 and are reached from
    # the staged layout, the same arrangement rnn/dynamic_rnnv2 has with rnn/dynamic_rnn.
    # The test fills TilingData by calling the host pickers directly -- header only, so no tiling
    # translation unit is needed.
    AddOpTestCase(lstm_grad "ascend950pr_9599" "-DENABLE_CV_COMM_VIA_SSBUF=1 -D__MIX_CORE_AIC_RATION__=2"
                  lstm)
endif()
