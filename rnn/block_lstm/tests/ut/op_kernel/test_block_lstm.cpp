/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_block_lstm.cpp
 * \brief Kernel UT placeholder for BlockLstm (MIX_AIC_1_2).
 *
 * STATUS: intentionally SKIPped under the ICPU simulator.
 *
 * block_lstm synchronises its cube and vector halves with
 * CrossCoreWaitFlag/CrossCoreSetFlag (ffts_cross_core_sync) and grid
 * SyncAll<true>(). The ICPU simulator does not implement cross-core sync --
 * measured 2026-08-30: every case deadlocks at the first CubeWaitVec with
 * "[ffts_cross_core_sync] unsupported" in the npuchk logs, then hits the
 * 120 s per-case timeout. This is a simulator capability gap, not a kernel
 * defect.
 *
 * On-device numerics are fully covered elsewhere:
 *   - kernel-mode TTK:  cross_check L0, 212 fwd cases
 *   - GEIR-mode TTK:    cross_check L0, 212 fwd cases (release binary)
 *   - examples:         test_geir_block_lstm.cpp (graph mode, PASS)
 *
 * When the simulator gains ffts_cross_core_sync support, implement
 * RunBlockLstmCase() below (real TilingData via the host TilingFunc replica +
 * ICPU_RUN_KF + CPU golden compare) and drop the GTEST_SKIP().
 */

#include "gtest/gtest.h"

namespace {
class BlockLstmKernelUt : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(BlockLstmKernelUt, block_lstm_kernel_icpu_unsupported)
{
    GTEST_SKIP() << "ICPU simulator lacks ffts_cross_core_sync; MIX_AIC_1_2 kernel "
                    "deadlocks. On-device coverage: TTK kernel/GEIR suites (396 cases, "
                    "cross_check L0) + test_geir_block_lstm example. See file header.";
}
}  // namespace
