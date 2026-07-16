/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Kernel smoke test adapter.  Board execution and numerical thresholds are
 * intentionally deferred until the MIX/CrossCore contract is validated.
 */
#include <gtest/gtest.h>

#include "optim/muon_bmm_scale_add/op_kernel/arch35/muon_bmm_scale_add_tiling_data.h"

TEST(MuonBmmScaleAddKernel, TilingAbiIsStable)
{
    EXPECT_EQ(sizeof(MuonBmmScaleAddTilingData) % sizeof(uint64_t), 0U);
    EXPECT_EQ(alignof(MuonBmmScaleAddTilingData), 8U);
}
