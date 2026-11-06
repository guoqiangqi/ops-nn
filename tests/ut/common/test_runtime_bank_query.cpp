/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <chrono>
#include <future>
#include <limits>
#include <memory>
#include <thread>
#include <gtest/gtest.h>
#include "runtime_kb_api.h"
#include "../../../common/src/op_host/bank_mgr/kb_status.h"

TEST(RuntimeBankQueryTest, OversizedQueryDoesNotBlockBankInitialization)
{
    static char src = 0;
    tuningtiling::TuningTilingDefPtr tiling;
    const auto oversized = static_cast<size_t>(std::numeric_limits<uint32_t>::max()) + 1U;
    ASSERT_EQ(Ops::NN::QueryBank(&src, oversized, "RuntimeBankOversizedQuery", "Ascend910B1", 1U, tiling),
              static_cast<uint32_t>(RuntimeKb::FAILED));
    // Repeated invalid calls must leave the same bank available for a later initialization attempt.
    ASSERT_EQ(Ops::NN::QueryBank(&src, oversized, "RuntimeBankOversizedQuery", "Ascend910B1", 1U, tiling),
              static_cast<uint32_t>(RuntimeKb::FAILED));

    auto result = std::make_shared<std::promise<uint32_t>>();
    auto completed = result->get_future();
    // A separate thread gives a bounded failure when the first query retains the read lock.
    std::thread query([result] {
        tuningtiling::TuningTilingDefPtr next_tiling;
        result->set_value(Ops::NN::QueryBank(&src, 1U, "RuntimeBankOversizedQuery", "Ascend910B1", 1U,
                                             next_tiling));
    });
    if (completed.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
        query.detach();
        FAIL() << "Bank initialization remained blocked after an oversized query";
        return;
    }
    query.join();
    EXPECT_EQ(completed.get(), static_cast<uint32_t>(RuntimeKb::KEY_NOT_EXIST));
}
