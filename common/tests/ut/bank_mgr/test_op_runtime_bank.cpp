/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "../../../src/op_host/bank_mgr/op_runtime_bank.h"

namespace {
using RuntimeKb::KEY_NOT_EXIST;
using RuntimeKb::OpRuntimeBank;
using RuntimeKb::RuntimeBankType;
using RuntimeKb::Status;
using RuntimeKb::SUCCESS;

constexpr uint32_t kTuningKey = 0x1234U;
constexpr uint32_t kOtherKey = 0x5678U;
constexpr uint32_t kQueryThreads = 8U;
constexpr uint32_t kStressRounds = 512U;

class TestTuningTiling : public tuningtiling::TuningTilingDef {
public:
    ~TestTuningTiling() override = default;

    void FromJson(const nlohmann::json&) override {}
    void ToJson(nlohmann::json&) override {}
    std::vector<tuningtiling::TilingItem> GetItemInfo() const override { return {}; }
};
} // namespace

TEST(OpRuntimeBankTest, ConcurrentQueryConsumesCachedTilingExactlyOnce)
{
    const tuningtiling::TuningTilingDefPtr expected = std::make_shared<TestTuningTiling>();
    OpRuntimeBank bank("", "", RuntimeBankType::ATC);
    uint32_t source = 0U;

    for (uint32_t round = 0U; round < kStressRounds; ++round) {
        bank.SetTuningTiling(kTuningKey, expected);
        std::atomic<uint32_t> ready{0U};
        std::atomic<bool> start{false};
        std::atomic<uint32_t> success{0U};
        std::atomic<uint32_t> unexpected{0U};
        std::atomic<uint32_t> mismatched{0U};
        std::vector<std::thread> threads;
        threads.reserve(kQueryThreads);

        for (uint32_t i = 0U; i < kQueryThreads; ++i) {
            threads.emplace_back([&]() {
                ready.fetch_add(1U, std::memory_order_release);
                while (!start.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                tuningtiling::TuningTilingDefPtr tiling;
                const Status status = bank.Query(kTuningKey, kOtherKey, &source, sizeof(source), tiling);
                if (status == SUCCESS) {
                    success.fetch_add(1U, std::memory_order_relaxed);
                    if (tiling.get() != expected.get()) {
                        mismatched.fetch_add(1U, std::memory_order_relaxed);
                    }
                } else if (status != KEY_NOT_EXIST) {
                    unexpected.fetch_add(1U, std::memory_order_relaxed);
                }
            });
        }

        while (ready.load(std::memory_order_acquire) != kQueryThreads) {
            std::this_thread::yield();
        }
        start.store(true, std::memory_order_release);
        for (auto& thread : threads) {
            thread.join();
        }

        ASSERT_EQ(unexpected.load(std::memory_order_relaxed), 0U) << "round " << round;
        ASSERT_EQ(mismatched.load(std::memory_order_relaxed), 0U) << "round " << round;
        // A racy consume lets several threads observe the same entry, so this also detects duplicate consumption
        // when the test is run without ThreadSanitizer.
        ASSERT_EQ(success.load(std::memory_order_relaxed), 1U) << "round " << round;
    }
}

TEST(OpRuntimeBankTest, QueryConsumesCachedTilingByPidOnce)
{
    const tuningtiling::TuningTilingDefPtr expected = std::make_shared<TestTuningTiling>();
    OpRuntimeBank bank("", "", RuntimeBankType::ATC);
    bank.SetTuningTiling(kTuningKey, expected);
    uint32_t source = 0U;
    tuningtiling::TuningTilingDefPtr tiling;

    EXPECT_EQ(bank.Query(kOtherKey, kTuningKey, &source, sizeof(source), tiling), SUCCESS);
    EXPECT_EQ(tiling.get(), expected.get());

    tiling.reset();
    EXPECT_EQ(bank.Query(kOtherKey, kTuningKey, &source, sizeof(source), tiling), KEY_NOT_EXIST);
    EXPECT_EQ(tiling, nullptr);
}
