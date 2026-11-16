/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "op_runtime_bank.h"

namespace {
class TestTiling final : public tuningtiling::TuningTilingDef {
public:
    void FromJson(const nlohmann::json&) override {}
    void ToJson(nlohmann::json&) override {}
    std::vector<tuningtiling::TilingItem> GetItemInfo() const override { return {}; }
};

class ReusableBarrier {
public:
    explicit ReusableBarrier(std::size_t participants) : participants_(participants), remaining_(participants) {}

    void Wait()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        const std::size_t generation = generation_;
        if (--remaining_ == 0) {
            ++generation_;
            remaining_ = participants_;
            condition_.notify_all();
            return;
        }
        condition_.wait(lock, [this, generation] { return generation_ != generation; });
    }

private:
    const std::size_t participants_;
    std::size_t remaining_;
    std::size_t generation_ = 0;
    std::mutex mutex_;
    std::condition_variable condition_;
};

struct QueryResult {
    RuntimeKb::Status status = RuntimeKb::FAILED;
    tuningtiling::TuningTilingDefPtr tiling;
};

void ExpectSingleCacheConsumer(bool query_by_pid)
{
    constexpr std::size_t kIterations = 1000;
    constexpr uint32_t kCacheKey = 17U;
    constexpr uint32_t kOtherKey = 23U;

    RuntimeKb::OpRuntimeBank bank("", "", RuntimeKb::RuntimeBankType::ATC);
    const auto cached_tiling = std::make_shared<TestTiling>();
    const auto fallback_tilings = std::array<tuningtiling::TuningTilingDefPtr, 2>{
        std::make_shared<TestTiling>(), std::make_shared<TestTiling>()};
    QueryResult results[2];
    ReusableBarrier barrier(3);

    const uint32_t query_key = query_by_pid ? kOtherKey : kCacheKey;
    const uint32_t query_pid = query_by_pid ? kCacheKey : kOtherKey;
    auto run_query = [&](std::size_t index) {
        for (std::size_t i = 0; i < kIterations; ++i) {
            barrier.Wait();
            std::this_thread::yield();
            results[index].tiling = fallback_tilings[index];
            results[index].status = bank.Query(query_key, query_pid, nullptr, 0, results[index].tiling);
            barrier.Wait();
        }
    };
    std::thread first_query(run_query, 0);
    std::thread second_query(run_query, 1);

    std::size_t first_failure = kIterations;
    for (std::size_t i = 0; i < kIterations; ++i) {
        bank.SetTuningTiling(kCacheKey, cached_tiling);
        barrier.Wait();
        barrier.Wait();

        const bool first_consumed = results[0].status == RuntimeKb::SUCCESS &&
                                    results[0].tiling == cached_tiling;
        const bool second_consumed = results[1].status == RuntimeKb::SUCCESS &&
                                     results[1].tiling == cached_tiling;
        const bool first_missed = results[0].status == RuntimeKb::KEY_NOT_EXIST &&
                                  results[0].tiling == fallback_tilings[0];
        const bool second_missed = results[1].status == RuntimeKb::KEY_NOT_EXIST &&
                                   results[1].tiling == fallback_tilings[1];
        if (!((first_consumed && second_missed) || (second_consumed && first_missed)) &&
            first_failure == kIterations) {
            first_failure = i;
        }
    }

    first_query.join();
    second_query.join();
    EXPECT_EQ(first_failure, kIterations)
        << "A cache entry matched by " << (query_by_pid ? "pid" : "k") << " was not consumed exactly once.";
}
} // namespace

TEST(OpRuntimeBankQueryConcurrency, CacheEntryMatchedByKeyIsConsumedOnce)
{
    ExpectSingleCacheConsumer(false);
}

TEST(OpRuntimeBankQueryConcurrency, CacheEntryMatchedByPidIsConsumedOnce)
{
    ExpectSingleCacheConsumer(true);
}
