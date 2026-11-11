/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

struct CountedDescriptor {};
struct ConversionInput {
    bool fail;
};
CountedDescriptor* ConvertType(const ConversionInput& input);
void Release(CountedDescriptor* descriptor);

#include "../../../pytorch/torch_aclnn_helper.h"
#include <gtest/gtest.h>
#include <stdexcept>

namespace {
int live = 0, released = 0, hugeReleased = 0, initialized = 0, uninitialized = 0;
using Params = std::tuple<CountedDescriptor*, CountedDescriptor*, CountedDescriptor*>;
using Resources = OpApiCallResources<Params>;

int Init(void*, bool)
{
    ++initialized;
    return 0;
}
void UnInit(void*, bool) { ++uninitialized; }
void ReleaseHuge(void*, bool)
{
    EXPECT_TRUE(live == 0);
    ++hugeReleased;
}
void Reset()
{
    EXPECT_TRUE(live == 0);
    released = hugeReleased = initialized = uninitialized = 0;
}
void Convert(Resources& resources, bool fail)
{
    const ConversionInput first{false}, second{fail}, third{false};
    auto arguments = std::forward_as_tuple(first, second, third);
    ConvertTypesInto(resources.params, arguments, std::make_index_sequence<3>{});
}
} // namespace

CountedDescriptor* ConvertType(const ConversionInput& input)
{
    if (input.fail) {
        throw std::runtime_error("conversion failure");
    }
    auto result = new CountedDescriptor;
    ++live;
    return result;
}
void Release(CountedDescriptor* descriptor)
{
    if (descriptor != nullptr) {
        delete descriptor;
        --live;
        ++released;
    }
}

TEST(ChunkLossGradTorchResources, ReleasesOnConversionAndPlanningFailure)
{
    // Planning failure and partial conversion both release exactly the
    // descriptors successfully created before the exception.
    for (bool failConversion : {false, true}) {
        Reset();
        bool caught = false;
        try {
            OpApiThreadLocalGuard threadLocal(UnInit);
            auto resources = std::make_shared<Resources>();
            threadLocal.Init(Init);
            resources->releaseHugeMem = ReleaseHuge;
            Convert(*resources, failConversion);
            throw std::runtime_error("workspace planning failure");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        EXPECT_TRUE(caught && live == 0 && released == (failConversion ? 1 : 3));
        EXPECT_TRUE(initialized == 1 && uninitialized == 1 && hugeReleased == 1);
    }
}

TEST(ChunkLossGradTorchResources, PreservesQueuedLifetimeAndCleansExecutionFailure)
{
    // A queued handler keeps descriptors/workspace alive after the caller
    // returns. An execution exception must clean up before rethrowing.
    Reset();
    std::function<void()> handler;
    std::weak_ptr<Resources> weak;
    {
        OpApiThreadLocalGuard threadLocal(UnInit);
        auto resources = std::make_shared<Resources>();
        threadLocal.Init(Init);
        resources->releaseHugeMem = ReleaseHuge;
        resources->workspace = at::empty({64}, at::TensorOptions().dtype(at::kByte));
        Convert(*resources, false);
        weak = resources;
        handler = [resources] {
            EXPECT_TRUE(resources->workspace.nbytes() == 64);
            try {
                throw std::runtime_error("execution failure");
            } catch (...) {
                resources->Cleanup();
                throw;
            }
        };
    }
    EXPECT_TRUE(!weak.expired() && live == 3 && hugeReleased == 0 && uninitialized == 1);
    bool caught = false;
    try {
        handler();
    } catch (const std::runtime_error&) {
        caught = true;
    }
    EXPECT_TRUE(caught && live == 0 && released == 3 && hugeReleased == 1);
    handler = {};
    EXPECT_TRUE(weak.expired() && released == 3 && hugeReleased == 1);
}

TEST(ChunkLossGradTorchResources, CleanupIsIdempotent)
{
    Reset();
    {
        auto resources = std::make_shared<Resources>();
        resources->releaseHugeMem = ReleaseHuge;
        Convert(*resources, false);
        resources->Cleanup();
        resources->Cleanup();
    }
    EXPECT_TRUE(live == 0 && released == 3 && hugeReleased == 1);
}
