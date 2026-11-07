/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv2d_v2_ascendc_cache_helper_tiling.cpp
 * \brief Reset the process-level Conv2d tiling cache architecture between parameterized UT cases.
 */

#include "conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.h"
#include <gtest/gtest.h>
#include <atomic>
#include <functional>
#include <map>
#include <thread>
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

namespace optiling {
namespace conv_ops_tiling {
class Conv2dPlatformInfoTestAccess {
public:
    explicit Conv2dPlatformInfoTestAccess(gert::TilingContext* context) : tiling_(context) {}

    ge::graphStatus Initialize() { return tiling_.GetPlatformInfoInner(); }
    ConvTilingParseInfo Snapshot() const { return tiling_.localOpInfo_; }
    void SetLocalCoreCount(uint32_t coreCount) { tiling_.localOpInfo_.aicoreNum = coreCount; }

private:
    Conv2dBaseTiling tiling_;
};
} // namespace conv_ops_tiling
} // namespace optiling

namespace conv_ut {
void ResetConv2dTilingCacheSocVersion()
{
    optiling::conv_ops_tiling::Conv2dTilingCache::GetInstance().SetSocVersion(
        NpuArch::DAV_RESV, optiling::conv_ops_tiling::ConvTilingParseInfo());
}
} // namespace conv_ut

TEST(Conv2dPlatformInfoTest, ConcurrentInitializationKeepsPerCallSnapshot)
{
    using optiling::conv_ops_tiling::Conv2dPlatformInfoTestAccess;
    using optiling::conv_ops_tiling::Conv2dTilingCache;
    using optiling::conv_ops_tiling::ConvTilingParseInfo;
    auto& cache = Conv2dTilingCache::GetInstance();
    struct CacheReset {
        ~CacheReset() { conv_ut::ResetConv2dTilingCacheSocVersion(); }
    } reset;
    cache.SetSocVersion(NpuArch::DAV_RESV, ConvTilingParseInfo());
    const char* compileInfo = R"({"hardware_info":{"CORE_NUM":32,"cube_core_cnt":32,"vector_core_cnt":64,
        "L1_SIZE":524288,"L0A_SIZE":65536,"L0B_SIZE":65536,"L0C_SIZE":262144,"UB_SIZE":253952,
        "BT_SIZE":4096,"FB_SIZE":4096,"core_type_list":"CubeCore,VectorCore"}})";
    std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfo, socInfos, aicoreSpec, intrinsics);
    aicoreSpec.insert({"fb0_size", "4096"});
    std::map<std::string, std::string> version = {{"NpuArch", "3510"}};
    fe::PlatFormInfos platformInfo[2];
    for (auto& info : platformInfo) {
        info.Init();
        info.SetPlatformRes("version", version);
        info.SetPlatformRes("SoCInfo", socInfos);
        info.SetPlatformRes("AICoreSpec", aicoreSpec);
        info.SetCoreNumByCoreType("AICore");
        info.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    }
    auto firstContext = gert::TilingContextFaker().SetOpType("Conv2DV2")
                            .PlatformInfo(reinterpret_cast<char*>(&platformInfo[0])).Build();
    auto secondContext = gert::TilingContextFaker().SetOpType("Conv2DV2")
                             .PlatformInfo(reinterpret_cast<char*>(&platformInfo[1])).Build();
    Conv2dPlatformInfoTestAccess first(firstContext.GetContext<gert::TilingContext>());
    Conv2dPlatformInfoTestAccess second(secondContext.GetContext<gert::TilingContext>());
    std::atomic<bool> start{false};
    ge::graphStatus firstStatus = ge::GRAPH_FAILED;
    ge::graphStatus secondStatus = ge::GRAPH_FAILED;
    auto run = [&](Conv2dPlatformInfoTestAccess& tiling, ge::graphStatus& status) {
        while (!start.load()) {}
        status = tiling.Initialize();
    };
    std::thread firstThread(run, std::ref(first), std::ref(firstStatus));
    std::thread secondThread(run, std::ref(second), std::ref(secondStatus));
    start = true;
    firstThread.join();
    secondThread.join();
    ASSERT_EQ(firstStatus, ge::GRAPH_SUCCESS);
    ASSERT_EQ(secondStatus, ge::GRAPH_SUCCESS);
    const auto firstSnapshot = first.Snapshot();
    EXPECT_EQ(firstSnapshot.aicoreNum, 32U);
    EXPECT_EQ(firstSnapshot.aivNum, 64U);
    EXPECT_EQ(firstSnapshot.npuArch, NpuArch::DAV_3510);
    EXPECT_EQ(second.Snapshot().aicoreNum, 32U);
    EXPECT_EQ(second.Snapshot().npuArch, NpuArch::DAV_3510);
    // A later tiling step may adjust its local platform sizes without changing another call's input.
    first.SetLocalCoreCount(16);
    NpuArch cachedArch;
    EXPECT_EQ(cache.GetPlatFormInfo(cachedArch).aicoreNum, 32U);
    EXPECT_EQ(second.Snapshot().aicoreNum, 32U);
    EXPECT_EQ(first.Snapshot().aicoreNum, 16U);

    ConvTilingParseInfo replacement;
    replacement.aicoreNum = 48;
    replacement.aivNum = 96;
    replacement.npuArch = NpuArch::DAV_9201;
    cache.SetSocVersion(replacement.npuArch, replacement);
    EXPECT_EQ(first.Snapshot().aicoreNum, 16U);
    EXPECT_EQ(second.Snapshot().aicoreNum, 32U);
    Conv2dPlatformInfoTestAccess later(firstContext.GetContext<gert::TilingContext>());
    ASSERT_EQ(later.Initialize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(later.Snapshot().aicoreNum, 48U);
    EXPECT_EQ(later.Snapshot().npuArch, NpuArch::DAV_9201);
    EXPECT_EQ(first.Snapshot().aicoreNum, 16U);
}
