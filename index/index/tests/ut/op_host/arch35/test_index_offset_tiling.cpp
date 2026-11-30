/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_infos_def.h"
#include "../../../../op_host/arch35/index_tiling_arch35.h"
#include "../../../../op_host/arch35/index_tiling_broadcast.h"

namespace {
class IndexOffsetTiling : public testing::Test {
protected:
    void Run(bool broadcast, int64_t offset, uint64_t width)
    {
        optiling::IndexCompileInfo compileInfo{};
        compileInfo.core_num = 64;
        compileInfo.ubSize = 196608;
        fe::PlatFormInfos platform;
        platform.Init();
        std::map<std::string, std::string> socInfos, aicoreSpec, intrinsics;
        GetPlatFormInfos(R"({"hardware_info":{"UB_SIZE":196608,"CORE_NUM":64}})", socInfos, aicoreSpec, intrinsics);
        platform.SetPlatformRes("SoCInfo", socInfos);
        platform.SetPlatformRes("AICoreSpec", aicoreSpec);
        platform.SetCoreNumByCoreType("AICore");
        const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
        // Index has no values input: input 1 is the mask, whose offset must not limit data access width.
        gert::TensorV2 x({{50000, 4, 8}, {50001, 4, 8}}, format, gert::kOnHost, ge::DT_FLOAT16, nullptr, nullptr,
                         gert::Stride({32, 8, 1}), offset);
        int64_t mask[] = {1, 1, 0};
        gert::TensorV2 sizes({{3}, {3}}, format, gert::kOnHost, ge::DT_INT64, mask, nullptr, gert::Stride({1}), 1);
        gert::TensorV2 strides({{3}, {3}}, format, gert::kOnHost, ge::DT_INT64, mask, nullptr);
        gert::TensorV2 first({{2, 1}, {2, 1}}, format, gert::kOnHost, ge::DT_INT64, nullptr, nullptr);
        gert::TensorV2 second(broadcast ? gert::StorageShape({1, 3}, {1, 3}) : gert::StorageShape({2, 1}, {2, 1}),
                              format, gert::kOnHost, ge::DT_INT64, nullptr, nullptr);
        gert::StorageShape output = broadcast ? gert::StorageShape({2, 3, 8}, {2, 3, 8}) :
                                                gert::StorageShape({2, 1, 8}, {2, 1, 8});
        auto data = gert::TilingData::CreateCap(4096);
        auto wsHolder = gert::ContinuousVector::Create<size_t>(1);
        auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
        auto holder = gert::TilingContextFaker()
                          .SetOpType("Index")
                          .IrInstanceNum({1, 1, 1, 2}, {1})
                          .InputTensors({&x, &sizes, &strides, &first, &second})
                          .OutputShapes({&output})
                          .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .CompileInfo(&compileInfo)
                          .PlatformInfo(reinterpret_cast<char*>(&platform))
                          .TilingData(data.get())
                          .Workspace(ws)
                          .Build();
        auto context = holder.GetContext<gert::TilingContext>();
        ASSERT_NE(context, nullptr);
        ASSERT_EQ(context->GetInputOffset(0), offset);
        ASSERT_EQ(context->GetInputOffset(1), 1);
        const uint64_t factor = width / sizeof(uint16_t);
        if (broadcast) {
            optiling::IndexBroadcastTiling tiling(context);
            ASSERT_EQ(tiling.DoTiling(), ge::GRAPH_SUCCESS);
            EXPECT_EQ(context->GetTilingKey(), 2097152 + width);
            auto result = reinterpret_cast<const Index::IndexBroadcastTilingData*>(
                context->GetRawTilingData()->GetData());
            EXPECT_EQ(result->inputLength, 1600000 / factor);
            EXPECT_EQ(result->outputLength, 48 / factor);
            EXPECT_EQ(result->inputShape[0], 50000);
            EXPECT_EQ(result->inputShape[2], 8 / factor);
            EXPECT_EQ(result->indexSize, 6);
            EXPECT_EQ(result->broadcastShape[0], 2);
            EXPECT_EQ(result->broadcastShape[1], 3);
        } else {
            optiling::IndexSimtTiling tiling(context);
            ASSERT_EQ(tiling.DoTiling(), ge::GRAPH_SUCCESS);
            EXPECT_EQ(context->GetTilingKey(), width);
            auto result = reinterpret_cast<const Index::IndexSimtTilingData*>(context->GetRawTilingData()->GetData());
            EXPECT_EQ(result->inputLength, 1600000 / factor);
            EXPECT_EQ(result->outputLength, 16 / factor);
            EXPECT_EQ(result->inputShape[0], 50000);
            EXPECT_EQ(result->inputShape[2], 8 / factor);
            EXPECT_EQ(result->indexSize, 2);
        }
    }
};

TEST_F(IndexOffsetTiling, SharedSimtUsesOnlyDataOffset)
{
    for (const auto& test : {std::pair<int64_t, uint64_t>{0, 16}, {8, 16}, {4, 8}, {2, 4}, {1, 2}}) {
        SCOPED_TRACE(test.first);
        Run(false, test.first, test.second);
    }
}

TEST_F(IndexOffsetTiling, BroadcastUsesLogicalShapeAndOffset)
{
    for (const auto& test : {std::pair<int64_t, uint64_t>{0, 16}, {8, 16}, {4, 8}, {2, 4}, {1, 2}}) {
        SCOPED_TRACE(test.first);
        Run(true, test.first, test.second);
    }
}
} // namespace
