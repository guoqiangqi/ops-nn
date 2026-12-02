/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <tuple>
#include <vector>
#include <string>
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "../../../op_host/add_rms_norm_quant_tiling.h"

namespace {
class RowRstdTiling : public optiling::AddRmsNormQuantRegbaseTiling {
public:
    using AddRmsNormQuantRegbaseTiling::AddRmsNormQuantRegbaseTiling;
    using AddRmsNormQuantRegbaseTiling::DoOpTiling;
    using AddRmsNormQuantRegbaseTiling::GetPlatformInfo;
    using AddRmsNormQuantRegbaseTiling::GetShapeAttrsInfo;
};

class AddRmsNormQuantRowRstd : public testing::TestWithParam<std::tuple<bool, bool, int64_t>> {};

TEST_P(AddRmsNormQuantRowRstd, ReusesOneRowStatisticForEachCore)
{
    const auto [v2, split, rowsPerCore] = GetParam();
    constexpr int64_t cores = 64;
    const int64_t cols = split ? 32768 : 8192;
    const int64_t rows = cores * rowsPerCore;
    const std::string opType = v2 ? "AddRmsNormQuantV2" : "AddRmsNormQuant";
    gert::StorageShape xShape({rows, cols}, {rows, cols});
    gert::StorageShape weight({cols}, {cols});
    gert::StorageShape unused({1}, {1});
    optiling::AddRmsNormQuantCompileInfo compileInfo{};
    compileInfo.totalCoreNum = cores;
    compileInfo.maxUbSize = 245760;
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> version{{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    platform.SetPlatformRes("version", version);
    auto data = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(1);
    auto* workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    std::vector<gert::StorageShape*> outputs{&xShape, &xShape, &xShape};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs{
        {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
        {"epsilon", Ops::NN::AnyValue::CreateFrom<float>(1e-6F)},
        {"div_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(2)}};
    if (v2) {
        outputs.push_back(&unused);
        attrs.emplace_back("output_res", Ops::NN::AnyValue::CreateFrom<bool>(false));
    }
    gert::TilingContextFaker faker;
    faker.SetOpType(opType)
        .NodeIoNum(8, outputs.size())
        .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
        .InputShapes({&xShape, &xShape, &weight, &weight, &weight, nullptr, nullptr, nullptr})
        .OutputShapes(outputs)
        .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    if (v2) {
        faker.NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.NodeAttrs(attrs)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(&platform)
                      .TilingData(data.get())
                      .Workspace(workspace)
                      .Build();
    RowRstdTiling tiling(holder.GetContext<gert::TilingContext>());
    ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling.DoOpTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling.tilingData.get_mPerCore(), rowsPerCore);
    EXPECT_EQ(tiling.tilingData.get_mLastCore(), rowsPerCore);
    EXPECT_EQ(tiling.tilingData.get_baseM(), 1U);
    EXPECT_EQ(tiling.tilingParams.tilingType, split ? optiling::TILING_TYPE_SPILT : optiling::TILING_TYPE_NORMAL);
    std::cout << "RSTD_CASE op=" << opType << " rows=" << rows << " cols=" << cols
              << " mPerCore=" << tiling.tilingData.get_mPerCore() << " baseM=" << tiling.tilingData.get_baseM()
              << " type=" << tiling.tilingParams.tilingType << std::endl;
}

INSTANTIATE_TEST_SUITE_P(Regbase, AddRmsNormQuantRowRstd,
                         testing::Combine(testing::Bool(), testing::Bool(), testing::Values(1, 8, 9, 16, 32)));
} // namespace
