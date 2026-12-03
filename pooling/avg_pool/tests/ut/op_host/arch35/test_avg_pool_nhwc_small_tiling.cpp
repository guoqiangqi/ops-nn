/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_avg_pool_nhwc_small_tiling.cpp
 * \brief
 */

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <utility>
#include <vector>

#include "pooling/avg_pool/op_host/avg_pool_tiling_common.h"

#include "../../../../op_host/arch35/avg_pool_common_nhwc_small_kernel_tiling.h"
#include "ut_op_util.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
const char* ASCEND5162_COMPILE_INFO = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false,
                      "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l0c2ub": true,
                      "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 122880, "L2_SIZE": 0, "L1_SIZE": 786432,
                      "L0A_SIZE": 0, "L0B_SIZE": 16384, "L0C_SIZE": 0,
                      "CORE_NUM": 1, "vector_core_cnt": 0, "socVersion": "Ascend5162"}})";

const char* ASCEND950_COMPILE_INFO = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                      "Intrinsic_fix_pipe_l0c2out": false,
                      "Intrinsic_data_move_l12ub": true,
                      "Intrinsic_data_move_l0c2ub": true,
                      "Intrinsic_data_move_out2l1_nd2nz": false,
                      "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
                      "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
                      "CORE_NUM": 32, "vector_core_cnt": 64, "socVersion": "Ascend950"}})";

struct AvgPoolNhwcSmallTilingParam {
    string socVersion;
    string npuArch;
    const char* compileInfo;
    ge::DataType dtype;
    int64_t expectedNotGatherThreshold;
};

// channels=16, fp16: Ascend5162A(VL=32B) threshold is 17 so that C>=9 goes NOT_GATHER; fp32 keeps 33;
// Ascend950(VL=256B) keeps 64
const AvgPoolNhwcSmallTilingParam avgPoolNhwcSmallTilingParams[] = {
    {"Ascend5162", "5162", ASCEND5162_COMPILE_INFO, ge::DT_FLOAT16, 17},
    {"Ascend5162", "5162", ASCEND5162_COMPILE_INFO, ge::DT_FLOAT, 33},
    {"Ascend950", "3510", ASCEND950_COMPILE_INFO, ge::DT_FLOAT16, 64},
};
} // namespace

class AvgPoolNhwcSmallTilingTest : public testing::TestWithParam<AvgPoolNhwcSmallTilingParam> {
protected:
    static void SetUpTestCase() { std::cout << "AvgPoolNhwcSmallTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AvgPoolNhwcSmallTilingTest TearDown" << std::endl; }
};

TEST_P(AvgPoolNhwcSmallTilingTest, not_gather_threshold)
{
    const auto& param = GetParam();
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(param.compileInfo, socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platFormInfo;
    platFormInfo.Init();
    map<string, string> socVersion = {{"Short_SoC_version", param.socVersion}, {"NpuArch", param.npuArch}};

    // NHWC x: (1, 16, 16, 16), y: (1, 8, 8, 16), ksize 2x2, stride 2x2, VALID
    gert::StorageShape xShape = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    gert::StorageShape yShape = {{1, 8, 8, 16}, {1, 8, 8, 16}};
    vector<pair<string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({2, 2})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({2, 2})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("VALID")},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NHWC")},
    };
    int64_t compileInfo = 0;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("AvgPool")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({&xShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs(attrs)
                      .NodeInputTd(0, param.dtype, FORMAT_ND, FORMAT_ND)
                      .NodeOutputTd(0, param.dtype, FORMAT_ND, FORMAT_ND)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platFormInfo))
                      .TilingData(tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()))
                      .Build();
    gert::TilingContext* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetPlatformInfo()->SetPlatformRes("version", socVersion);

    optiling::AvgPoolNHWCSmallKernelTiling tiling(context);
    ASSERT_EQ(tiling.GetShapeAttrsInfo(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling.GetPlatformInfo(), ge::GRAPH_SUCCESS);
    ASSERT_TRUE(tiling.IsCapable());
    EXPECT_EQ(tiling.notGatherThreshold_, param.expectedNotGatherThreshold);
}

INSTANTIATE_TEST_CASE_P(AvgPool, AvgPoolNhwcSmallTilingTest, testing::ValuesIn(avgPoolNhwcSmallTilingParams));
