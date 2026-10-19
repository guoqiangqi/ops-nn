/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_max_pool3d_grad_simt_tiling.cpp
 * \brief SIMT tiling key UT：
 *  1) 输入总数 > int32 时 SIMD 不可达，回落 SIMT（isSimt=1）
 *  2) 触发窗口（输入单平面 dIn*hIn*wIn > int32 且 输出总数 <= int32）→ useINT64Index=1
 *     （ComputePos 前向重算 argmax 下标访问输入张量，索引宽度必须跟随输入侧）
 *  3) 输入总数 > int32 但单平面 <= int32 且 输出 <= int32 → useINT64Index=0（不过度升宽）
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../../op_host/arch35/max_pool3d_grad_tiling.h"

using namespace ge;
using namespace ut_util;
using namespace Pool3DGradNameSpace;

namespace {

const char* const COMPILE_INFO_950 = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 64}})";

constexpr uint32_t USE_INT64_INDEX_BIT = 11U;
constexpr uint32_t IS_SIMT_BIT = 8U;

struct SimtTilingResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
};

void RunSimtTiling(const gert::StorageShape& xShape, const gert::StorageShape& yInShape,
                   const gert::StorageShape& gradShape, ge::DataType dtype, const std::vector<int64_t>& ksize,
                   const std::vector<int64_t>& strides, const std::string& padding, const std::vector<int64_t>& pads,
                   const std::string& dataFormat, ge::Format format, SimtTilingResult& result)
{
    gert::StorageShape xShapeVar = xShape;
    gert::StorageShape yInShapeVar = yInShape;
    gert::StorageShape gradShapeVar = gradShape;
    gert::StorageShape yShapeVar = xShape;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    GetPlatFormInfos(COMPILE_INFO_950, socInfos, aicoreSpec, intrinsics);
    std::map<std::string, std::string> socVersionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;

    std::string opType("MaxPool3DGrad");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;
    ASSERT_NE(tilingFunc, nullptr);
    ASSERT_NE(tilingParseFunc, nullptr);

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_950), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);
    EXPECT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShapeVar, &yInShapeVar, &gradShapeVar})
                      .OutputShapes({&yShapeVar})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dtype, format, ge::FORMAT_RESERVED)
                      .NodeInputTd(1, dtype, format, ge::FORMAT_RESERVED)
                      .NodeInputTd(2, dtype, format, ge::FORMAT_RESERVED)
                      .NodeOutputTd(0, dtype, format, ge::FORMAT_RESERVED)
                      .NodeAttrs({{"ksize", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(ksize)},
                                  {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"padding", Ops::NN::AnyValue::CreateFrom<std::string>(padding)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersionInfos);

    result.status = tilingFunc(tilingContext);
    result.tilingKey = tilingContext->GetTilingKey();
}

class MaxPool3DGradSimtTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPool3DGradSimtTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPool3DGradSimtTiling TearDown" << std::endl; }
};

// NCDHW 触发窗口：输入单平面 1600^3 > int32，输出 800^3 <= int32，输入总数 > int32
// → 回落 SIMT，且 useINT64Index=1（修复前为 0，ComputePos 32 位索引越界报 AICore）
TEST_F(MaxPool3DGradSimtTiling, ncdhw_input_plane_over_int32_use_int64_index)
{
    gert::StorageShape xShape = {{1, 1, 1600, 1600, 1600}, {1, 1, 1600, 1600, 1600}};
    gert::StorageShape yInShape = {{1, 1, 800, 800, 800}, {1, 1, 800, 800, 800}};
    gert::StorageShape gradShape = {{1, 1, 800, 800, 800}, {1, 1, 800, 800, 800}};
    SimtTilingResult r;
    RunSimtTiling(xShape, yInShape, gradShape, ge::DT_FLOAT, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, "VALID",
                  {0, 0, 0, 0, 0, 0}, "NCDHW", ge::FORMAT_NCDHW, r);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ((r.tilingKey >> IS_SIMT_BIT) & 1U, 1U);
    EXPECT_EQ((r.tilingKey >> USE_INT64_INDEX_BIT) & 1U, 1U);
    const uint64_t expectKey = GET_TPL_TILING_KEY(TPL_INT64, 1, 0, 0, 1);
    EXPECT_EQ(r.tilingKey, expectKey);
}

// NDHWC 触发窗口：同上，isChannelLast=1
TEST_F(MaxPool3DGradSimtTiling, ndhwc_input_plane_over_int32_use_int64_index)
{
    gert::StorageShape xShape = {{1, 1600, 1600, 1600, 1}, {1, 1600, 1600, 1600, 1}};
    gert::StorageShape yInShape = {{1, 800, 800, 800, 1}, {1, 800, 800, 800, 1}};
    gert::StorageShape gradShape = {{1, 800, 800, 800, 1}, {1, 800, 800, 800, 1}};
    SimtTilingResult r;
    RunSimtTiling(xShape, yInShape, gradShape, ge::DT_FLOAT, {1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "VALID",
                  {0, 0, 0, 0, 0, 0}, "NDHWC", ge::FORMAT_NDHWC, r);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ((r.tilingKey >> IS_SIMT_BIT) & 1U, 1U);
    EXPECT_EQ((r.tilingKey >> USE_INT64_INDEX_BIT) & 1U, 1U);
    const uint64_t expectKey = GET_TPL_TILING_KEY(TPL_INT64, 1, 1, 0, 1);
    EXPECT_EQ(r.tilingKey, expectKey);
}

// 输入总数 > int32 但单平面 <= int32、输出 <= int32：useINT64Index 仍为 0（不过度升宽）
TEST_F(MaxPool3DGradSimtTiling, ncdhw_input_count_over_int32_but_plane_within_int32)
{
    // N=3000, C=1, D=H=W=100 → 输入总数 3e9 > int32，单平面 1e6 <= int32；k=s=2 → 输出 50^3
    gert::StorageShape xShape = {{3000, 1, 100, 100, 100}, {3000, 1, 100, 100, 100}};
    gert::StorageShape yInShape = {{3000, 1, 50, 50, 50}, {3000, 1, 50, 50, 50}};
    gert::StorageShape gradShape = {{3000, 1, 50, 50, 50}, {3000, 1, 50, 50, 50}};
    SimtTilingResult r;
    RunSimtTiling(xShape, yInShape, gradShape, ge::DT_FLOAT, {1, 1, 2, 2, 2}, {1, 1, 2, 2, 2}, "VALID",
                  {0, 0, 0, 0, 0, 0}, "NCDHW", ge::FORMAT_NCDHW, r);
    ASSERT_EQ(r.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ((r.tilingKey >> IS_SIMT_BIT) & 1U, 1U);
    EXPECT_EQ((r.tilingKey >> USE_INT64_INDEX_BIT) & 1U, 0U);
    const uint64_t expectKey = GET_TPL_TILING_KEY(TPL_INT64, 1, 0, 0, 0);
    EXPECT_EQ(r.tilingKey, expectKey);
}

} // namespace
