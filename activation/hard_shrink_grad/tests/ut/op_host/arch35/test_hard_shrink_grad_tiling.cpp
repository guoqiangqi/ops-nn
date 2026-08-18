/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "ut_op_util.h"

#define IMPL_OP_OPTILING(x) static gert::OpImplRegisterV2 VAR_UNUSED skip_register_##x = gert::OpImplRegisterV2(#x)
#include "../../../../op_host/arch35/hard_shrink_grad_tiling.cpp"
#undef IMPL_OP_OPTILING

namespace {

struct TilingResult {
    ge::graphStatus status;
    HardShrinkGradTilingData data;
};

TilingResult RunTiling(const gert::StorageShape& gradientsShape, const gert::StorageShape& featuresShape,
                       const gert::StorageShape& outputShape, ge::DataType gradientsDtype = ge::DT_FLOAT,
                       ge::DataType featuresDtype = ge::DT_FLOAT, ge::DataType outputDtype = ge::DT_FLOAT,
                       float lambd = 0.5f)
{
    const std::string platformJson = R"({"hardware_info":{"UB_SIZE":245760,"CORE_NUM":64}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(platformJson.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::HardShrinkGradCompileInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("HardShrinkGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({const_cast<gert::StorageShape*>(&gradientsShape),
                                    const_cast<gert::StorageShape*>(&featuresShape)})
                      .OutputShapes({const_cast<gert::StorageShape*>(&outputShape)})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, gradientsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, featuresDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"lambd", Ops::NN::AnyValue::CreateFrom<float>(lambd)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    TilingResult result = {optiling::HardShrinkGradTilingFunc(context), {}};
    if (result.status == ge::GRAPH_SUCCESS) {
        result.data = *reinterpret_cast<const HardShrinkGradTilingData*>(context->GetRawTilingData()->GetData());
    }
    return result;
}

TEST(HardShrinkGradTiling, accepts_scalar_and_empty_tensor)
{
    gert::StorageShape scalar = {{}, {}};
    gert::StorageShape empty = {{2, 0, 3}, {2, 0, 3}};
    EXPECT_EQ(RunTiling(scalar, scalar, scalar).status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunTiling(empty, empty, empty).status, ge::GRAPH_SUCCESS);
}

TEST(HardShrinkGradTiling, rejects_rank_and_exact_shape_mismatch)
{
    gert::StorageShape rank9 = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape shapeA = {{2, 3}, {2, 3}};
    gert::StorageShape shapeB = {{3, 2}, {3, 2}};
    EXPECT_EQ(RunTiling(rank9, rank9, rank9).status, ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shapeA, shapeB, shapeA).status, ge::GRAPH_FAILED);
}

TEST(HardShrinkGradTiling, rejects_dtype_mismatch)
{
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    EXPECT_EQ(RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT16).status, ge::GRAPH_FAILED);
}

TEST(HardShrinkGradTiling, accepts_nonfinite_lambd)
{
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    auto infResult = RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                               std::numeric_limits<float>::infinity());
    ASSERT_EQ(infResult.status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(std::isinf(infResult.data.lambd));
    auto nanResult = RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                               std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(nanResult.status, ge::GRAPH_SUCCESS);
    EXPECT_TRUE(std::isnan(nanResult.data.lambd));
}

TEST(HardShrinkGradTiling, clamps_negative_lambd)
{
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    auto result = RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, -1.0f);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(result.data.lambd, 0.0f);
    auto negInfResult = RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                                  -std::numeric_limits<float>::infinity());
    ASSERT_EQ(negInfResult.status, ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(negInfResult.data.lambd, 0.0f);
}

} // namespace
