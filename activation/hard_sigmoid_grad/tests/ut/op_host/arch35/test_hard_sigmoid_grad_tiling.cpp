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
#include "../../../../op_host/arch35/hard_sigmoid_grad_tiling_arch35.cpp"
#undef IMPL_OP_OPTILING

namespace {

ge::graphStatus RunTiling(const gert::StorageShape& gradientsShape, const gert::StorageShape& inputShape,
                          const gert::StorageShape& outputShape, ge::DataType gradientsDtype = ge::DT_FLOAT,
                          ge::DataType inputDtype = ge::DT_FLOAT, ge::DataType outputDtype = ge::DT_FLOAT,
                          float alpha = 1.0f / 6.0f, float beta = 0.5f)
{
    const std::string platformJson = R"({"hardware_info":{"UB_SIZE":245760,"CORE_NUM":64}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(platformJson.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::HardSigmoidGradCompileInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("HardSigmoidGrad")
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({const_cast<gert::StorageShape*>(&gradientsShape),
                                    const_cast<gert::StorageShape*>(&inputShape)})
                      .OutputShapes({const_cast<gert::StorageShape*>(&outputShape)})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, gradientsDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(alpha)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return optiling::HardSigmoidGradTilingFunc(context);
}

TEST(HardSigmoidGradTiling, accepts_scalar_and_empty_tensor)
{
    gert::StorageShape scalar = {{}, {}};
    gert::StorageShape empty = {{2, 0, 3}, {2, 0, 3}};
    EXPECT_EQ(RunTiling(scalar, scalar, scalar), ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunTiling(empty, empty, empty), ge::GRAPH_SUCCESS);
}

TEST(HardSigmoidGradTiling, rejects_rank_and_exact_shape_mismatch)
{
    gert::StorageShape rank9 = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape shapeA = {{2, 3}, {2, 3}};
    gert::StorageShape shapeB = {{3, 2}, {3, 2}};
    EXPECT_EQ(RunTiling(rank9, rank9, rank9), ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shapeA, shapeB, shapeA), ge::GRAPH_FAILED);
}

TEST(HardSigmoidGradTiling, rejects_dtype_mismatch)
{
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    EXPECT_EQ(RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT16), ge::GRAPH_FAILED);
}

TEST(HardSigmoidGradTiling, accepts_nonfinite_or_zero_alpha_beta)
{
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    auto infAlpha = RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT,
                              std::numeric_limits<float>::infinity());
    ASSERT_EQ(infAlpha, ge::GRAPH_SUCCESS);
    auto nanBeta = RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, 1.0f / 6.0f,
                             std::numeric_limits<float>::quiet_NaN());
    ASSERT_EQ(nanBeta, ge::GRAPH_SUCCESS);
    auto zeroAlpha = RunTiling(shape, shape, shape, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, 0.0f);
    ASSERT_EQ(zeroAlpha, ge::GRAPH_SUCCESS);
}

} // namespace
