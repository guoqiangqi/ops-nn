/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <string>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_shape.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "ut_op_util.h"

#define IMPL_OP_OPTILING(x) static gert::OpImplRegisterV2 VAR_UNUSED skip_register_##x = gert::OpImplRegisterV2(#x)
#include "../../../../op_host/arch35/softplus_v2_tiling.cpp"
#undef IMPL_OP_OPTILING

namespace {

ge::graphStatus RunTiling(const gert::StorageShape& inputShape, const gert::StorageShape& outputShape,
                          ge::DataType inputDtype = ge::DT_FLOAT, ge::DataType outputDtype = ge::DT_FLOAT,
                          float beta = 1.0f, float threshold = 20.0f)
{
    const std::string platformJson = R"({"hardware_info":{"UB_SIZE":196608,"CORE_NUM":64}})";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    GetPlatFormInfos(platformJson.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::SoftplusV2CompileInfo compileInfo;
    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());

    auto holder = gert::TilingContextFaker()
                      .SetOpType("SoftplusV2")
                      .NodeIoNum(1, 1)
                      .IrInstanceNum({1})
                      .InputShapes({const_cast<gert::StorageShape*>(&inputShape)})
                      .OutputShapes({const_cast<gert::StorageShape*>(&outputShape)})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"beta", Ops::NN::AnyValue::CreateFrom<float>(beta)},
                                  {"threshold", Ops::NN::AnyValue::CreateFrom<float>(threshold)}})
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();
    auto context = holder.GetContext<gert::TilingContext>();
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    return optiling::SoftplusV2TilingFunc(context);
}

TEST(SoftplusV2ExceptionTiling, accepts_scalar_empty_and_zero_beta)
{
    gert::StorageShape scalar = {{}, {}};
    gert::StorageShape empty = {{2, 0, 3}, {2, 0, 3}};
    EXPECT_EQ(RunTiling(scalar, scalar), ge::GRAPH_SUCCESS);
    EXPECT_EQ(RunTiling(empty, empty, ge::DT_FLOAT16, ge::DT_FLOAT16, 0.0f), ge::GRAPH_SUCCESS);
}

TEST(SoftplusV2ExceptionTiling, rejects_rank_and_exact_shape_mismatch)
{
    gert::StorageShape rank9 = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape shapeA = {{2, 3}, {2, 3}};
    gert::StorageShape shapeB = {{3, 2}, {3, 2}};
    EXPECT_EQ(RunTiling(rank9, rank9), ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shapeA, shapeB), ge::GRAPH_FAILED);
}

TEST(SoftplusV2ExceptionTiling, rejects_unsupported_and_mismatched_dtype)
{
    gert::StorageShape shape = {{2, 3}, {2, 3}};
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_INT32, ge::DT_INT32), ge::GRAPH_FAILED);
    EXPECT_EQ(RunTiling(shape, shape, ge::DT_FLOAT, ge::DT_FLOAT16), ge::GRAPH_FAILED);
}

} // namespace
