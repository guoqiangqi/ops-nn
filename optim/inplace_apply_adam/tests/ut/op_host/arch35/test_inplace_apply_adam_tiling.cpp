/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <iostream>
#include <string>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "../../../../op_kernel/arch35/inplace_apply_adam_tiling_data.h"

using namespace ge;
using namespace ut_util;

namespace optiling {
struct InplaceApplyAdamCompileInfo {};
} // namespace optiling

class InplaceApplyAdamTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InplaceApplyAdamTilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "InplaceApplyAdamTilingTest TearDown" << std::endl; }
};

struct AdamTilingOverrides {
    int32_t dtypeInputIndex = -1;
    ge::DataType inputDtype = ge::DT_UNDEFINED;
    int32_t dtypeOutputIndex = -1;
    ge::DataType outputDtype = ge::DT_UNDEFINED;
    int32_t shapeInputIndex = -1;
    gert::StorageShape* inputShape = nullptr;
    int32_t formatInputIndex = -1;
    int32_t formatOutputIndex = -1;
    bool useLocking = false;
    bool setUseLocking = false;
    bool useNesterov = false;
};

// 输入顺序: var(0), m(1), v(2), beta1_power(3), beta2_power(4), lr(5), beta1(6), beta2(7), epsilon(8), grad(9)
// 输出顺序: var(0), m(1), v(2)
// 属性顺序: use_locking(0), use_nesterov(1)
static void DoTilingTest(ge::DataType varDtype, gert::StorageShape& varShape, gert::StorageShape& scalarShape,
                         bool useNesterov, ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS,
                         gert::StorageShape* mShape = nullptr, gert::StorageShape* vShape = nullptr,
                         gert::StorageShape* gradShape = nullptr, ge::Format inputFormat = ge::FORMAT_ND,
                         const AdamTilingOverrides& overrides = {})
{
    std::string opType("InplaceApplyAdam");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    string compileInfoStr = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64}
    })";
    map<string, string> socInfos, aicoreSpec, intrinsics;
    GetPlatFormInfos(compileInfoStr.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::InplaceApplyAdamCompileInfo compileInfo;

    auto param = gert::TilingData::CreateCap(8192);
    ASSERT_NE(param, nullptr);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(32);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    gert::StorageShape* effectiveMShape = mShape == nullptr ? &varShape : mShape;
    gert::StorageShape* effectiveVShape = vShape == nullptr ? &varShape : vShape;
    gert::StorageShape* effectiveGradShape = gradShape == nullptr ? &varShape : gradShape;
    std::array<ge::DataType, 10> inputDtypes = {varDtype, varDtype, varDtype, varDtype, varDtype,
                                                varDtype, varDtype, varDtype, varDtype, varDtype};
    std::array<gert::StorageShape*, 10> inputShapes = {&varShape,    effectiveMShape,   effectiveVShape, &scalarShape,
                                                       &scalarShape, &scalarShape,      &scalarShape,    &scalarShape,
                                                       &scalarShape, effectiveGradShape};
    std::array<ge::Format, 10> inputFormats = {inputFormat,   ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                                               ge::FORMAT_ND, ge::FORMAT_ND};
    std::array<ge::Format, 3> outputFormats = {ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
    if (overrides.dtypeInputIndex >= 0) {
        ASSERT_LT(overrides.dtypeInputIndex, static_cast<int32_t>(inputDtypes.size()));
        inputDtypes[static_cast<size_t>(overrides.dtypeInputIndex)] = overrides.inputDtype;
    }
    if (overrides.shapeInputIndex >= 0) {
        ASSERT_LT(overrides.shapeInputIndex, static_cast<int32_t>(inputShapes.size()));
        ASSERT_NE(overrides.inputShape, nullptr);
        inputShapes[static_cast<size_t>(overrides.shapeInputIndex)] = overrides.inputShape;
    }
    if (overrides.formatInputIndex >= 0) {
        ASSERT_LT(overrides.formatInputIndex, static_cast<int32_t>(inputFormats.size()));
        inputFormats[static_cast<size_t>(overrides.formatInputIndex)] = ge::FORMAT_NCHW;
    }
    if (overrides.formatOutputIndex >= 0) {
        ASSERT_LT(overrides.formatOutputIndex, static_cast<int32_t>(outputFormats.size()));
        outputFormats[static_cast<size_t>(overrides.formatOutputIndex)] = ge::FORMAT_NCHW;
    }

    auto holder = gert::TilingContextFaker()
                      .SetOpType(opType)
                      .NodeIoNum(10, 3)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({inputShapes[0], inputShapes[1], inputShapes[2], inputShapes[3], inputShapes[4],
                                    inputShapes[5], inputShapes[6], inputShapes[7], inputShapes[8], inputShapes[9]})
                      .OutputShapes({&varShape, &varShape, &varShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, inputDtypes[0], inputFormats[0], inputFormats[0])
                      .NodeInputTd(1, inputDtypes[1], inputFormats[1], inputFormats[1])
                      .NodeInputTd(2, inputDtypes[2], inputFormats[2], inputFormats[2])
                      .NodeInputTd(3, inputDtypes[3], inputFormats[3], inputFormats[3])
                      .NodeInputTd(4, inputDtypes[4], inputFormats[4], inputFormats[4])
                      .NodeInputTd(5, inputDtypes[5], inputFormats[5], inputFormats[5])
                      .NodeInputTd(6, inputDtypes[6], inputFormats[6], inputFormats[6])
                      .NodeInputTd(7, inputDtypes[7], inputFormats[7], inputFormats[7])
                      .NodeInputTd(8, inputDtypes[8], inputFormats[8], inputFormats[8])
                      .NodeInputTd(9, inputDtypes[9], inputFormats[9], inputFormats[9])
                      .NodeOutputTd(0, varDtype, outputFormats[0], outputFormats[0])
                      .NodeOutputTd(1, varDtype, outputFormats[1], outputFormats[1])
                      .NodeOutputTd(2, varDtype, outputFormats[2], outputFormats[2])
                      .NodeAttrs({{"use_locking", Ops::NN::AnyValue::CreateFrom<bool>(overrides.useLocking)},
                                  {"use_nesterov", Ops::NN::AnyValue::CreateFrom<bool>(useNesterov)}})
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ASSERT_NE(ctx->GetPlatformInfo(), nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(ctx), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        auto tilingData = reinterpret_cast<InplaceApplyAdamTilingData*>(ctx->GetRawTilingData()->GetData());
        ASSERT_NE(tilingData, nullptr);
        const int64_t expectElements = varShape.GetStorageShape().GetShapeSize();
        EXPECT_EQ(tilingData->totalElements, expectElements);
        if (expectElements > 0) {
            EXPECT_GT(tilingData->chunkSize, 0);
        }
        EXPECT_EQ(tilingData->useNesterov, useNesterov ? 1 : 0);
    }
}

TEST_F(InplaceApplyAdamTilingTest, tiling_fp32_1d)
{
    gert::StorageShape varShape = {{1024}, {1024}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_fp32_1d_nesterov)
{
    gert::StorageShape varShape = {{256}, {256}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, true);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_fp16_2d)
{
    gert::StorageShape varShape = {{4, 64}, {4, 64}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT16, varShape, scalarShape, false);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_bf16_2d)
{
    gert::StorageShape varShape = {{4, 64}, {4, 64}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_BF16, varShape, scalarShape, true);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_scalar_inputs_zero_dim)
{
    gert::StorageShape varShape = {{128}, {128}};
    gert::StorageShape scalarShape = {{}, {}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_scalar_var)
{
    gert::StorageShape varShape = {{}, {}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_empty_tensor)
{
    gert::StorageShape varShape = {{0}, {0}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_large_tensor_multicore)
{
    gert::StorageShape varShape = {{1, 4096, 4096}, {1, 4096, 4096}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_unsupported_dtype_rejected)
{
    gert::StorageShape varShape = {{16}, {16}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_INT32, varShape, scalarShape, false, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_m_dtype_mismatch_rejected)
{
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape scalarShape = {{1}, {1}};
    AdamTilingOverrides overrides;
    overrides.dtypeInputIndex = 1;
    overrides.inputDtype = ge::DT_FLOAT16;
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, nullptr, ge::FORMAT_ND,
                 overrides);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_lr_dtype_mismatch_rejected)
{
    gert::StorageShape varShape = {{4, 8}, {4, 8}};
    gert::StorageShape scalarShape = {{1}, {1}};
    AdamTilingOverrides overrides;
    overrides.dtypeInputIndex = 5;
    overrides.inputDtype = ge::DT_FLOAT16;
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, nullptr, ge::FORMAT_ND,
                 overrides);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_grad_shape_mismatch_rejected)
{
    gert::StorageShape varShape = {{2, 6}, {2, 6}};
    gert::StorageShape gradShape = {{3, 4}, {3, 4}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, &gradShape);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_m_shape_mismatch_rejected)
{
    gert::StorageShape varShape = {{2, 6}, {2, 6}};
    gert::StorageShape mShape = {{3, 4}, {3, 4}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, &mShape);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_non_scalar_lr_rejected)
{
    gert::StorageShape varShape = {{16}, {16}};
    gert::StorageShape scalarShape = {{1, 4}, {1, 4}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_unsupported_input_format_rejected)
{
    gert::StorageShape varShape = {{1, 2, 3, 4}, {1, 2, 3, 4}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, nullptr,
                 ge::FORMAT_NCHW);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_unsupported_output_format_rejected)
{
    gert::StorageShape varShape = {{1, 2, 3, 4}, {1, 2, 3, 4}};
    gert::StorageShape scalarShape = {{1}, {1}};
    AdamTilingOverrides overrides;
    overrides.formatOutputIndex = 0;
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, nullptr, ge::FORMAT_ND,
                 overrides);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_rank_9_rejected)
{
    gert::StorageShape varShape = {{1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2}};
    gert::StorageShape scalarShape = {{1}, {1}};
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_use_locking_rejected)
{
    gert::StorageShape varShape = {{16}, {16}};
    gert::StorageShape scalarShape = {{1}, {1}};
    AdamTilingOverrides overrides;
    overrides.useLocking = true;
    DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, nullptr, ge::FORMAT_ND,
                 overrides);
}

TEST_F(InplaceApplyAdamTilingTest, tiling_each_input_unsupported_dtype_rejected)
{
    gert::StorageShape varShape = {{4}, {4}};
    gert::StorageShape scalarShape = {{1}, {1}};
    for (int32_t i = 0; i < 10; ++i) {
        SCOPED_TRACE("input index " + std::to_string(i));
        AdamTilingOverrides overrides;
        overrides.dtypeInputIndex = i;
        overrides.inputDtype = ge::DT_INT8;
        DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, nullptr,
                     ge::FORMAT_ND, overrides);
    }
}

TEST_F(InplaceApplyAdamTilingTest, tiling_each_input_format_rejected)
{
    gert::StorageShape varShape = {{1, 1, 1, 1}, {1, 1, 1, 1}};
    gert::StorageShape scalarShape = {{1}, {1}};
    for (int32_t i = 0; i < 10; ++i) {
        SCOPED_TRACE("input index " + std::to_string(i));
        AdamTilingOverrides overrides;
        overrides.formatInputIndex = i;
        DoTilingTest(ge::DT_FLOAT, varShape, scalarShape, false, ge::GRAPH_FAILED, nullptr, nullptr, nullptr,
                     ge::FORMAT_ND, overrides);
    }
}
