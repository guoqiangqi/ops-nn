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
 * \file test_max_pool3d_grad_ndhwc_big_tiling.cpp
 * \brief tiling UT for MaxPool3DGrad NDHWC vector big-kernel template.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../../op_host/arch35/max_pool3d_grad_ndhwc_big_kernel_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;
using namespace Pool3DGradNameSpace;

class MaxPool3DGradNdhwcBigTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MaxPool3DGradNdhwcBigTiling SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MaxPool3DGradNdhwcBigTiling TearDown" << std::endl; }
};

static void RunNdhwcBigTilingCase(gert::StorageShape& xShape, gert::StorageShape& yShape, gert::StorageShape& dxShape,
                                  std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrList,
                                  ge::DataType dataType, uint64_t expectTilingKey, bool checkFactors = true)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;

    std::string op_type("MaxPool3DGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_TRUE(kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                           intrinsics);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrList)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tilingContext->GetTilingKey(), expectTilingKey);
    ASSERT_GT(tilingContext->GetBlockDim(), 0);
    const auto* tilingData = tilingContext->GetTilingData<MaxPool3DGradNDHWCBigKernelTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->nDim, static_cast<int64_t>(xShape.GetStorageShape().GetDim(0)));
    EXPECT_EQ(tilingData->cDim, static_cast<int64_t>(xShape.GetStorageShape().GetDim(4)));
    EXPECT_EQ(tilingData->dInDim, static_cast<int64_t>(xShape.GetStorageShape().GetDim(1)));
    EXPECT_EQ(tilingData->hInDim, static_cast<int64_t>(xShape.GetStorageShape().GetDim(2)));
    EXPECT_EQ(tilingData->wInDim, static_cast<int64_t>(xShape.GetStorageShape().GetDim(3)));
    EXPECT_EQ(tilingData->dOutDim, static_cast<int64_t>(yShape.GetStorageShape().GetDim(1)));
    EXPECT_EQ(tilingData->hOutDim, static_cast<int64_t>(yShape.GetStorageShape().GetDim(2)));
    EXPECT_EQ(tilingData->wOutDim, static_cast<int64_t>(yShape.GetStorageShape().GetDim(3)));
    if (checkFactors) {
        EXPECT_GT(tilingData->wFactor, 0);
        EXPECT_GT(tilingData->hFactor, 0);
        EXPECT_GT(tilingData->onceArgmaxCnt, 0);
        EXPECT_GT(tilingData->argmaxCoreNum, 0);
        EXPECT_GT(tilingData->gradCoreNum, 0);
        EXPECT_EQ(tilingData->usedCoreNum, std::max(tilingData->argmaxCoreNum, tilingData->gradCoreNum));
    }
    size_t* wsSizePtr = tilingContext->GetWorkspaceSizes(1);
    ASSERT_NE(wsSizePtr, nullptr);
    size_t expectWs = 16 * 1024 * 1024 + static_cast<size_t>(tilingData->nDim * tilingData->cDim * tilingData->dOutDim *
                                                             tilingData->hOutDim * tilingData->wOutDim) *
                                             sizeof(int32_t);
    EXPECT_GE(wsSizePtr[0], expectWs);
    EXPECT_EQ(tilingContext->GetBlockDim(), static_cast<uint32_t>(std::max(tilingData->usedCoreNum, int64_t{1})));
}

static void RunNdhwcInvalidCase(gert::StorageShape& xShape, gert::StorageShape& yShape, gert::StorageShape& dxShape,
                                std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrList, ge::DataType dataType,
                                bool expectFail = true)
{
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, dataType, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrList)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    auto status = gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext);
    if (expectFail) {
        EXPECT_NE(status, ge::GRAPH_SUCCESS);
    } else {
        EXPECT_EQ(status, ge::GRAPH_SUCCESS);
    }
}

static std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeAttrs(std::vector<int64_t> ksize,
                                                                        std::vector<int64_t> strides,
                                                                        std::string padding, std::vector<int64_t> pads)
{
    return {{"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(ksize)},
            {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(strides)},
            {"padding", Ops::NN::AnyValue::CreateFrom<string>(padding)},
            {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>(pads)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_calculated_fp16)
{
    gert::StorageShape xShape = {{2, 4, 6, 7, 64}, {2, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{2, 2, 3, 3, 64}, {2, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{2, 4, 6, 7, 64}, {2, 4, 6, 7, 64}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("CALCULATED")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    RunNdhwcBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_same_fp32)
{
    gert::StorageShape xShape = {{2, 4, 6, 7, 8}, {2, 4, 6, 7, 8}};
    gert::StorageShape yShape = {{2, 2, 3, 4, 8}, {2, 2, 3, 4, 8}};
    gert::StorageShape dxShape = {{2, 4, 6, 7, 8}, {2, 4, 6, 7, 8}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("SAME")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    RunNdhwcBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_bf16_batch2)
{
    gert::StorageShape xShape = {{2, 8, 16, 16, 64}, {2, 8, 16, 16, 64}};
    gert::StorageShape yShape = {{2, 4, 8, 8, 64}, {2, 4, 8, 8, 64}};
    gert::StorageShape dxShape = {{2, 8, 16, 16, 64}, {2, 8, 16, 16, 64}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 3, 3, 3, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("VALID")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    RunNdhwcBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_BF16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_pad_overlap_stride1)
{
    gert::StorageShape xShape = {{1, 5, 5, 5, 32}, {1, 5, 5, 5, 32}};
    gert::StorageShape yShape = {{1, 5, 5, 5, 32}, {1, 5, 5, 5, 32}};
    gert::StorageShape dxShape = {{1, 5, 5, 5, 32}, {1, 5, 5, 5, 32}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 1, 1, 1, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("CALCULATED")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 1, 1, 1, 1, 1})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    RunNdhwcBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_same_c8_fp16_reject)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    gert::StorageShape yShape = {{1, 2, 3, 4, 8}, {1, 2, 3, 4, 8}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("SAME")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext);
    ASSERT_NE(tilingContext->GetTilingKey(), GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_pads_too_large_reject)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 8}, {1, 2, 3, 3, 8}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("CALCULATED")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({2, 2, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_zero_stride_reject)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 8}, {1, 2, 3, 3, 8}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 0, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("CALCULATED")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_many_cores_small_out)
{
    gert::StorageShape xShape = {{1, 2, 2, 2, 64}, {1, 2, 2, 2, 64}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 64}, {1, 1, 1, 1, 64}};
    gert::StorageShape dxShape = {{1, 2, 2, 2, 64}, {1, 2, 2, 2, 64}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("VALID")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    RunNdhwcBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, ndhwc_big_kernel_bf16_c128)
{
    gert::StorageShape xShape = {{1, 4, 8, 8, 128}, {1, 4, 8, 8, 128}};
    gert::StorageShape yShape = {{1, 2, 4, 4, 128}, {1, 2, 4, 4, 128}};
    gert::StorageShape dxShape = {{1, 4, 8, 8, 128}, {1, 4, 8, 8, 128}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("CALCULATED")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NDHWC")}};
    RunNdhwcBigTilingCase(xShape, yShape, dxShape, attrs, ge::DT_BF16, GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_dims_3d)
{
    gert::StorageShape xShape = {{4, 6, 7, 8}, {4, 6, 7, 8}};
    gert::StorageShape yShape = {{2, 3, 3, 8}, {2, 3, 3, 8}};
    gert::StorageShape dxShape = {{4, 6, 7, 8}, {4, 6, 7, 8}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "VALID", {0, 0, 0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_x_dim_zero)
{
    gert::StorageShape xShape = {{1, 0, 6, 7, 64}, {1, 0, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 1, 3, 4, 64}, {1, 1, 3, 4, 64}};
    gert::StorageShape dxShape = {{1, 0, 6, 7, 64}, {1, 0, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "VALID", {0, 0, 0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_ksize_list_size)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 64}, {1, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 2, 1}, {1, 2, 2, 2, 1}, "VALID", {0, 0, 0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_strides_list_size)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 64}, {1, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 1}, "VALID", {0, 0, 0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_pads_list_size)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 64}, {1, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "CALCULATED", {0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_ksize_value_zero)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 64}, {1, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 0, 2, 1}, {1, 2, 2, 2, 1}, "VALID", {0, 0, 0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_pads_negative)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 64}, {1, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "CALCULATED", {-1, 0, 0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_FLOAT16);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_invalid_x_dtype_int32)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 64}, {1, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "VALID", {0, 0, 0, 0, 0, 0});
    RunNdhwcInvalidCase(xShape, yShape, dxShape, attrs, ge::DT_INT32);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, tiling_ncdhw_not_taken_by_ndhwc_template)
{
    gert::StorageShape xShape = {{1, 64, 4, 6, 7}, {1, 64, 4, 6, 7}};
    gert::StorageShape yShape = {{1, 64, 2, 3, 3}, {1, 64, 2, 3, 3}};
    gert::StorageShape dxShape = {{1, 64, 4, 6, 7}, {1, 64, 4, 6, 7}};
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"ksize", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"strides", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({1, 2, 2, 2, 1})},
        {"padding", Ops::NN::AnyValue::CreateFrom<string>("VALID")},
        {"pads", Ops::NN::AnyValue::CreateFrom<vector<int64_t>>({0, 0, 0, 0, 0, 0})},
        {"data_format", Ops::NN::AnyValue::CreateFrom<string>("NCDHW")}};
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext);
    ASSERT_NE(tilingContext->GetTilingKey(), GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}

TEST_F(MaxPool3DGradNdhwcBigTiling, split_factors_locked_fp16_c64)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    gert::StorageShape yShape = {{1, 2, 3, 3, 64}, {1, 2, 3, 3, 64}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 64}, {1, 4, 6, 7, 64}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "CALCULATED", {0, 0, 0, 0, 0, 0});
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext), ge::GRAPH_SUCCESS);
    const auto* tilingData = tilingContext->GetTilingData<MaxPool3DGradNDHWCBigKernelTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->wFactor, 2);
    EXPECT_EQ(tilingData->hFactor, 2);
    EXPECT_EQ(tilingData->argmaxCoreNum, 18);
    EXPECT_EQ(tilingData->gradCoreNum, 40);
    EXPECT_EQ(tilingData->usedCoreNum, 40);
    EXPECT_EQ(tilingData->argmaxBlockFactor, 0);
    EXPECT_EQ(tilingData->argmaxBlockTail, 18);
    EXPECT_EQ(tilingData->gradBlockFactor, 4);
    EXPECT_EQ(tilingData->gradBlockTail, 8);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, split_factors_locked_fp32_c8)
{
    gert::StorageShape xShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    gert::StorageShape yShape = {{1, 2, 3, 4, 8}, {1, 2, 3, 4, 8}};
    gert::StorageShape dxShape = {{1, 4, 6, 7, 8}, {1, 4, 6, 7, 8}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "SAME", {0, 0, 0, 0, 0, 0});
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext), ge::GRAPH_SUCCESS);
    const auto* tilingData = tilingContext->GetTilingData<MaxPool3DGradNDHWCBigKernelTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->wFactor, 2);
    EXPECT_EQ(tilingData->hFactor, 2);
    EXPECT_EQ(tilingData->gradBlockFactor, 4);
    EXPECT_EQ(tilingData->gradBlockTail, 8);
}

TEST_F(MaxPool3DGradNdhwcBigTiling, reject_over_int32_elements)
{
    int64_t big = 16384;
    gert::StorageShape xShape = {{1, big, big, 1, 8}, {1, big, big, 1, 8}};
    gert::StorageShape yShape = {{1, 8192, 8192, 1, 8}, {1, 8192, 8192, 1, 8}};
    gert::StorageShape dxShape = {{1, big, big, 1, 8}, {1, big, big, 1, 8}};
    auto attrs = MakeAttrs({1, 2, 2, 2, 1}, {1, 2, 2, 2, 1}, "VALID", {0, 0, 0, 0, 0, 0});
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    string COMPILE_INFO_STRING = R"({
    "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
    "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
    "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
    "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": 40}})";
    GetPlatFormInfos(COMPILE_INFO_STRING.c_str(), socInfos, aicoreSpec, intrinsics);
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::Tiling4Pool3DGradCompileInfo compileInfo;
    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(COMPILE_INFO_STRING.c_str()),
                                     reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();
    ASSERT_EQ(gert::OpImplRegistry::GetInstance()
                  .GetOpImpl("MaxPool3DGrad")
                  ->tiling_parse(kernelHolder.GetContext<gert::KernelContext>()),
              ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(4);
    auto wsSize = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("MaxPool3DGrad")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&xShape, &yShape, &yShape})
                      .OutputShapes({&dxShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_NDHWC, ge::FORMAT_NDHWC)
                      .NodeAttrs(attrs)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();
    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    gert::OpImplRegistry::GetInstance().GetOpImpl("MaxPool3DGrad")->tiling(tilingContext);
    ASSERT_NE(tilingContext->GetTilingKey(), GET_TPL_TILING_KEY(TPL_INT32, 0, 1, 0, 0));
}
