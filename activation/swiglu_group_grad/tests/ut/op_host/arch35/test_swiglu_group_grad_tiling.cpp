/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <map>
#include <string>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include <gtest/gtest.h>
#include "kernel_run_context_facker.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "register/op_impl_registry.h"
#include "test_cube_util.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../../op_host/swiglu_group_grad_tiling.h"

namespace {

struct TilingCase {
    ge::DataType gradYDtype = ge::DT_FLOAT16;
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType weightDtype = ge::DT_FLOAT;
    ge::DataType yOriginDtype = ge::DT_FLOAT16;
    ge::DataType groupIndexDtype = ge::DT_INT64;
    ge::DataType gradXDtype = ge::DT_FLOAT16;
    gert::StorageShape gradYShape = {{8, 4096}, {8, 4096}};
    gert::StorageShape xShape = {{8, 8192}, {8, 8192}};
    gert::StorageShape weightShape = {{8, 1}, {8, 1}};
    gert::StorageShape yOriginShape = {{8, 4096}, {8, 4096}};
    gert::StorageShape groupIndexShape = {{2}, {2}};
    gert::StorageShape gradXShape = {{8, 8192}, {8, 8192}};
    gert::StorageShape gradWeightShape = {{8, 1}, {8, 1}};
    float clampLimit = 0.0f;
    bool hasWeight = false;
    bool hasYOrigin = false;
    bool hasGroupIndex = false;
    ge::graphStatus status = ge::GRAPH_SUCCESS;
};

class SwigluGroupGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SwigluGroupGradTilingTest SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "SwigluGroupGradTilingTest TearDown" << std::endl;
    }
};

void ExecuteTilingCase(const TilingCase& tc)
{
    const std::string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64}
                          })";
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    optiling::SwigluGroupGradCompileInfo compileInfo;

    const std::string opType("SwigluGroupGrad");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    auto tilingParseFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling_parse;

    auto kernelHolder = gert::KernelRunContextFaker()
                            .KernelIONum(2, 1)
                            .Inputs({const_cast<char*>(compileInfoString.c_str()), reinterpret_cast<void*>(&platformInfo)})
                            .Outputs({&compileInfo})
                            .Build();

    auto* parsePlatform = kernelHolder.GetContext<gert::TilingParseContext>()->GetPlatformInfo();
    ASSERT_TRUE(parsePlatform->Init());
    parsePlatform->SetPlatformRes("SoCInfo", socInfos);
    parsePlatform->SetPlatformRes("AICoreSpec", aicoreSpec);
    parsePlatform->SetCoreNumByCoreType("AICore");
    parsePlatform->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    parsePlatform->SetPlatformRes("version", socVersions);
    ASSERT_EQ(tilingParseFunc(kernelHolder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto* workspaceSizes = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHolder.get());
    ASSERT_NE(tilingData, nullptr);

    gert::StorageShape gradYShape = tc.gradYShape;
    gert::StorageShape xShape = tc.xShape;
    gert::StorageShape weightShape = tc.weightShape;
    gert::StorageShape yOriginShape = tc.yOriginShape;
    gert::StorageShape groupIndexShape = tc.groupIndexShape;
    gert::StorageShape gradXShape = tc.gradXShape;
    gert::StorageShape gradWeightShape = tc.gradWeightShape;

    // 5 inputs: grad_y, x, weight(opt), y_origin(opt), group_index(opt)
    // 2 outputs: grad_x, grad_weight(opt)
    std::vector<uint32_t> inputInstanceNum = {1, 1,
        tc.hasWeight ? 1U : 0U,
        tc.hasYOrigin ? 1U : 0U,
        tc.hasGroupIndex ? 1U : 0U};

    std::vector<gert::StorageShape*> inputShapes = {&gradYShape, &xShape};
    if (tc.hasWeight) { inputShapes.push_back(&weightShape); }
    if (tc.hasYOrigin) { inputShapes.push_back(&yOriginShape); }
    if (tc.hasGroupIndex) { inputShapes.push_back(&groupIndexShape); }

    std::vector<gert::StorageShape*> outputShapes = {&gradXShape};
    if (tc.hasWeight) { outputShapes.push_back(&gradWeightShape); }

    gert::TilingContextFaker contextFaker;
    contextFaker.SetOpType(opType)
        .NodeIoNum(5, 2)
        .IrInstanceNum(inputInstanceNum)
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, tc.gradYDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(1, tc.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, tc.gradXDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(tc.clampLimit)}})
        .TilingData(tilingData.get())
        .Workspace(workspaceSizes);

    int32_t inputTdIndex = 2;
    if (tc.hasWeight) {
        contextFaker.NodeInputTd(inputTdIndex++, tc.weightDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.hasYOrigin) {
        contextFaker.NodeInputTd(inputTdIndex++, tc.yOriginDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.hasGroupIndex) {
        contextFaker.NodeInputTd(inputTdIndex++, tc.groupIndexDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (tc.hasWeight) {
        contextFaker.NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }

    auto holder = contextFaker.Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tilingContext, nullptr);
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socVersions);

    EXPECT_EQ(tilingFunc(tilingContext), tc.status);
}

TEST_F(SwigluGroupGradTilingTest, basic_fp16_no_optional)
{
    TilingCase tc;
    ExecuteTilingCase(tc);
}

TEST_F(SwigluGroupGradTilingTest, basic_bf16_with_weight)
{
    TilingCase tc;
    tc.gradYDtype = ge::DT_BF16;
    tc.xDtype = ge::DT_BF16;
    tc.yOriginDtype = ge::DT_BF16;
    tc.gradXDtype = ge::DT_BF16;
    tc.gradYShape = {{32, 64}, {32, 64}};
    tc.xShape = {{32, 128}, {32, 128}};
    tc.yOriginShape = {{32, 64}, {32, 64}};
    tc.gradXShape = {{32, 128}, {32, 128}};
    tc.hasWeight = true;
    tc.hasYOrigin = true;
    ExecuteTilingCase(tc);
}

TEST_F(SwigluGroupGradTilingTest, fp32_with_clamp)
{
    TilingCase tc;
    tc.gradYDtype = ge::DT_FLOAT;
    tc.xDtype = ge::DT_FLOAT;
    tc.yOriginDtype = ge::DT_FLOAT;
    tc.gradXDtype = ge::DT_FLOAT;
    tc.gradYShape = {{8, 256}, {8, 256}};
    tc.xShape = {{8, 512}, {8, 512}};
    tc.gradXShape = {{8, 512}, {8, 512}};
    tc.clampLimit = 5.0f;
    ExecuteTilingCase(tc);
}

TEST_F(SwigluGroupGradTilingTest, fp16_with_group_index)
{
    TilingCase tc;
    tc.gradYShape = {{64, 128}, {64, 128}};
    tc.xShape = {{64, 256}, {64, 256}};
    tc.gradXShape = {{64, 256}, {64, 256}};
    tc.hasGroupIndex = true;
    ExecuteTilingCase(tc);
}

TEST_F(SwigluGroupGradTilingTest, all_optional_inputs)
{
    TilingCase tc;
    tc.gradYShape = {{32, 64}, {32, 64}};
    tc.xShape = {{32, 128}, {32, 128}};
    tc.yOriginShape = {{32, 64}, {32, 64}};
    tc.gradXShape = {{32, 128}, {32, 128}};
    tc.hasWeight = true;
    tc.hasYOrigin = true;
    tc.hasGroupIndex = true;
    tc.clampLimit = 3.0f;
    ExecuteTilingCase(tc);
}
} // namespace
