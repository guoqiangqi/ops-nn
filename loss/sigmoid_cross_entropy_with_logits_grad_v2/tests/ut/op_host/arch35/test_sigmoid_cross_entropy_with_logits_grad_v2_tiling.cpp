/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "register/op_impl_registry.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "exe_graph/runtime/storage_shape.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../../../op_host/arch35/sigmoid_cross_entropy_with_logits_grad_v2_arch35_tiling.h"

using namespace ut_util;
using namespace std;
using namespace ge;

class SigmoidCrossEntropyWithLogitsGradV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SigmoidCrossEntropyWithLogitsGradV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SigmoidCrossEntropyWithLogitsGradV2Tiling TearDown" << std::endl; }
};

namespace {
// 负向/正向 tiling 公共执行器：InputShapes 中的 nullptr 表示对应输入实例缺失，
// reductionAttr 为空表示不设置 reduction 属性（触发属性空指针分支）
ge::graphStatus RunSigmoidGradV2TilingCase(const std::vector<gert::StorageShape*>& inputShapes,
                                           const std::vector<ge::DataType>& inputDtypes, ge::DataType outputDtype,
                                           const char* reductionAttr, bool withCompileInfo)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    optiling::SigmoidCrossEntropyWithLogitsGradV2CompileInfo compile_info;

    std::string op_type("SigmoidCrossEntropyWithLogitsGradV2");
    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    if (op_impl == nullptr || op_impl->tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());

    gert::TilingContextFaker faker;
    faker.SetOpType(op_type).NodeIoNum(5, 1).IrInstanceNum({1, 1, 1, 1, 1}).InputShapes(inputShapes);
    if (withCompileInfo) {
        faker.CompileInfo(&compile_info);
    }
    faker.PlatformInfo(reinterpret_cast<char*>(&platform_info));
    for (size_t i = 0; i < inputDtypes.size(); ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), inputDtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    faker.NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    if (reductionAttr != nullptr) {
        faker.NodeAttrs({{"reduction", Ops::NN::AnyValue::CreateFrom<std::string>(reductionAttr)}});
    }
    auto holder = faker.TilingData(param.get()).Workspace(ws_size).Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    if (tiling_context == nullptr || tiling_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    return op_impl->tiling(tiling_context);
}

ge::graphStatus RunSigmoidGradV2TilingParseCase(void* compileInfoOutput)
{
    string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 48}
                          })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform_info;
    platform_info.Init();

    std::string op_type("SigmoidCrossEntropyWithLogitsGradV2");
    auto* op_impl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    if (op_impl == nullptr || op_impl->tiling_parse == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(compile_info_string.c_str()),
                                      reinterpret_cast<void*>(&platform_info)})
                             .Outputs({compileInfoOutput})
                             .Build();
    auto* parse_context = kernel_holder.GetContext<gert::TilingParseContext>();
    if (parse_context == nullptr || parse_context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    parse_context->GetPlatformInfo()->Init();
    parse_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    parse_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    parse_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    return op_impl->tiling_parse(kernel_holder.GetContext<gert::KernelContext>());
}
} // namespace

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingMeanWithoutWeightSuccess)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_SUCCESS);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingNoneWithWeightAndPosWeightSuccess)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    gert::StorageShape weight = {{4, 8}, {4, 8}};
    gert::StorageShape posWeight = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, &weight, &posWeight},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "none", true),
              ge::GRAPH_SUCCESS);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectNullCompileInfo)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", false),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectNullPredictedDesc)
{
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({nullptr, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectNullTargetDesc)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, nullptr, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectNullDoutDesc)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, nullptr, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectTargetDtypeMismatch)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectDoutDtypeMismatch)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectWeightDtypeMismatch)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    gert::StorageShape weight = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, &weight, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectPosWeightDtypeMismatch)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    gert::StorageShape posWeight = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, &posWeight},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16},
                                         ge::DT_FLOAT, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectGradientDtypeMismatch)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT16, "mean", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectNullReductionAttr)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, nullptr, true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingRejectInvalidReductionValue)
{
    gert::StorageShape predicted = {{4, 8}, {4, 8}};
    gert::StorageShape target = {{4, 8}, {4, 8}};
    gert::StorageShape dout = {{4, 8}, {4, 8}};
    EXPECT_EQ(RunSigmoidGradV2TilingCase({&predicted, &target, &dout, nullptr, nullptr},
                                         {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
                                         ge::DT_FLOAT, "max", true),
              ge::GRAPH_FAILED);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingParseSuccess)
{
    optiling::SigmoidCrossEntropyWithLogitsGradV2CompileInfo compile_info;
    EXPECT_EQ(RunSigmoidGradV2TilingParseCase(&compile_info), ge::GRAPH_SUCCESS);
}

TEST_F(SigmoidCrossEntropyWithLogitsGradV2Tiling, TilingParseRejectNullCompileInfoPtr)
{
    EXPECT_EQ(RunSigmoidGradV2TilingParseCase(nullptr), ge::GRAPH_FAILED);
}
