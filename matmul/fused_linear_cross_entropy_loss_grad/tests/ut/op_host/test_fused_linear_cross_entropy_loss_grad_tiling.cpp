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
#include <cstring>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "array_ops.h"
#include "kernel_run_context_facker.h"
#include "ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "kernel_tiling/kernel_tiling.h"
#include "tiling/matmul/matmul_tilingdata.h"
#include "tiling/platform/platform_ascendc.h"

using namespace std;
using namespace ge;

class FusedLinearCrossEntropyLossGradTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FusedLinearCrossEntropyLossGradTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FusedLinearCrossEntropyLossGradTiling TearDown" << std::endl; }
};

void TilingTest(std::string opName, bool isMemFriendly, // false: high-perf, true: mem
                std::initializer_list<int64_t>& input, std::initializer_list<int64_t>& weight,
                std::initializer_list<int64_t>& softmax, std::initializer_list<int64_t>& target_mask,
                std::initializer_list<int64_t>& masked_target, std::initializer_list<int64_t>& grad_output,
                std::initializer_list<int64_t>& logits_max, std::initializer_list<int64_t>& sum_exp_logits,
                std::initializer_list<int64_t>& grad_input, std::initializer_list<int64_t>& grad_weight,
                ge::DataType dataTypeFp, ge::DataType dataTypeInt, ge::DataType dataTypeBool,
                const ge::graphStatus status, int coreNum = 24, const std::string& shortSocVersion = "Ascend910B",
                const std::string& npuArch = "2201", int expectedUbTilingValid = -1)
{
    std::string op_type(opName);
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    // coreNum: 24=910B1(A2), 28=ascend950(满核)
    string compile_info_string = string(R"({
    "hardware_info": {"BT_SIZE": 1024, "load3d_constraints": "unknown", "Intrinsic_fix_pipe_l0c2out": true,
    "Intrinsic_data_move_l12ub": false, "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 196608, "L2_SIZE": 201326592, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
    "CORE_NUM": )") + std::to_string(coreNum) +
                                 "}\n    }";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    if (shortSocVersion == "Ascend950") {
        soc_infos["core_type_list"] = "AICore,VectorCore";
        soc_infos["cube_core_cnt"] = std::to_string(coreNum);
        soc_infos["vector_core_cnt"] = std::to_string(coreNum * 2);
    }
    // soc 版本: 950 用例经该 mock 命中 tiling 内 SocVersion::ASCEND950 分支(覆盖 SetScheduleMode 声明)
    map<string, string> soc_version = {{"Short_SoC_version", shortSocVersion}, {"NpuArch", npuArch}};
    if (expectedUbTilingValid >= 0) {
        soc_version["SoC_version"] = "Ascend950PR_9599";
    }
    // platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    // compile info
    struct FusedLinearCrossEntropyLossGradCompileInfo {};
    FusedLinearCrossEntropyLossGradCompileInfo compile_info;
    // tilingParseFunc simulate，没有实质tilingParse的可以跳过
    // auto kernel_holder =
    //     gert::KernelRunContextFaker()
    //         .KernelIONum(6, 2)
    //         .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
    //         .Outputs({&compile_info})
    //         .Build();
    // ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    // kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    // kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec",
    // aicore_spec);
    // kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    // kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
    //                                                                                         intrinsics);
    // ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    ASSERT_NE(param, nullptr);
    // workspace_size_holer不可太大
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());

    gert::StorageShape input_ss = {input, input};
    gert::StorageShape weight_ss = {weight, weight};
    gert::StorageShape softmax_ss = {softmax, softmax};
    gert::StorageShape target_mask_ss = {target_mask, target_mask};
    gert::StorageShape masked_target_ss = {masked_target, masked_target};
    gert::StorageShape grad_output_ss = {grad_output, grad_output};
    gert::StorageShape logits_max_ss = {logits_max, logits_max};
    gert::StorageShape sum_exp_logits_ss = {sum_exp_logits, sum_exp_logits};

    gert::StorageShape grad_input_ss = {grad_input, grad_input};
    gert::StorageShape grad_weight_ss = {grad_weight, grad_weight};

    // tilingParseFunc simulate
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(8, 2)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1}) // 输入数量个"1"
                      .InputShapes({&grad_output_ss, &input_ss, &weight_ss, &target_mask_ss, &masked_target_ss,
                                    (isMemFriendly) ? &logits_max_ss : nullptr,
                                    (isMemFriendly) ? &sum_exp_logits_ss : nullptr,
                                    (isMemFriendly) ? nullptr : &softmax_ss})
                      .OutputShapes({&grad_input_ss, &grad_weight_ss})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, dataTypeFp, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, dataTypeFp, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, dataTypeBool, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, dataTypeInt, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, dataTypeFp, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, dataTypeFp, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    // workspaces nullptr return failed
    const auto tilingStatus = tiling_func(tiling_context);
    EXPECT_EQ(tilingStatus, status);
    if (tilingStatus == ge::GRAPH_SUCCESS && expectedUbTilingValid >= 0) {
        const platform_ascendc::PlatformAscendC platform(tiling_context->GetPlatformInfo());
        EXPECT_EQ(platform.GetCoreNumAic(), 28U);
        EXPECT_EQ(tiling_context->GetPlatformInfo()->GetCoreNumByType("VectorCore"), 56U);
        EXPECT_EQ(tiling_context->GetTilingKey(), 101U);
        // Four TCubeTiling fields precede mm0UbTilingValid in the serialized
        // memory-friendly tiling. Use the framework's own serialized struct
        // size and alignment instead of sizeof(TilingDef), which is a host class.
        optiling::TCubeTiling cubeLayout;
        const size_t cubeBytes = cubeLayout.GetDataSize();
        size_t validOffset = 0;
        for (int field = 0; field < 4; ++field) {
            validOffset = (validOffset + 7U) & ~size_t(7U);
            validOffset += cubeBytes;
        }
        validOffset = (validOffset + 3U) & ~size_t(3U);
        const auto* rawTiling = tiling_context->GetRawTilingData();
        ASSERT_GE(rawTiling->GetDataSize(), validOffset + sizeof(uint32_t));
        uint32_t actualUbTilingValid = 0;
        std::memcpy(&actualUbTilingValid, static_cast<const uint8_t*>(rawTiling->GetData()) + validOffset,
                    sizeof(actualUbTilingValid));
        EXPECT_EQ(actualUbTilingValid, static_cast<uint32_t>(expectedUbTilingValid));
        if (expectedUbTilingValid == 1) {
            ASSERT_EQ(sizeof(AscendC::tiling::TCubeTiling), cubeBytes);
            AscendC::tiling::TCubeTiling mm0GmTiling;
            std::memcpy(&mm0GmTiling, rawTiling->GetData(), sizeof(mm0GmTiling));
            AscendC::tiling::TCubeTiling mm0UbTiling;
            const size_t mm0UbOffset = (cubeBytes + 7U) & ~size_t(7U);
            std::memcpy(&mm0UbTiling, static_cast<const uint8_t*>(rawTiling->GetData()) + mm0UbOffset,
                        sizeof(mm0UbTiling));
            EXPECT_EQ(mm0UbTiling.singleCoreM, 128);
            EXPECT_EQ(mm0UbTiling.singleCoreN, 256);
            EXPECT_EQ(mm0UbTiling.baseM, 128);
            EXPECT_EQ(mm0UbTiling.baseN, 256);
            EXPECT_EQ(mm0UbTiling.baseK, 64);
            EXPECT_EQ(mm0GmTiling.baseM, mm0UbTiling.baseM);
            EXPECT_EQ(mm0GmTiling.baseN, mm0UbTiling.baseN);
            EXPECT_EQ(mm0GmTiling.baseK, mm0UbTiling.baseK);
            EXPECT_EQ(mm0GmTiling.singleCoreK, mm0UbTiling.singleCoreK);
            EXPECT_EQ(mm0GmTiling.stepKa, mm0UbTiling.stepKa);
            EXPECT_EQ(mm0GmTiling.stepKb, mm0UbTiling.stepKb);
            EXPECT_EQ(mm0GmTiling.iterateOrder, mm0UbTiling.iterateOrder);
        }
    }
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_fp16_int32_bool_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_bf16_int32_bool_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_BF16, ge::DT_INT32, ge::DT_BOOL,
               status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_bt_gt_boundary_succcess)
{
    int64_t bt = 32768;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_bt_gt_65536_failed)
{
    int64_t bt = 77568;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_FAILED;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_v_lt_512B_failed)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 100;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_FAILED;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_v_gt_65280_failed)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 77568;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_FAILED;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_h_gt_65535_failed)
{
    int64_t bt = 8192;
    int64_t h = 77568;
    int64_t v = 19392;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_FAILED;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling,
       fused_linear_cross_entropy_loss_grad_tiling_partial_branch_not_implement_failed)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 32768; // 196608->24572
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_FAILED;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling,
       fused_linear_cross_entropy_loss_grad_mem_friendly_tiling_fp16_int32_bool_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};
    std::initializer_list<int64_t> softmax = {bt, v};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", true, input, weight, softmax, target_mask, masked_target, grad_output,
               logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling,
       fused_linear_cross_entropy_loss_grad_mem_friendly_tiling_bf16_int32_bool_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};
    std::initializer_list<int64_t> softmax = {bt, v};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", true, input, weight, softmax, target_mask, masked_target, grad_output,
               logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_BF16, ge::DT_INT32, ge::DT_BOOL, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_mem_friendly_tiling_big_H_success)
{
    int64_t bt = 8192;
    int64_t h = 65535;
    int64_t v = 19392;
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};
    std::initializer_list<int64_t> softmax = {bt, v};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", true, input, weight, softmax, target_mask, masked_target, grad_output,
               logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_BF16, ge::DT_INT32, ge::DT_BOOL, status);
}
// ===== dtype 矩阵补齐: uint8 位打包掩码 + int64 索引 =====
TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_fp16_int64_uint8_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt / 8}; // uint8 位打包: 每字节 8 行
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT64,
               ge::DT_UINT8, status);
}

TEST_F(FusedLinearCrossEntropyLossGradTiling,
       fused_linear_cross_entropy_loss_grad_mem_friendly_tiling_bf16_int64_uint8_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> target_mask = {bt / 8}; // uint8 位打包
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};
    std::initializer_list<int64_t> softmax = {bt, v};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", true, input, weight, softmax, target_mask, masked_target, grad_output,
               logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_BF16, ge::DT_INT64, ge::DT_UINT8, status);
}

// ===== ascend950 平台: 满核 28 核, 覆盖 SetScheduleMode(1) batch 调度声明分支 =====
TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_tiling_950_aicore28_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> softmax = {bt, v};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", false, input, weight, softmax, target_mask, masked_target,
               grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32,
               ge::DT_BOOL, status, 28, "Ascend950", "3510");
}

TEST_F(FusedLinearCrossEntropyLossGradTiling,
       fused_linear_cross_entropy_loss_grad_mem_friendly_tiling_950_aicore28_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 19392;
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};
    std::initializer_list<int64_t> softmax = {bt, v};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", true, input, weight, softmax, target_mask, masked_target, grad_output,
               logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_BF16, ge::DT_INT32, ge::DT_BOOL, status, 28,
               "Ascend950", "3510");
}

TEST_F(FusedLinearCrossEntropyLossGradTiling, mem_friendly_950pr_direct_ub_tiling_selection)
{
    const auto check = [](int64_t bt, int64_t h, int64_t v, ge::DataType dtype, int expectedValid) {
        std::initializer_list<int64_t> grad_output = {bt};
        std::initializer_list<int64_t> input = {bt, h};
        std::initializer_list<int64_t> weight = {v, h};
        std::initializer_list<int64_t> target_mask = {bt};
        std::initializer_list<int64_t> masked_target = {bt};
        std::initializer_list<int64_t> logits_max = {bt};
        std::initializer_list<int64_t> sum_exp_logits = {bt};
        std::initializer_list<int64_t> softmax = {bt, v};
        std::initializer_list<int64_t> grad_input = {bt, h};
        std::initializer_list<int64_t> grad_weight = {v, h};
        TilingTest("FusedLinearCrossEntropyLossGrad", true, input, weight, softmax, target_mask, masked_target,
                   grad_output, logits_max, sum_exp_logits, grad_input, grad_weight, dtype, ge::DT_INT64, ge::DT_BOOL,
                   ge::GRAPH_SUCCESS, 28, "Ascend950", "3510", expectedValid);
    };

    check(384, 1024, 155648, ge::DT_BF16, 1);
    check(512, 1024, 155648, ge::DT_BF16, 1);
    check(256, 1024, 155648, ge::DT_BF16, 0);
    check(384, 1024, 155648, ge::DT_FLOAT16, 0);
    check(384, 1024, 155904, ge::DT_BF16, 0);
}

// ===== mem_friendly 边界: V=512B 下限(恰好满足最小行宽校验) =====
TEST_F(FusedLinearCrossEntropyLossGradTiling, fused_linear_cross_entropy_loss_grad_mem_friendly_tiling_v_512B_success)
{
    int64_t bt = 8192;
    int64_t h = 4096;
    int64_t v = 128; // 128*4=512B, 恰好通过 V*4>=512 校验
    std::initializer_list<int64_t> grad_output = {bt};
    std::initializer_list<int64_t> input = {bt, h};
    std::initializer_list<int64_t> weight = {v, h};
    std::initializer_list<int64_t> target_mask = {bt};
    std::initializer_list<int64_t> masked_target = {bt};
    std::initializer_list<int64_t> logits_max = {bt};
    std::initializer_list<int64_t> sum_exp_logits = {bt};
    std::initializer_list<int64_t> softmax = {bt, v};

    std::initializer_list<int64_t> grad_input = {bt, h};
    std::initializer_list<int64_t> grad_weight = {v, h};

    const ge::graphStatus status = ge::GRAPH_SUCCESS;
    TilingTest("FusedLinearCrossEntropyLossGrad", true, input, weight, softmax, target_mask, masked_target, grad_output,
               logits_max, sum_exp_logits, grad_input, grad_weight, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_BOOL, status);
}
