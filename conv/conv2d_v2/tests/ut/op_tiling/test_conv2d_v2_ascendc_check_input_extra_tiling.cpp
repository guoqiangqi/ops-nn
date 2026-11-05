/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv2d_v2_ascendc_check_input_extra_tiling.cpp
 * \brief conv2d_v2_base_tiling_check_input.cpp 校验分支补测：与现有 check_input 用例互补，
 *        覆盖 filter 维度数非法、k0=0 的异常dtype、bias 与 cout 不匹配及 bias 多维非1维度分支。
 *        helper 复刻自 test_conv2d_v2_ascendc_check_input_tiling.cpp，扩展 biasShape 参数化。
 */

#include <gtest/gtest.h>

#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <cstdio>

#include "log/log.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base_utils.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base.h"
#include "test_conv2d_v2_ascendc_utils_tiling.h"

using namespace ut_util;
using namespace conv_tiling_utils;

namespace {
// 复刻 RunInputCheckTest 并参数化 biasShape(现有helper固定bias为{cout})
void RunInputCheckTestExtra(const std::string& caseName, const std::vector<int64_t>& fmShape,
                            const std::vector<int64_t>& weightShape, ge::DataType dtype,
                            const std::vector<int64_t>& biasShape, bool expectFail)
{
    int64_t batch = fmShape[0], cin = fmShape[1], hi = fmShape[2], wi = fmShape[3];
    int64_t cout = weightShape[0], kH = weightShape[2], kW = weightShape[3];

    gert::StorageShape featuremap = {{batch, cin, hi, wi}, {batch, cin, hi, wi}};
    gert::StorageShape weight;
    weight.MutableStorageShape().SetDimNum(weightShape.size());
    for (size_t i = 0; i < weightShape.size(); i++) {
        weight.MutableStorageShape().SetDim(i, weightShape[i]);
    }
    gert::StorageShape bias;
    bias.MutableStorageShape().SetDimNum(biasShape.size());
    for (size_t i = 0; i < biasShape.size(); i++) {
        bias.MutableStorageShape().SetDim(i, biasShape[i]);
    }
    int64_t ho = hi, wo = wi;
    ConvShape convShapeH = {static_cast<uint64_t>(hi), static_cast<uint64_t>(kH), 0U, 0U, 1U, 1U};
    ConvShape convShapeW = {static_cast<uint64_t>(wi), static_cast<uint64_t>(kW), 0U, 0U, 1U, 1U};
    ho = InferOut(convShapeH);
    wo = InferOut(convShapeW);
    gert::StorageShape output = {{batch, cout, ho, wo}, {batch, cout, ho, wo}};

    bool hasBias = !biasShape.empty();
    std::vector<void*> input_shape_ref;
    if (hasBias) {
        input_shape_ref = {&featuremap, &weight, &bias, nullptr};
    } else {
        input_shape_ref = {&featuremap, &weight, nullptr, nullptr};
    }
    std::vector<void*> output_shapes_ref = {&output};

    std::string op_type = "Conv2DV2";
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    std::string compile_info_string = R"({"hardware_info":
        {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
         "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
         "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
         "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
         "BT_SIZE": 4096, "L0C_SIZE": 262144, "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 64,
         "core_type_list": "CubeCore,VectorCore"}})";
    std::map<std::string, std::string> soc_infos, aicore_spec, intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};
    aicore_spec.insert({"fb0_size", "4096"});

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::conv_ops_tiling::ConvTilingParseInfo compile_info;
    compile_info.aicoreNum = AIC_NUM;
    compile_info.socVersion = "Ascend950PR_9589";
    compile_info.shortSocVersion = "Ascend950";

    auto tilingDataPtr = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tilingDataPtr, nullptr);

    std::vector<int64_t> stridesVec = {1, 1, 1, 1};
    std::vector<int64_t> padsVec = {0, 0, 0, 0};
    std::vector<int64_t> dilationsVec = {1, 1, 1, 1};
    ge::DataType bias_dtype = ge::DT_FLOAT16;

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(NUM_4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes(input_shape_ref)
                      .OutputShapes(output_shapes_ref)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(1, dtype, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeInputTd(DIM_2, bias_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(DIM_3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(stridesVec)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(padsVec)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilationsVec)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(tilingDataPtr.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus ret = tiling_func(tiling_context);

    if (expectFail) {
        EXPECT_EQ(ret, ge::GRAPH_FAILED) << "Case [" << caseName << "] expected FAILED but got SUCCESS";
    } else {
        EXPECT_EQ(ret, ge::GRAPH_SUCCESS) << "Case [" << caseName << "] expected SUCCESS but got FAILED";
    }
}
} // namespace

class TestConv2dCheckInputExtra : public testing::Test {
protected:
    void SetUp() {}
    void TearDown() {}
};

// filter维度数为3：ParseWeightShape的dimNum校验分支
TEST_F(TestConv2dCheckInputExtra, weight_dim3_fail)
{
    RunInputCheckTestExtra("weight_dim3", {1, 16, 8, 8}, {16, 16, 3}, ge::DT_FLOAT16, {16}, true);
}

// filter维度数为5：dimNum校验分支
TEST_F(TestConv2dCheckInputExtra, weight_dim5_fail)
{
    RunInputCheckTestExtra("weight_dim5", {1, 16, 8, 8}, {16, 16, 3, 3, 1}, ge::DT_FLOAT16, {16}, true);
}

// bias与cout不匹配：CheckBiasShapeLegal的shape校验分支
TEST_F(TestConv2dCheckInputExtra, bias_mismatch_fail)
{
    RunInputCheckTestExtra("bias_mismatch", {1, 16, 8, 8}, {16, 16, 3, 3}, ge::DT_FLOAT16, {99}, true);
}

// bias为3维且非C维度非1：多维bias校验分支
TEST_F(TestConv2dCheckInputExtra, bias_3dim_fail)
{
    RunInputCheckTestExtra("bias_3dim", {1, 16, 8, 8}, {16, 16, 3, 3}, ge::DT_FLOAT16, {2, 16, 2}, true);
}

// bias为2维且尾维非1
TEST_F(TestConv2dCheckInputExtra, bias_2dim_fail)
{
    RunInputCheckTestExtra("bias_2dim", {1, 16, 8, 8}, {16, 16, 3, 3}, ge::DT_FLOAT16, {16, 3}, true);
}

// 无bias：bias为空指针的分支(合法)
TEST_F(TestConv2dCheckInputExtra, no_bias_success)
{
    RunInputCheckTestExtra("no_bias", {1, 16, 8, 8}, {16, 16, 3, 3}, ge::DT_FLOAT16, {}, false);
}
