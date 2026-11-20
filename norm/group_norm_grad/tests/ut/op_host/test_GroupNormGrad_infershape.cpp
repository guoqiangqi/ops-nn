/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_common/op_host/util/op_const_def.h"
#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include <vector>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "platform/platform_info.h"
#include "platform/soc_spec.h"
#include "../../../op_graph/group_norm_grad_proto.h"

namespace {
void SetNpuArchForInferDtype(int32_t npuArch, const char* shortSocVersion, const char* socVersion)
{
    fe::PlatformInfo platformInfo;
    fe::OptionalInfo optionalInfo;
    platformInfo.soc_info.arch_type = npuArch;
    platformInfo.str_info.short_soc_version = shortSocVersion;
    optionalInfo.soc_version = socVersion;
    fe::PlatformInfoManager::Instance().platform_info_map_[socVersion] = platformInfo;
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
}

ge::graphStatus RunInferDtype(std::vector<ge::DataType> inDtypes, std::vector<ge::DataType>& outDtypes)
{
    auto data_type_func = gert::OpImplRegistry::GetInstance().GetOpImpl("GroupNormGrad")->infer_datatype;
    if (data_type_func == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::vector<void*> inputRefs;
    std::vector<void*> outputRefs;
    for (auto& dtype : inDtypes) {
        inputRefs.push_back(&dtype);
    }
    for (auto& dtype : outDtypes) {
        outputRefs.push_back(&dtype);
    }
    auto faker = gert::InferDataTypeContextFaker();
    faker.NodeIoNum(inDtypes.size(), outDtypes.size()).InputDataTypes(inputRefs).OutputDataTypes(outputRefs);
    for (size_t i = 0; i < inDtypes.size(); ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), inDtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto contextHolder = faker.Build();
    auto context = contextHolder.GetContext<gert::InferDataTypeContext>();
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ret = data_type_func(context);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    for (size_t i = 0; i < outDtypes.size(); ++i) {
        outDtypes[i] = context->GetOutputDataType(i);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

class GroupNormGradProto : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GroupNormGrad Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GroupNormGrad Proto Test TearDown" << std::endl; }
};

TEST_F(GroupNormGradProto, group_norm_grad_infershape_test)
{
    ge::op::GroupNormGrad op;
    op.UpdateInputDesc("dy", create_desc({24, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("mean", create_desc({24, 32}, ge::DT_FLOAT16));
    op.UpdateInputDesc("rstd", create_desc({24, 32}, ge::DT_FLOAT16));
    op.UpdateInputDesc("x", create_desc({24, 1152, 64, 64}, ge::DT_FLOAT16));
    op.UpdateInputDesc("gamma", create_desc({1152}, ge::DT_FLOAT16));
    op.SetAttr("num_groups", 32);
    Runtime2TestParam param{{"num_groups"}};

    auto ret = InferShapeTest(op, param);
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

    auto output_desc1 = op.GetOutputDescByName("dx");
    auto output_desc2 = op.GetOutputDescByName("dgamma");
    auto output_desc3 = op.GetOutputDescByName("dbeta");
    std::vector<int64_t> expected_output_shape1 = {24, 1152, 64, 64};
    std::vector<int64_t> expected_output_shape2 = {1152};
    std::vector<int64_t> expected_output_shape3 = {1152};
    EXPECT_EQ(output_desc1.GetShape().GetDims(), expected_output_shape1);
    EXPECT_EQ(output_desc2.GetShape().GetDims(), expected_output_shape2);
    EXPECT_EQ(output_desc3.GetShape().GetDims(), expected_output_shape3);
}

// 910b/910_93 等非 regbase 架构：只支持全同 dtype，dgamma/dbeta 维持跟随 dy 推导
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_910b_test)
{
    SetNpuArchForInferDtype(static_cast<int32_t>(Ops::Base::DAV_2201), "Ascend910B", "Ascend910B1");
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_FLOAT16};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT16);
}

// 非 regbase 架构即使混用 mean=fp32，dgamma/dbeta 也不能推成 fp32（tiling 不承接，会踩内存）
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_910b_mixed_test)
{
    SetNpuArchForInferDtype(static_cast<int32_t>(Ops::Base::DAV_2201), "Ascend910B", "Ascend910B1");
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT16);
}

// arch35 (Ascend950/Ascend350, DAV_3510)：混合精度，dgamma/dbeta 跟随 mean
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_arch35_mixed_test)
{
    SetNpuArchForInferDtype(static_cast<int32_t>(Ops::Base::DAV_3510), "Ascend950", "Ascend950PR_9589");
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT);
}

// arch35 (Ascend950/Ascend350, DAV_3510)：bf16 混合精度
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_arch35_bf16_mixed_test)
{
    SetNpuArchForInferDtype(static_cast<int32_t>(Ops::Base::DAV_3510), "Ascend950", "Ascend950PR_9589");
    std::vector<ge::DataType> inDtypes = {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_BF16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT);
}

// regbase (Ascend960DT, DAV_9201)：混合精度，dgamma/dbeta 跟随 mean
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_9201_mixed_test)
{
    SetNpuArchForInferDtype(static_cast<int32_t>(Ops::Base::DAV_9201), "Ascend960DT", "Ascend960DT_9599");
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT);
}

// regbase (Ascend960PR, DAV_9202)：混合精度，dgamma/dbeta 跟随 mean
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_9202_mixed_test)
{
    SetNpuArchForInferDtype(static_cast<int32_t>(Ops::Base::DAV_9202), "Ascend960PR", "Ascend960PR_9599");
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    ASSERT_EQ(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(outDtypes[0], ge::DT_FLOAT16);
    EXPECT_EQ(outDtypes[1], ge::DT_FLOAT);
    EXPECT_EQ(outDtypes[2], ge::DT_FLOAT);
}

// 平台信息查询失败：inferdtype 硬失败
TEST_F(GroupNormGradProto, group_norm_grad_inferdtype_platform_fail_test)
{
    fe::OptionalInfo optionalInfo;
    optionalInfo.soc_version = "AscendNonExistSoc";
    fe::PlatformInfoManager::Instance().SetOptionalCompilationInfo(optionalInfo);
    std::vector<ge::DataType> inDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT};
    std::vector<ge::DataType> outDtypes = {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT};
    EXPECT_NE(RunInferDtype(inDtypes, outDtypes), ge::GRAPH_SUCCESS);
}
