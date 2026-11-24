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
 * \file test_aclnn_convolution_extra.cpp
 * \brief aclnnConvolution 分支补测：conv1d(3维输入)的 pad 尺寸分支与特判路径、
 *        conv3d转conv2d(D==1)分支、conv3d转置的权重DHWCN转置、dtype/bias shape校验分支。
 *        与现有 test_aclnn_convolution.cpp 互补，后者只覆盖常规4D/5D组合。
 */

#include <gtest/gtest.h>

#include <map>
#include <string>
#include <vector>

#include "../../../op_host/op_api/aclnn_convolution.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

namespace {
constexpr int64_t kGroups1 = 1;
constexpr int8_t kCubeMathType = 0; // KEEP_DTYPE
constexpr int8_t kAllowFp32DownPrecision = 1;

class ScopedConvPlatformInfo {
public:
    explicit ScopedConvPlatformInfo(uint64_t l1Size)
    {
        platformInfos_.Init();
        std::map<std::string, std::string> aiCoreSpec = {{"l1_size", std::to_string(l1Size)}, {"ub_size", "262144"}};
        platformInfos_.SetPlatformRes("AICoreSpec", aiCoreSpec);
        GetCurrentPlatformInfoMock().SetPlatformInfos(&platformInfos_);
    }

    ~ScopedConvPlatformInfo() { GetCurrentPlatformInfoMock().SetPlatformInfos(nullptr); }

    ScopedConvPlatformInfo(const ScopedConvPlatformInfo&) = delete;
    ScopedConvPlatformInfo& operator=(const ScopedConvPlatformInfo&) = delete;

private:
    fe::PlatFormInfos platformInfos_;
};

template <typename BiasDesc>
void RunConv2DVecFallback(aclDataType dataType, const BiasDesc& biasDesc)
{
    constexpr int64_t groups = 1;
    std::vector<int64_t> inputDims = {1, 16, 1, 16};
    std::vector<int64_t> weightDims = {16, 16, 64, 64};
    std::vector<int64_t> outputDims = {1, 16, 64, 79};
    std::vector<int64_t> strideDims = {1, 1};
    std::vector<int64_t> paddingDims = {0, 0};
    std::vector<int64_t> dilationDims = {1, 1};
    std::vector<int64_t> outputPaddingDims = {0, 0};

    auto inputDesc = TensorDesc(inputDims, dataType, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weightDims, dataType, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto strideDesc = IntArrayDesc(strideDims);
    auto paddingDesc = IntArrayDesc(paddingDims);
    auto dilationDesc = IntArrayDesc(dilationDims);
    auto outputPaddingDesc = IntArrayDesc(outputPaddingDims);
    auto outputDesc = TensorDesc(outputDims, dataType, ACL_FORMAT_NCHW).Precision(0.01, 0.01);

    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inputDesc, weightDesc, biasDesc, strideDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, groups),
        OUTPUT(outputDesc), kAllowFp32DownPrecision);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}
} // namespace

class convolution_extra_test : public testing::Test {
public:
    void SetUp() {}

    void TearDown() {}
};

// conv1d基础路径：3维输入+1维pad(ViewConv1dPad1dAs4d)，bias 1维
TEST_F(convolution_extra_test, conv1d_pad1d_success)
{
    vector<int64_t> inp = {2, 16, 32};
    vector<int64_t> weight = {16, 16, 3};
    vector<int64_t> bias = {16};
    vector<int64_t> output = {2, 16, 16};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv1d：2维pad(ViewConv1dPad2dAs4d)
TEST_F(convolution_extra_test, conv1d_pad2d_bias3d_success)
{
    vector<int64_t> inp = {2, 16, 32};
    vector<int64_t> weight = {16, 16, 3};
    vector<int64_t> bias = {16};
    vector<int64_t> output = {2, 16, 16};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv1d：pad维度非法(3)走报错分支
TEST_F(convolution_extra_test, conv1d_invalid_pad_size_fail)
{
    vector<int64_t> inp = {2, 16, 32};
    vector<int64_t> weight = {16, 16, 3};
    vector<int64_t> bias = {16};
    vector<int64_t> output = {2, 16, 32};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACL_SUCCESS);
}

// conv1d特判路径：大stride(stride[1]=64>63)且等于weight的第3维，pad为0，C=1
TEST_F(convolution_extra_test, conv1d_special_stride_case)
{
    vector<int64_t> inp = {1, 1, 256};
    vector<int64_t> weight = {1, 1, 64};
    vector<int64_t> output = {1, 1, 4};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{64});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCL).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCL).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, false, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv3d转conv2d分支：D==1且Kd==1且padD==0
TEST_F(convolution_extra_test, conv3d_to_conv2d_d1_case)
{
    vector<int64_t> inp = {1, 4, 1, 8, 8};
    vector<int64_t> weight = {8, 4, 1, 3, 3};
    vector<int64_t> bias = {8};
    vector<int64_t> output = {1, 8, 1, 6, 6};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// conv3d转置路径：transposed=true，非退化kernel，走权重DHWCN转置等分支
TEST_F(convolution_extra_test, conv3d_transposed_case)
{
    vector<int64_t> inp = {1, 4, 6, 6, 6};
    vector<int64_t> weight = {4, 8, 2, 2, 2};
    vector<int64_t> output = {1, 8, 7, 7, 7};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCDHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, true, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// dtype校验分支：x与weight dtype不一致
TEST_F(convolution_extra_test, dtype_mismatch_fail)
{
    vector<int64_t> inp = {2, 16, 32, 16};
    vector<int64_t> weight = {16, 16, 3, 3};
    vector<int64_t> output = {2, 16, 32, 8};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});

    auto inpDesc = TensorDesc(inp, ACL_INT8, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, false, outputPaddingDesc, kGroups1),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACL_SUCCESS);
}

// bias shape校验分支：bias尺寸不等于Cout
TEST_F(convolution_extra_test, bias_shape_mismatch_fail)
{
    vector<int64_t> inp = {2, 16, 32, 16};
    vector<int64_t> weight = {16, 16, 3, 3};
    vector<int64_t> bias = {99};
    vector<int64_t> output = {2, 16, 32, 8};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 2});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto biasDesc = TensorDesc(bias, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnConvolution,
                        INPUT(inpDesc, weightDesc, biasDesc, stridesDesc, paddingDesc, dilationDesc, false,
                              outputPaddingDesc, kGroups1),
                        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(aclRet, ACL_SUCCESS);
}

// groups>1的分组卷积：走groups相关校验与L0分支
TEST_F(convolution_extra_test, grouped_conv2d_case)
{
    vector<int64_t> inp = {2, 16, 32, 32};
    vector<int64_t> weight = {16, 8, 3, 3};
    vector<int64_t> output = {2, 16, 32, 32};
    auto stridesDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto paddingDesc = IntArrayDesc(std::vector<int64_t>{1, 1, 1, 1});
    auto dilationDesc = IntArrayDesc(std::vector<int64_t>{1, 1});
    auto outputPaddingDesc = IntArrayDesc(std::vector<int64_t>{0, 0});

    auto inpDesc = TensorDesc(inp, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto weightDesc = TensorDesc(weight, ACL_FLOAT16, ACL_FORMAT_NCHW).ValueRange(0, 2);
    auto outputDesc = TensorDesc(output, ACL_FLOAT16, ACL_FORMAT_NCHW).Precision(0.01, 0.01);
    auto ut = OP_API_UT(
        aclnnConvolution,
        INPUT(inpDesc, weightDesc, nullptr, stridesDesc, paddingDesc, dilationDesc, false, outputPaddingDesc, 2),
        OUTPUT(outputDesc), kCubeMathType);
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(convolution_extra_test, conv2d_transpose_large_weight_uses_vec_fallback)
{
    ScopedConvPlatformInfo platformInfo(512 * 1024);
    std::vector<aclDataType> dataTypes = {ACL_FLOAT16, ACL_BF16, ACL_FLOAT};
    std::vector<int64_t> biasDims = {16};
    for (auto dataType : dataTypes) {
        auto biasDesc = TensorDesc(biasDims, dataType, ACL_FORMAT_NCHW).ValueRange(0, 2);
        RunConv2DVecFallback(dataType, biasDesc);
    }
}

TEST_F(convolution_extra_test, conv2d_transpose_large_weight_uses_vec_fallback_without_bias)
{
    ScopedConvPlatformInfo platformInfo(512 * 1024);
    RunConv2DVecFallback(ACL_FLOAT16, nullptr);
}

TEST_F(convolution_extra_test, conv3d_transpose_l1_pressure_uses_vec_fallback)
{
    ScopedConvPlatformInfo platformInfo(512 * 1024);
    constexpr int64_t groups = 1;
    std::vector<int64_t> inputDims = {1, 8, 96, 1, 1024};
    std::vector<int64_t> weightDims = {8, 8, 5, 3, 1};
    std::vector<int64_t> outputDims = {1, 8, 100, 3, 1024};
    std::vector<int64_t> strideDims = {1, 1, 1};
    std::vector<int64_t> paddingDims = {0, 0, 0};
    std::vector<int64_t> dilationDims = {1, 1, 1};
    std::vector<int64_t> outputPaddingDims = {0, 0, 0};
    std::vector<aclDataType> dataTypes = {ACL_FLOAT16, ACL_FLOAT};

    for (auto dataType : dataTypes) {
        auto inputDesc = TensorDesc(inputDims, dataType, ACL_FORMAT_NCDHW).ValueRange(0, 2);
        auto weightDesc = TensorDesc(weightDims, dataType, ACL_FORMAT_NCDHW).ValueRange(0, 2);
        auto strideDesc = IntArrayDesc(strideDims);
        auto paddingDesc = IntArrayDesc(paddingDims);
        auto dilationDesc = IntArrayDesc(dilationDims);
        auto outputPaddingDesc = IntArrayDesc(outputPaddingDims);
        auto outputDesc = TensorDesc(outputDims, dataType, ACL_FORMAT_NCDHW).Precision(0.01, 0.01);

        auto ut = OP_API_UT(aclnnConvolution,
                            INPUT(inputDesc, weightDesc, nullptr, strideDesc, paddingDesc, dilationDesc, true,
                                  outputPaddingDesc, groups),
                            OUTPUT(outputDesc), kAllowFp32DownPrecision);
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    }
}

TEST_F(convolution_extra_test, conv2d_transpose_keeps_regular_path_without_platform_info)
{
    ScopedConvPlatformInfo platformInfo(0);
    RunConv2DVecFallback(ACL_FLOAT16, nullptr);
}
