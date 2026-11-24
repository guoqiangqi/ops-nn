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
#include <vector>

#include "gtest/gtest.h"
#include "../../../op_host/op_api/aclnn_convolution.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;

namespace {

constexpr int8_t ALLOW_FP32_DOWN_PRECISION = 1;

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

class ConvolutionVecFallbackTest : public testing::Test {};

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
        OUTPUT(outputDesc), ALLOW_FP32_DOWN_PRECISION);
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(ConvolutionVecFallbackTest, conv2dTransposeLargeWeightUsesVecFallback)
{
    ScopedConvPlatformInfo platformInfo(512 * 1024);
    std::vector<aclDataType> dataTypes = {ACL_FLOAT16, ACL_BF16, ACL_FLOAT};
    std::vector<int64_t> biasDims = {16};
    for (auto dataType : dataTypes) {
        auto biasDesc = TensorDesc(biasDims, dataType, ACL_FORMAT_NCHW).ValueRange(0, 2);
        RunConv2DVecFallback(dataType, biasDesc);
    }
}

TEST_F(ConvolutionVecFallbackTest, conv2dTransposeLargeWeightUsesVecFallbackWithoutBias)
{
    ScopedConvPlatformInfo platformInfo(512 * 1024);
    RunConv2DVecFallback(ACL_FLOAT16, nullptr);
}

TEST_F(ConvolutionVecFallbackTest, conv3dTransposeL1PressureUsesVecFallback)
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
                            OUTPUT(outputDesc), ALLOW_FP32_DOWN_PRECISION);
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    }
}

TEST_F(ConvolutionVecFallbackTest, conv2dTransposeKeepsRegularPathWithoutPlatformInfo)
{
    ScopedConvPlatformInfo platformInfo(0);
    RunConv2DVecFallback(ACL_FLOAT16, nullptr);
}

} // namespace
