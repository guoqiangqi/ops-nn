/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <utility>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_quant_matmul_v3.h"
#include "../../../op_api/aclnn_quant_matmul_v4.h"
#include "../../../op_api/aclnn_quant_matmul_weight_nz.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
void CheckEmptyOutput(const TensorDesc& x1, const TensorDesc& x2, const TensorDesc& scale, const TensorDesc& out,
                      bool transposeX1, bool transposeX2, aclnnStatus expected)
{
    auto v3 = OP_API_UT(aclnnQuantMatmulV3, INPUT(x1, x2, scale, nullptr, nullptr, transposeX1, transposeX2), OUTPUT(out));
    auto v4 = OP_API_UT(aclnnQuantMatmulV4,
                        INPUT(x1, x2, scale, nullptr, nullptr, nullptr, transposeX1, transposeX2), OUTPUT(out));
    auto checkResult = [expected](auto& ut) {
        uint64_t workspaceSize = 1;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
        if (expected == ACLNN_SUCCESS) {
            EXPECT_EQ(workspaceSize, 0U);
        }
    };
    checkResult(v3);
    checkResult(v4);
}
} // namespace

TEST(QuantMatmulRegression, ValidatesEmptyInt8AndPackedInt4)
{
    const std::vector<std::pair<int64_t, int64_t>> emptyShapes = {{0, 64}, {64, 0}, {0, 0}};
    for (auto arch : {op::NpuArch::DAV_3510, op::NpuArch::DAV_9201, op::NpuArch::DAV_9202}) {
        op::NpuArchManager archManager(arch);
        for (auto inputType : {ACL_INT8, ACL_INT32}) {
            for (bool transposeX1 : {false, true}) {
                for (bool transposeX2 : {false, true}) {
                    for (const auto& shape : emptyShapes) {
                        const int64_t m = shape.first;
                        const int64_t n = shape.second;
                        SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(arch)
                            << " dtype=" << inputType << " trans=" << transposeX1 << transposeX2
                            << " M=" << m << " N=" << n);
                        const int64_t k = 64;
                        const int64_t packed = inputType == ACL_INT32 ? 8 : 1;
                        const std::vector<int64_t> x1Shape = transposeX1 ? std::vector<int64_t>{k, m / packed} :
                                                                            std::vector<int64_t>{m, k / packed};
                        const std::vector<int64_t> x2Shape = transposeX2 ? std::vector<int64_t>{n, k / packed} :
                                                                            std::vector<int64_t>{k, n / packed};
                        CheckEmptyOutput(TensorDesc(x1Shape, inputType, ACL_FORMAT_ND),
                            TensorDesc(x2Shape, inputType, ACL_FORMAT_ND),
                            TensorDesc({1}, ACL_UINT64, ACL_FORMAT_ND),
                            TensorDesc({m, n}, ACL_BF16, ACL_FORMAT_ND),
                            transposeX1, transposeX2,
                            inputType == ACL_INT32 && transposeX1 ? ACLNN_ERR_PARAM_INVALID : ACLNN_SUCCESS);
                    }
                }
            }
        }
    }
}

TEST(QuantMatmulRegression, EmptyOutputRejectsInvalidParameters)
{
    struct Case {
        std::vector<int64_t> x1;
        std::vector<int64_t> x2;
        std::vector<int64_t> scale;
        std::vector<int64_t> out;
        aclDataType outType = ACL_BF16;
    };
    const std::vector<Case> cases = {
        {{0, 32}, {32, 64}, {1}, {4, 64}},          // nonempty output
        {{0, 32}, {32, 64}, {1}, {0, 32}},          // wrong N despite zero elements
        {{4, 32}, {32, 0}, {1}, {0, 0}},           // wrong M despite zero elements
        {{0, 32}, {32, 0}, {1}, {1, 0}},           // both M/N zero, wrong output M
        {{0, 32}, {32, 0}, {1}, {0, 1}},           // both M/N zero, wrong output N
        {{0, 32}, {64, 64}, {1}, {0, 64}},          // K mismatch
        {{2, 0, 32}, {3, 32, 64}, {1}, {3, 0, 64}}, // incompatible batches
        {{2, 0, 32}, {1, 32, 64}, {1}, {3, 0, 64}}, // wrong output batch
        {{0, 32}, {32, 64}, {2}, {0, 64}},          // invalid scale length
        {{0, 32}, {32, 64}, {1}, {0}},              // invalid output rank
        {{0, 32}, {32, 64}, {1}, {0, 64}, ACL_FLOAT} // unsupported output dtype
    };
    for (auto arch : {op::NpuArch::DAV_3510, op::NpuArch::DAV_9201, op::NpuArch::DAV_9202}) {
        op::NpuArchManager archManager(arch);
        for (size_t i = 0; i < cases.size(); ++i) {
            SCOPED_TRACE(testing::Message() << "arch=" << static_cast<int>(arch) << " case=" << i);
            const auto& c = cases[i];
            CheckEmptyOutput(TensorDesc(c.x1, ACL_INT8, ACL_FORMAT_ND),
                TensorDesc(c.x2, ACL_INT8, ACL_FORMAT_ND), TensorDesc(c.scale, ACL_UINT64, ACL_FORMAT_ND),
                TensorDesc(c.out, c.outType, ACL_FORMAT_ND), false, false, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST(QuantMatmulRegression, WeightNzPreservesTransposedDescriptorOnRepeatedCalls)
{
    op::NpuArchManager archManager(op::NpuArch::DAV_3510);
    auto x1 = TensorDesc({4, 32}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    // Transpose normalization yields view [64, 32], with NZ storage [K/32, N/16, 16, 32].
    auto x2 = TensorDesc({32, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 32}, 0, {1, 4, 16, 32}).ToAclType();
    auto scale = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND).ToAclType();
    const auto shape = x2->GetViewShape();
    const auto storage = x2->GetStorageShape();
    const auto strides = x2->GetViewStrides();
    const auto format = x2->GetStorageFormat();
    const auto scaleType = scale->GetDataType();
    for (bool validOutput : {false, true}) {
        auto out = TensorDesc({4, validOutput ? 64 : 32}, ACL_BF16, ACL_FORMAT_ND).ToAclType();
        for (int attempt = 0; attempt < 2; ++attempt) {
            SCOPED_TRACE(testing::Message() << "validOutput=" << validOutput << " attempt=" << attempt);
            uint64_t workspaceSize = 0;
            aclOpExecutor* executor = nullptr;
            auto status = aclnnQuantMatmulWeightNzGetWorkspaceSize(x1.get(), x2.get(), nullptr, scale.get(),
                nullptr, nullptr, nullptr, nullptr, nullptr, false, false, 0, out.get(), &workspaceSize, &executor);
            EXPECT_EQ(status, validOutput ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
            ASSERT_EQ(x2->GetViewShape().GetDimNum(), shape.GetDimNum());
            ASSERT_EQ(x2->GetStorageShape().GetDimNum(), storage.GetDimNum());
            for (size_t i = 0; i < shape.GetDimNum(); ++i) {
                EXPECT_EQ(x2->GetViewShape().GetDim(i), shape.GetDim(i));
                EXPECT_EQ(x2->GetViewStrides()[i], strides[i]);
            }
            for (size_t i = 0; i < storage.GetDimNum(); ++i) {
                EXPECT_EQ(x2->GetStorageShape().GetDim(i), storage.GetDim(i));
            }
            EXPECT_EQ(x2->GetStorageFormat(), format);
            EXPECT_EQ(scale->GetDataType(), scaleType);
            delete executor;
        }
    }
}
