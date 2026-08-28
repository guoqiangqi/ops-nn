/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"

#include "opdev/make_op_executor.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"

#include "../../../op_host/op_api/quant_matmul_common_check.cpp"

using namespace ut_str;
using namespace std;
using namespace op;

// quant_matmul_common_check.cpp also defines helpers that reference l0op kernels (Contiguous/ReFormat/
// Reshape/ViewCopy). Those live only in the transitive libopapi_math_stub.so and are not on the exe link
// line, so provide no-op stubs here to satisfy linking of the (uncalled) helpers. The functions under test
// (GetWeightNzShape / SetTensorToNZFormat) do not invoke any l0op kernel.
namespace l0op {
const aclTensor* Contiguous(const aclTensor* x, aclOpExecutor*) { return x; }
const aclTensor* ReFormat(const aclTensor* x, const op::Format&, aclOpExecutor*) { return x; }
const aclTensor* Reshape(const aclTensor* x, const op::Shape&, aclOpExecutor*) { return x; }
const aclTensor* ViewCopy(const aclTensor* x, const aclTensor*, aclOpExecutor*) { return x; }
} // namespace l0op

// matmul_util helpers (SwapLastTwoDimValue / IsTransposeLastTwoDims) are compiled with hidden visibility
// into libophost_nn_opapi.so, so they are not linkable here either. Provide no-op stubs for the (uncalled)
// helpers in the included TU.
namespace Ops::NN {
op::Shape SwapLastTwoDimValue(const op::Shape tensorShape, int64_t, int64_t) { return tensorShape; }
bool IsTransposeLastTwoDims(const aclTensor*) { return false; }
} // namespace Ops::NN

namespace {
aclTensor* BuildNdWeightTensor(const std::vector<int64_t>& viewShape, aclDataType dtype)
{
    const auto stride = MakeDefaultStride(viewShape);
    void* deviceAddr = nullptr;
    return aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stride.data(), 0, ACL_FORMAT_ND, viewShape.data(),
                           viewShape.size(), deviceAddr);
}

testing::AssertionResult ShapeEq(const op::Shape& actual, const std::vector<int64_t>& expected)
{
    if (actual.GetDimNum() != expected.size()) {
        return testing::AssertionFailure()
               << "dim num mismatch: actual=" << actual.GetDimNum() << " expected=" << expected.size();
    }
    for (size_t i = 0; i < expected.size(); ++i) {
        if (actual.GetDim(i) != expected[i]) {
            return testing::AssertionFailure()
                   << "dim[" << i << "] mismatch: actual=" << actual.GetDim(i) << " expected=" << expected[i];
        }
    }
    return testing::AssertionSuccess();
}
} // namespace

class l2_quantMatmulCommonCheck_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_quant_matmul_common_check SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_quant_matmul_common_check TearDown" << endl; }
};

// 2D INT8 weight, transpose=false -> NZ storage shape {1, 2, 16, 32}, logical ND view kept.
TEST_F(l2_quantMatmulCommonCheck_test, set_tensor_to_nz_int8_2d_transpose_false)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    aclTensor* input = BuildNdWeightTensor({32, 16}, ACL_INT8);
    ASSERT_NE(input, nullptr);

    auto uniqueExecutor = CREATE_EXECUTOR();
    aclOpExecutor* executor = uniqueExecutor.get();
    ASSERT_NE(executor, nullptr);

    op::Shape nzShape = GetWeightNzShape(input, false);
    const aclTensor* result = SetTensorToNZFormat(input, nzShape, executor);

    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
    EXPECT_EQ(result->GetOriginalFormat(), op::Format::FORMAT_ND);
    EXPECT_TRUE(ShapeEq(result->GetViewShape(), {32, 16}));
    EXPECT_TRUE(ShapeEq(result->GetStorageShape(), {1, 2, 16, 32}));

    aclOpExecutor* owned = nullptr;
    uniqueExecutor.ReleaseTo(&owned);
    delete owned;
    aclDestroyTensor(input);
}

// 2D INT8 weight, transpose=true -> NZ storage shape {1, 1, 16, 32}, logical ND view kept.
TEST_F(l2_quantMatmulCommonCheck_test, set_tensor_to_nz_int8_2d_transpose_true)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    aclTensor* input = BuildNdWeightTensor({16, 32}, ACL_INT8);
    ASSERT_NE(input, nullptr);

    auto uniqueExecutor = CREATE_EXECUTOR();
    aclOpExecutor* executor = uniqueExecutor.get();
    ASSERT_NE(executor, nullptr);

    op::Shape nzShape = GetWeightNzShape(input, true);
    const aclTensor* result = SetTensorToNZFormat(input, nzShape, executor);

    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
    EXPECT_EQ(result->GetOriginalFormat(), op::Format::FORMAT_ND);
    EXPECT_TRUE(ShapeEq(result->GetViewShape(), {16, 32}));
    EXPECT_TRUE(ShapeEq(result->GetStorageShape(), {1, 1, 16, 32}));

    aclOpExecutor* owned = nullptr;
    uniqueExecutor.ReleaseTo(&owned);
    delete owned;
    aclDestroyTensor(input);
}

// 2D INT4 weight, transpose=false -> uses NZ_K0_VALUE_INT4_TRANS(64), NZ storage shape {1, 4, 16, 64}.
TEST_F(l2_quantMatmulCommonCheck_test, set_tensor_to_nz_int4_2d_transpose_false)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    aclTensor* input = BuildNdWeightTensor({64, 16}, ACL_INT4);
    ASSERT_NE(input, nullptr);

    auto uniqueExecutor = CREATE_EXECUTOR();
    aclOpExecutor* executor = uniqueExecutor.get();
    ASSERT_NE(executor, nullptr);

    op::Shape nzShape = GetWeightNzShape(input, false);
    const aclTensor* result = SetTensorToNZFormat(input, nzShape, executor);

    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
    EXPECT_EQ(result->GetOriginalFormat(), op::Format::FORMAT_ND);
    EXPECT_TRUE(ShapeEq(result->GetViewShape(), {64, 16}));
    EXPECT_TRUE(ShapeEq(result->GetStorageShape(), {1, 4, 16, 64}));

    aclOpExecutor* owned = nullptr;
    uniqueExecutor.ReleaseTo(&owned);
    delete owned;
    aclDestroyTensor(input);
}

// 3D batched INT8 weight, transpose=false -> leading dim preserved, NZ storage shape {2, 1, 2, 16, 32}.
TEST_F(l2_quantMatmulCommonCheck_test, set_tensor_to_nz_int8_3d_transpose_false)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    aclTensor* input = BuildNdWeightTensor({2, 32, 16}, ACL_INT8);
    ASSERT_NE(input, nullptr);

    auto uniqueExecutor = CREATE_EXECUTOR();
    aclOpExecutor* executor = uniqueExecutor.get();
    ASSERT_NE(executor, nullptr);

    op::Shape nzShape = GetWeightNzShape(input, false);
    const aclTensor* result = SetTensorToNZFormat(input, nzShape, executor);

    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
    EXPECT_EQ(result->GetOriginalFormat(), op::Format::FORMAT_ND);
    EXPECT_TRUE(ShapeEq(result->GetViewShape(), {2, 32, 16}));
    EXPECT_TRUE(ShapeEq(result->GetStorageShape(), {2, 1, 2, 16, 32}));

    aclOpExecutor* owned = nullptr;
    uniqueExecutor.ReleaseTo(&owned);
    delete owned;
    aclDestroyTensor(input);
}
