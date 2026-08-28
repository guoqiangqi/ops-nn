/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/quant_matmul_common_check.h"
#include "../../../op_host/op_api/quant_matmul_common_check.cpp"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "../../../../../tests/ut/common/ut_string_utils.h"

using namespace ut_str;
using namespace op;
using namespace std;

class QuantMatmulCommonCheckTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "QuantMatmulCommonCheckTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "QuantMatmulCommonCheckTest TearDown" << endl; }
};

TEST_F(QuantMatmulCommonCheckTest, check_special_case_returns_true_when_dims_equal)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    vector<int64_t> shape{4, 4};
    vector<int64_t> stride = MakeDefaultStride(shape);
    void* deviceAddr = nullptr;
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), ACL_INT8, stride.data(), 0,
                                        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
    ASSERT_NE(tensor, nullptr);
    EXPECT_TRUE(CheckSpecialCase(tensor, 1, 0));
    aclDestroyTensor(tensor);
}

TEST_F(QuantMatmulCommonCheckTest, check_special_case_returns_false_when_dims_not_equal)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    vector<int64_t> shape{4, 8};
    vector<int64_t> stride = MakeDefaultStride(shape);
    void* deviceAddr = nullptr;
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), ACL_INT8, stride.data(), 0,
                                        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
    ASSERT_NE(tensor, nullptr);
    EXPECT_FALSE(CheckSpecialCase(tensor, 1, 0));
    aclDestroyTensor(tensor);
}

TEST_F(QuantMatmulCommonCheckTest, check_weight_nz_storage_shape_returns_true_when_product_equal)
{
    op::Shape nzShape;
    nzShape.AppendDim(2);
    nzShape.AppendDim(3);
    nzShape.AppendDim(4);

    op::Shape storageShape;
    storageShape.AppendDim(4);
    storageShape.AppendDim(6);

    EXPECT_TRUE(CheckWeightNzStorageShape(nzShape, storageShape));
}

TEST_F(QuantMatmulCommonCheckTest, check_weight_nz_storage_shape_returns_false_when_product_not_equal)
{
    op::Shape nzShape;
    nzShape.AppendDim(2);
    nzShape.AppendDim(3);
    nzShape.AppendDim(4);

    op::Shape storageShape;
    storageShape.AppendDim(4);
    storageShape.AppendDim(5);

    EXPECT_FALSE(CheckWeightNzStorageShape(nzShape, storageShape));
}

TEST_F(QuantMatmulCommonCheckTest, set_tensor_to_nz_format_success)
{
    SocVersionManager versionManager(SocVersion::ASCEND950);
    vector<int64_t> shape{16, 32};
    vector<int64_t> stride = MakeDefaultStride(shape);
    void* deviceAddr = nullptr;
    aclTensor* tensor = aclCreateTensor(shape.data(), shape.size(), ACL_INT8, stride.data(), 0,
                                        aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), deviceAddr);
    ASSERT_NE(tensor, nullptr);

    auto uniqueExecutor = CREATE_EXECUTOR();
    ASSERT_NE(uniqueExecutor.get(), nullptr);

    op::Shape nzShape;
    nzShape.AppendDim(1);
    nzShape.AppendDim(16);
    nzShape.AppendDim(32);

    const aclTensor* result = SetTensorToNZFormat(tensor, nzShape, uniqueExecutor.get());
    EXPECT_NE(result, nullptr);
    aclDestroyTensor(tensor);
}
