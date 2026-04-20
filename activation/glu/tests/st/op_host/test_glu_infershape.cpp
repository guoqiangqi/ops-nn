/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR
 * FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for the full
 * text of the License.
 */

#include <vector>
#include <iostream>
#include "acl/acl.h"
#include "aclnnop/aclnn_glu.h"

using namespace std;

TEST_F(test_glu_infershape, test_float32_dim0)
{
    int64_t self_shape[] = {2, 4, 6};
    int64_t dim = 0;
    int64_t expected_out_shape[] = {1, 4, 6};
    
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    
    auto ret = aclCreateTensor(self_shape, 3, ACL_FLOAT, ACL_FORMAT_ND, self_shape, 3, nullptr);
    EXPECT_EQ(ret, ACL_SUCCESS);
    self = (aclTensor*)ret;
    
    ret = aclCreateTensor(expected_out_shape, 3, ACL_FLOAT, ACL_FORMAT_ND, expected_out_shape, 3, nullptr);
    EXPECT_EQ(ret, ACL_SUCCESS);
    out = (aclTensor*)ret;
    
    ret = aclnnGluInferShape(self, dim, out);
    EXPECT_EQ(ret, ACL_SUCCESS);
    
    int64_t out_shape[3];
    size_t out_shape_size = 3 * sizeof(int64_t);
    ret = aclGetTensorDesc(out, ACL_TENSOR_DESC_NUM_DIM, out_shape, &out_shape_size);
    EXPECT_EQ(ret, ACL_SUCCESS);
    
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(out_shape[i], expected_out_shape[i]);
    }
    
    aclDestroyTensor(self);
    aclDestroyTensor(out);
}

TEST_F(test_glu_infershape, test_float32_dim1)
{
    int64_t self_shape[] = {2, 4, 6};
    int64_t dim = 1;
    int64_t expected_out_shape[] = {2, 2, 6};
    
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    
    auto ret = aclCreateTensor(self_shape, 3, ACL_FLOAT, ACL_FORMAT_ND, self_shape, 3, nullptr);
    EXPECT_EQ(ret, ACL_SUCCESS);
    self = (aclTensor*)ret;
    
    ret = aclCreateTensor(expected_out_shape, 3, ACL_FLOAT, ACL_FORMAT_ND, expected_out_shape, 3, nullptr);
    EXPECT_EQ(ret, ACL_SUCCESS);
    out = (aclTensor*)ret;
    
    ret = aclnnGluInferShape(self, dim, out);
    EXPECT_EQ(ret, ACL_SUCCESS);
    
    int64_t out_shape[3];
    size_t out_shape_size = 3 * sizeof(int64_t);
    ret = aclGetTensorDesc(out, ACL_TENSOR_DESC_NUM_DIM, out_shape, &out_shape_size);
    EXPECT_EQ(ret, ACL_SUCCESS);
    
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(out_shape[i], expected_out_shape[i]);
    }
    
    aclDestroyTensor(self);
    aclDestroyTensor(out);
}

TEST_F(test_glu_infershape, test_float32_dim_neg1)
{
    int64_t self_shape[] = {2, 4, 6};
    int64_t dim = -1;
    int64_t expected_out_shape[] = {2, 2, 6};
    
    aclTensor* self = nullptr;
    aclTensor* out = nullptr;
    
    auto ret = aclCreateTensor(self_shape, 3, ACL_FLOAT, ACL_FORMAT_ND, self_shape, 3, nullptr);
    EXPECT_EQ(ret, ACL_SUCCESS);
    self = (aclTensor*)ret;
    
    ret = aclCreateTensor(expected_out_shape, 3, ACL_FLOAT, ACL_FORMAT_ND, expected_out_shape, 3, nullptr);
    EXPECT_EQ(ret, ACL_SUCCESS);
    out = (aclTensor*)ret;
    
    ret = aclnnGluInferShape(self, dim, out);
    EXPECT_EQ(ret, ACL_SUCCESS);
    
    int64_t out_shape[3];
    size_t out_shape_size = 3 * sizeof(int64_t);
    ret = aclGetTensorDesc(out, ACL_TENSOR_DESC_NUM_DIM, out_shape, &out_shape_size);
    EXPECT_EQ(ret, ACL_SUCCESS);
    
    for (int i = 0; i < 3; i++) {
        EXPECT_EQ(out_shape[i], expected_out_shape[i]);
    }
    
    aclDestroyTensor(self);
    aclDestroyTensor(out);
}
