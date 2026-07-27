/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_normalize_bbox.cpp
 * \brief NormalizeBBox ACLNN L2 UT (iteration-3, P1) — CheckParams validation matrix.
 *
 * Signature: aclnnNormalizeBBoxGetWorkspaceSize(boxes, shapeHw, reversedBox, y, &ws, &exec).
 *   boxes/y: FLOAT/FLOAT16/BFLOAT16, ND, rank 2-8 (normal (batch,...,4) / reversed (batch,4,...)).
 *   shapeHw: INT32, ND, rank 2, dim1 == 3, dim0 == boxes.batch.
 *
 * Covers the three L2 gates (op_api/aclnn_normalize_bbox.cpp):
 *   CheckNotNull      -> ACLNN_ERR_PARAM_NULLPTR   (boxes/shapeHw/y null)
 *   CheckDtypeValid   -> ACLNN_ERR_PARAM_INVALID   (boxes dtype / shapeHw!=int32 / y!=boxes dtype)
 *   CheckShape        -> ACLNN_ERR_PARAM_INVALID   (rank in [2,8], shapeHw[1], batch, coord==4, y==boxes)
 * plus the valid + empty-tensor fast-path (ACL_SUCCESS). This is the L2 layer, distinct from the
 * host tiling dtype guard (test_normalize_bbox_tiling.cpp) and the proto passthrough.
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"
#include "opdev/op_log.h"

#include "../../../../op_host/op_api/aclnn_normalize_bbox.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

class l2_normalize_bbox_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "normalize_bbox_test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "normalize_bbox_test TearDown" << std::endl; }
};

// ---- CheckNotNull -> ACLNN_ERR_PARAM_NULLPTR ------------------------------------------------
TEST_F(l2_normalize_bbox_test, case_nullptr_boxes)
{
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(nullptr, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_normalize_bbox_test, case_nullptr_shapehw)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, nullptr, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_normalize_bbox_test, case_nullptr_y)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(nullptr));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

// ---- CheckDtypeValid -> ACLNN_ERR_PARAM_INVALID ---------------------------------------------
// boxes dtype not in {FLOAT, FLOAT16} (double)
TEST_F(l2_normalize_bbox_test, case_boxes_dtype_unsupported)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_DOUBLE, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// shapeHw dtype must be INT32 (pass FLOAT)
TEST_F(l2_normalize_bbox_test, case_shapehw_dtype_not_int32)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// y dtype must match boxes (boxes fp32, y fp16)
TEST_F(l2_normalize_bbox_test, case_y_dtype_mismatch)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// ---- CheckShape -> ACLNN_ERR_PARAM_INVALID --------------------------------------------------
// boxes rank out of [2, 8]
TEST_F(l2_normalize_bbox_test, case_boxes_rank_out_of_range)
{
    auto boxes = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({1, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// boxes rank == 2 (valid, lowest rank boundary)
TEST_F(l2_normalize_bbox_test, case_boxes_rank2_success)
{
    auto boxes = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACL_SUCCESS);
}

// shapeHw rank != 2
TEST_F(l2_normalize_bbox_test, case_shapehw_not_2d)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// shapeHw[1] != 3
TEST_F(l2_normalize_bbox_test, case_shapehw_dim1_not_3)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// batch mismatch: boxes[0] != shapeHw[0]
TEST_F(l2_normalize_bbox_test, case_batch_mismatch)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// normal layout coord dim (index 2) != 4
TEST_F(l2_normalize_bbox_test, case_normal_coord_not_4)
{
    auto boxes = TensorDesc({2, 8, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// reversed layout coord dim (index 1) != 4
TEST_F(l2_normalize_bbox_test, case_reversed_coord_not_4)
{
    auto boxes = TensorDesc({2, 3, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 3, 8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, true), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// y shape must equal boxes shape
TEST_F(l2_normalize_bbox_test, case_y_shape_mismatch)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 16, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// ---- valid params -> ACL_SUCCESS ------------------------------------------------------------
TEST_F(l2_normalize_bbox_test, case_valid_normal_fp32)
{
    auto boxes = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 8, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACL_SUCCESS);
}

TEST_F(l2_normalize_bbox_test, case_valid_normal_fp16)
{
    auto boxes = TensorDesc({4, 256, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({4, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({4, 256, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACL_SUCCESS);
}

TEST_F(l2_normalize_bbox_test, case_valid_reversed_fp32)
{
    auto boxes = TensorDesc({2, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({2, 4, 8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, true), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACL_SUCCESS);
}

// empty tensor (num==0) -> fast-path success, workspace path short-circuited
TEST_F(l2_normalize_bbox_test, case_empty_tensor)
{
    auto boxes = TensorDesc({1, 0, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto shapeHw = TensorDesc({1, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 100);
    auto y = TensorDesc({1, 0, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnNormalizeBBox, INPUT(boxes, shapeHw, false), OUTPUT(y));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACL_SUCCESS);
}
