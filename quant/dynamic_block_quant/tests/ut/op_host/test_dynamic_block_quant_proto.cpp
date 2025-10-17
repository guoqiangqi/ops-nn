/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_dynamic_block_quant_proto.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <vector>
#include "quantize_ops.h"
#include "common/utils/ut_op_common.h"
#include "array_ops.h"
#include "util/util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"

using namespace ge;

class DynamicBlockQuantTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "dynamic_block_quant test SetUp" << std::endl;
}

    static void TearDownTestCase() {
        std::cout << "dynamic_block_quant test TearDown" << std::endl;
    }
};

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_test_case_1) {
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({128, 128});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", XDesc);

    Runtime2TestParam param{{"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size"}};
    EXPECT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = quant_op.GetOutputDesc(0);
    auto output_scale_desc = quant_op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {128, 128};
    std::vector<int64_t> expected_scale_shape = {128, 1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_scale_desc.GetShape().GetDims(), expected_scale_shape);
}

TEST_F(DynamicBlockQuantTest, dynamic_block_quant_test_case_2) {
    ge::op::DynamicBlockQuant quant_op;
    ge::TensorDesc XDesc;
    ge::Shape xShape({1, 128});
    XDesc.SetDataType(ge::DT_FLOAT16);
    XDesc.SetShape(xShape);
    XDesc.SetOriginShape(xShape);
    quant_op.UpdateInputDesc("x", XDesc);

    Runtime2TestParam param{{"min_scale", "round_mode", "dst_type", "row_block_size", "col_block_size"}};
    EXPECT_EQ(InferShapeTest(quant_op, param), ge::GRAPH_SUCCESS);

    auto output_y_desc = quant_op.GetOutputDesc(0);
    auto output_scale_desc = quant_op.GetOutputDesc(1);
    std::vector<int64_t> expected_y_shape = {1, 128};
    std::vector<int64_t> expected_scale_shape = {1, 1};
    EXPECT_EQ(output_y_desc.GetShape().GetDims(), expected_y_shape);
    EXPECT_EQ(output_scale_desc.GetShape().GetDims(), expected_scale_shape);
}
