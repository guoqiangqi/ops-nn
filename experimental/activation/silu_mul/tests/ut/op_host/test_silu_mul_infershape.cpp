/**
 * Copyright (c) 2025 ChinaUnicom All Rights Reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../op_graph/silu_mul_proto.h"
#include "log/log.h"
class SiluMul : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SiluMul SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SiluMul TearDown" << std::endl;
    }
};

TEST_F(SiluMul, SiluMul_infershape_case_0)
{
    ge::op::SiluMul op;
    op.UpdateInputDesc("x", create_desc({4, 1, 1280}, ge::DT_FLOAT16));
    op.UpdateInputDesc("y", create_desc({4, 1, 1280}, ge::DT_FLOAT16));

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);
}