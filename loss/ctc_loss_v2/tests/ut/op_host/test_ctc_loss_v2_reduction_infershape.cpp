/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_ctc_loss_v2_reduction_infershape.cpp
 * \brief
 */

#include <string>

#include <gtest/gtest.h>

#include "graph/operator.h"
#include "../../../op_graph/ctc_loss_v2_proto.h"
#include "../../../ctc_loss_v2_reduction_default.h"

TEST(CTCLossV2ReductionTest, default_reduction_is_mean)
{
    ge::Operator op("CTCLossV2");
    std::string reduction;
    ASSERT_EQ(op.GetAttr("reduction", reduction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(reduction, CTC_LOSS_V2_REDUCTION_DEFAULT);
}
