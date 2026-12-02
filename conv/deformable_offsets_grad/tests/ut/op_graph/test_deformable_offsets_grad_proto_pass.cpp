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
 * \file test_deformable_offsets_grad_proto_pass.cpp
 * \brief Verify the DeformableOffsetsGrad proto default of data_format is NHWC (issue #6803).
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../op_graph/deformable_offsets_grad_proto.h"

TEST(DeformableOffsetsGradProto, DataFormatDefaultsToNhwc)
{
    ge::op::DeformableOffsetsGrad op("deformable_offsets_grad");
    std::string dataFormat;
    ASSERT_EQ(op.GetAttr("data_format", dataFormat), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dataFormat, "NHWC");
}
