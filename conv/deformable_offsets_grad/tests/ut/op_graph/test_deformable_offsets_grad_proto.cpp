/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include <gtest/gtest.h>

#include "../../../op_graph/deformable_offsets_grad_proto.h"

TEST(DeformableOffsetsGradProto, DataFormatDefaultsToNhwc)
{
    ge::op::DeformableOffsetsGrad op("deformable_offsets_grad");
    ge::AscendString dataFormat;
    ASSERT_EQ(op.GetAttr(ge::AscendString("data_format"), dataFormat), ge::GRAPH_SUCCESS);
    EXPECT_STREQ(dataFormat.GetString(), "NHWC");
}
