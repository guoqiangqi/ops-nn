/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License for the specific language governing permissions and limitations under the License.
 */

#include <gtest/gtest.h>
#include "infershape_test_util.h"
#include "register/op_impl_registry.h"
#include "../../../op_graph/bn_training_update_v3_proto.h"

namespace {
ge::graphStatus RunInferShape(gert::Shape& xShape, gert::Shape& scaleShape,
                              gert::Shape& yShape, gert::Shape& batchMeanShape,
                              gert::Shape& batchVarShape, gert::Shape& reserve1Shape,
                              gert::Shape& reserve2Shape)
{
    auto* opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl("BNTrainingUpdateV3");
    if (opImpl == nullptr || opImpl->infer_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 5)
                      .IrInstanceNum({1, 1, 1, 1, 1}, {1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &scaleShape, &scaleShape, &scaleShape, &scaleShape})
                      .OutputShapes({&yShape, &batchMeanShape, &batchVarShape, &reserve1Shape, &reserve2Shape})
                      .Build();
    return opImpl->infer_shape(holder.GetContext<gert::InferShapeContext>());
}
} // namespace

TEST(BNTrainingUpdateV3InferShapeTest, reject_rank1_and_accept_minimum_rank2)
{
    gert::Shape rank1X = {8};
    gert::Shape scale = {8};
    gert::Shape y = {};
    gert::Shape batchMean = {};
    gert::Shape batchVar = {};
    gert::Shape reserve1 = {};
    gert::Shape reserve2 = {};
    EXPECT_EQ(RunInferShape(rank1X, scale, y, batchMean, batchVar, reserve1, reserve2), ge::GRAPH_FAILED);

    gert::Shape rank2X = {2, 8};
    EXPECT_EQ(RunInferShape(rank2X, scale, y, batchMean, batchVar, reserve1, reserve2), ge::GRAPH_SUCCESS);
    ASSERT_EQ(y.GetDimNum(), 2U);
    EXPECT_EQ(y.GetDim(0), 2);
    EXPECT_EQ(y.GetDim(1), 8);
}
