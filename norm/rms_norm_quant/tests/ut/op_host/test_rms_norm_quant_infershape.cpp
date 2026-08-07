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
 * \file test_rms_norm_quant_proto.cpp
 * \brief
 */

#include "test_rms_norm_common_proto.h"
#include "infershape_test_util.h"
#include "log/log.h"

// RmsNormQuant
TEST_F(RmsNormAtb, RmsNormQuant_infershape)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 32, 512}, {32, 32, 512}};
    gert::StorageShape gammaShape = {{1, 512}, {1, 512}};
    gert::StorageShape betaShape = {{1, 512}, {1, 512}};
    gert::StorageShape scaleAndOffsetShape = {{1}, {1}};

    gert::StorageShape resultShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &betaShape, &scaleAndOffsetShape, &scaleAndOffsetShape})
                      .OutputShapes({&resultShape})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                                  {"high_precision_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"gemma_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<bool>(2)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    auto output0 = holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0);
    ASSERT_EQ(Ops::Base::ToString(*output0), "[32, 32, 512]");
}

TEST_F(RmsNormAtb, RmsNormQuant_infershape_failed_in_shape)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 32, 512}, {32, 32, 512}};
    gert::StorageShape gammaShape = {{1, 512}, {1, 512}};
    gert::StorageShape betaShape = {{11, 512}, {11, 512}};
    gert::StorageShape scaleAndOffsetShape = {{1}, {1}};

    gert::StorageShape resultShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &betaShape, &scaleAndOffsetShape, &scaleAndOffsetShape})
                      .OutputShapes({&resultShape})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                                  {"high_precision_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"gemma_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<bool>(2)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}

TEST_F(RmsNormAtb, RmsNormQuant_infershape_failed_in_dim)
{
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant"), nullptr);
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("RmsNormQuant")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    gert::StorageShape xShape = {{32, 32, 512}, {32, 32, 512}};
    gert::StorageShape gammaShape = {{1, 512}, {1, 512}};
    gert::StorageShape betaShape = {{1, 1, 512}, {1, 1, 512}};
    gert::StorageShape scaleAndOffsetShape = {{1}, {1}};

    gert::StorageShape resultShape;

    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &gammaShape, &betaShape, &scaleAndOffsetShape, &scaleAndOffsetShape})
                      .OutputShapes({&resultShape})
                      .NodeAttrs({{"epsilon", Ops::NN::AnyValue::CreateFrom<float>(0.01)},
                                  {"high_precision_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"gemma_mode", Ops::NN::AnyValue::CreateFrom<bool>(true)},
                                  {"dst_type", Ops::NN::AnyValue::CreateFrom<bool>(2)}})
                      .Build();

    ASSERT_EQ(inferShapeFunc(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
