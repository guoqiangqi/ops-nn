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
 * \file test_turbo_quant_infershape.cpp
 * \brief
 */
#include <gtest/gtest.h>
#include <vector>
#include "ut_op_common.h"
#include "infershape_test_util.h"
#include "log/log.h"
#include "../../../op_graph/turbo_quant_proto.h"

using namespace ge;

class TurboQuantInferShapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "turbo_quant infershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "turbo_quant infershape TearDown" << std::endl; }
};

static void RunInferShape(const std::vector<int64_t>& latentDims, const std::vector<int64_t>& expectYDims,
                          const std::vector<int64_t>& expectScaleDims,
                          ge::graphStatus expectedStatus = ge::GRAPH_SUCCESS)
{
    ge::op::TurboQuant op;

    ge::TensorDesc latentDesc;
    ge::Shape latentShape(latentDims);
    latentDesc.SetDataType(ge::DT_FLOAT);
    latentDesc.SetShape(latentShape);
    latentDesc.SetOriginShape(latentShape);
    op.UpdateInputDesc("latent", latentDesc);

    ge::TensorDesc centDesc;
    ge::Shape centShape({16});
    centDesc.SetDataType(ge::DT_FLOAT);
    centDesc.SetShape(centShape);
    centDesc.SetOriginShape(centShape);
    op.UpdateInputDesc("centroids", centDesc);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), expectedStatus);
    if (expectedStatus == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(op.GetOutputDesc(0).GetShape().GetDims(), expectYDims);
        EXPECT_EQ(op.GetOutputDesc(1).GetShape().GetDims(), expectScaleDims);
    }
}

// y stores headDim / 2 packed bytes; scale stores one fp16 norm per token.
TEST_F(TurboQuantInferShapeTest, head_dim_512) { RunInferShape({128, 512}, {128, 256}, {128}); }

TEST_F(TurboQuantInferShapeTest, single_token) { RunInferShape({1, 512}, {1, 256}, {1}); }

// The runtime kernel currently supports only headDim=512, so shape inference rejects other known sizes.
TEST_F(TurboQuantInferShapeTest, unsupported_head_dim_128)
{
    RunInferShape({8, 128}, {}, {}, ge::GRAPH_FAILED);
}

TEST_F(TurboQuantInferShapeTest, unsupported_head_dim_256)
{
    RunInferShape({8, 256}, {}, {}, ge::GRAPH_FAILED);
}

TEST_F(TurboQuantInferShapeTest, unsupported_head_dim_1024)
{
    RunInferShape({8, 1024}, {}, {}, ge::GRAPH_FAILED);
}

TEST_F(TurboQuantInferShapeTest, unsupported_odd_head_dim)
{
    RunInferShape({8, 513}, {}, {}, ge::GRAPH_FAILED);
}

TEST_F(TurboQuantInferShapeTest, dynamic_token_dim) { RunInferShape({-1, 512}, {-1, 256}, {-1}); }

TEST_F(TurboQuantInferShapeTest, dynamic_head_dim) { RunInferShape({8, -1}, {8, -1}, {8}); }

TEST_F(TurboQuantInferShapeTest, invalid_rank)
{
    ge::op::TurboQuant op;

    ge::TensorDesc latentDesc;
    ge::Shape latentShape({4, 8, 512});
    latentDesc.SetDataType(ge::DT_FLOAT);
    latentDesc.SetShape(latentShape);
    latentDesc.SetOriginShape(latentShape);
    op.UpdateInputDesc("latent", latentDesc);

    ge::TensorDesc centDesc;
    ge::Shape centShape({16});
    centDesc.SetDataType(ge::DT_FLOAT);
    centDesc.SetShape(centShape);
    centDesc.SetOriginShape(centShape);
    op.UpdateInputDesc("centroids", centDesc);

    Runtime2TestParam param;
    EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_FAILED);
}
