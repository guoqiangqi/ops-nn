/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
#include <gtest/gtest.h>

#include "infershape_test_util.h"
#include "kernel_run_context_facker.h"
#include "register/op_impl_registry.h"
#include "tests/ut/common/any_value.h"
#include "optim/muon_bmm_scale_add/op_graph/muon_bmm_scale_add_proto.h"

using namespace ge;

TEST(MuonBmmScaleAddInferShape, ValidBatchMatmulShape)
{
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("MuonBmmScaleAdd")->infer_shape;
    gert::StorageShape x1 = {{2, 32, 64}, {2, 32, 64}};
    gert::StorageShape x2 = {{2, 64, 128}, {2, 64, 128}};
    gert::StorageShape bias = {{2, 32, 128}, {2, 32, 128}};
    gert::StorageShape y = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1, &x2, &bias})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_NE(inferShape, nullptr);
    ASSERT_EQ(inferShape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)->GetDim(0), 2);
    EXPECT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)->GetDim(1), 32);
    EXPECT_EQ(holder.GetContext<gert::InferShapeContext>()->GetOutputShape(0)->GetDim(2), 128);
}

TEST(MuonBmmScaleAddInferShape, RejectsKDimensionMismatch)
{
    auto inferShape = gert::OpImplRegistry::GetInstance().GetOpImpl("MuonBmmScaleAdd")->infer_shape;
    gert::StorageShape x1 = {{1, 8, 64}, {1, 8, 64}};
    gert::StorageShape x2 = {{1, 32, 16}, {1, 32, 16}};
    gert::StorageShape bias = {{1, 8, 16}, {1, 8, 16}};
    gert::StorageShape y = {{}, {}};
    auto holder = gert::InferShapeContextFaker()
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&x1, &x2, &bias})
                      .OutputShapes({&y})
                      .NodeInputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .Build();
    ASSERT_NE(inferShape, nullptr);
    EXPECT_EQ(inferShape(holder.GetContext<gert::InferShapeContext>()), ge::GRAPH_FAILED);
}
