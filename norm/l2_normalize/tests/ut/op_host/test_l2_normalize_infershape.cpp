/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file test_l2_normalize_infershape.cpp
 * \brief L2Normalize infershape UT - iteration 2 A2 (PLAN.md wave2.a2 scope).
 *
 * One-in-one-out propagation contract (spec outputs.y, DESIGN.md "未知shape推导"):
 *   1. InferShape      : y.shape == x.shape for every known rank 1..8, dynamic
 *                        (-1) dims included (known-rank dynamic shape promised,
 *                        dynamic rank NOT promised - never constructed here).
 *   2. InferShapeRange : y range min/max propagated from x range min/max.
 *   3. InferDataType   : y.dtype == x.dtype (fp16/fp32 passthrough, the only two
 *                        spec dtype_policy combinations).
 *
 * Runs on x86 host gtest (no NPU): pure host-side derivation logic.
 */

#include <cstdint>
#include <iostream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ge;

namespace {
constexpr const char* kOpType = "L2Normalize";

// Deep shape equality (gert::Shape has no operator== in every SDK revision).
void ExpectShapeEq(const gert::Shape& got, const std::vector<int64_t>& want)
{
    ASSERT_EQ(got.GetDimNum(), want.size());
    for (size_t i = 0; i < want.size(); i++) {
        EXPECT_EQ(got.GetDim(static_cast<int64_t>(i)), want[i]) << "dim " << i;
    }
}
} // namespace

class L2NormalizeInferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "L2NormalizeInferShape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "L2NormalizeInferShape TearDown" << std::endl; }
};

// ---------------------------------------------------------------------------
// Registration smoke: all three one-in-one-out derivations are registered.
// ---------------------------------------------------------------------------
TEST_F(L2NormalizeInferShape, infershape_functions_registered)
{
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType);
    ASSERT_NE(opImpl, nullptr);
    EXPECT_NE(opImpl->infer_shape, nullptr);
    EXPECT_NE(opImpl->infer_shape_range, nullptr);
    EXPECT_NE(opImpl->infer_datatype, nullptr);
}

// ---------------------------------------------------------------------------
// InferShape: y.shape == x.shape over the full spec rank range [1, 8].
// ---------------------------------------------------------------------------

// Rank sweep 1..8: every rank propagates verbatim (spec shape_constraints
// global rank bounds; rank 1 and rank 8 are the boundary values).
TEST_F(L2NormalizeInferShape, infershape_rank1_to_rank8_propagation)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const std::vector<std::vector<int64_t>> shapes = {
        {128},                    // rank 1
        {32, 768},                // rank 2
        {4, 64, 32},              // rank 3
        {2, 3, 4, 5},             // rank 4
        {2, 300, 2, 3, 3072},     // rank 5
        {2, 3, 2, 3, 2, 3},       // rank 6
        {2, 3, 2, 3, 2, 3, 2},    // rank 7
        {2, 3, 2, 3, 2, 3, 2, 3}, // rank 8 (upper bound)
    };
    for (size_t rank = 1; rank <= shapes.size(); rank++) {
        const auto& want = shapes[rank - 1];
        gert::Shape xShape;
        for (auto d : want) {
            xShape.AppendDim(d);
        }
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(1, 1)
                          .IrInstanceNum({1}, {1})
                          .InputShapes({&xShape})
                          .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto* context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS) << "rank " << rank;
        const gert::Shape* yShape = context->GetOutputShape(0); // out-param: read back
        ASSERT_NE(yShape, nullptr) << "rank " << rank;
        ExpectShapeEq(*yShape, want);
    }
}

// Known-rank dynamic dims (-1) propagate position-preserving (spec
// shape_constraints: dynamic rank NOT promised, known-rank dynamic IS).
TEST_F(L2NormalizeInferShape, infershape_dynamic_dim_minus1_propagation)
{
    auto inferShapeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType)->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    const std::vector<std::vector<int64_t>> dynShapes = {
        {-1},            // single dynamic dim
        {-1, 768},       // dynamic leading
        {32, -1},        // dynamic trailing
        {-1, 2, 4, 16},  // TEST.md dyn_* form (typical 32)
        {1, 16, -1},     // TEST.md dyn form (middle)
        {1, 24, 1, -1},  // TEST.md dyn form (size-1 + trailing dynamic)
        {-1, -1, 4, 16}, // two dynamic dims
    };
    for (const auto& want : dynShapes) {
        gert::Shape xShape;
        for (auto d : want) {
            xShape.AppendDim(d);
        }
        auto holder = gert::InferShapeContextFaker()
                          .NodeIoNum(1, 1)
                          .IrInstanceNum({1}, {1})
                          .InputShapes({&xShape})
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .Build();
        auto* context = holder.GetContext<gert::InferShapeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(inferShapeFunc(context), ge::GRAPH_SUCCESS);
        const gert::Shape* yShape = context->GetOutputShape(0); // out-param: read back
        ASSERT_NE(yShape, nullptr);
        ExpectShapeEq(*yShape, want); // -1 stays -1 at the same position
    }
}

// ---------------------------------------------------------------------------
// InferShapeRange: one-in-one-out min/max propagation.
// ---------------------------------------------------------------------------

// Static range: y min/max == x min/max element-wise.
TEST_F(L2NormalizeInferShape, infershape_range_propagation)
{
    gert::Shape xMin{1, 2, 4, 16};
    gert::Shape xMax{200, 2, 4, 16};
    gert::Shape yMinPlaceholder{};
    gert::Shape yMaxPlaceholder{};
    gert::Range<gert::Shape> xRange(&xMin, &xMax);
    gert::Range<gert::Shape> yRange(&yMinPlaceholder, &yMaxPlaceholder);

    auto shapeRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType)->infer_shape_range;
    ASSERT_NE(shapeRangeFunc, nullptr);

    auto holder = gert::InferShapeRangeContextFaker()
                      .IrInputNum(1)
                      .NodeIoNum(1, 1)
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .InputShapeRanges({&xRange})
                      .OutputShapeRanges({&yRange})
                      .Build();
    auto* context = holder.GetContext<gert::InferShapeRangeContext>();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(shapeRangeFunc(context), ge::GRAPH_SUCCESS);

    auto* yShapeRange = context->GetOutputShapeRange(0);
    ASSERT_NE(yShapeRange, nullptr);
    ASSERT_NE(yShapeRange->GetMin(), nullptr);
    ASSERT_NE(yShapeRange->GetMax(), nullptr);
    ExpectShapeEq(*yShapeRange->GetMin(), {1, 2, 4, 16});
    ExpectShapeEq(*yShapeRange->GetMax(), {200, 2, 4, 16});
}

// Dynamic-dim range (TEST.md dyn_* typical/shape_range form): the -1 dim of the
// typical shape is bounded by [min, max] and the bounds propagate verbatim.
TEST_F(L2NormalizeInferShape, infershape_range_dynamic_dims_propagation)
{
    // (-1, 2) fp16 全归约 dyn form: only dim0 dynamic
    gert::Shape xMinA{1, 2};
    gert::Shape xMaxA{200, 2};
    // (-1, 300) 列归约 dyn form
    gert::Shape xMinB{1, 300};
    gert::Shape xMaxB{64, 300};

    for (size_t c = 0; c < 2; c++) {
        gert::Range<gert::Shape> xRange(c == 0 ? &xMinA : &xMinB, c == 0 ? &xMaxA : &xMaxB);
        gert::Shape yMinPh{};
        gert::Shape yMaxPh{};
        gert::Range<gert::Shape> yRange(&yMinPh, &yMaxPh);

        auto shapeRangeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType)->infer_shape_range;
        auto holder = gert::InferShapeRangeContextFaker()
                          .IrInputNum(1)
                          .NodeIoNum(1, 1)
                          .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                          .InputShapeRanges({&xRange})
                          .OutputShapeRanges({&yRange})
                          .Build();
        auto* context = holder.GetContext<gert::InferShapeRangeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(shapeRangeFunc(context), ge::GRAPH_SUCCESS);

        const std::vector<int64_t> wantMin = (c == 0) ? std::vector<int64_t>{1, 2} : std::vector<int64_t>{1, 300};
        const std::vector<int64_t> wantMax = (c == 0) ? std::vector<int64_t>{200, 2} : std::vector<int64_t>{64, 300};
        auto* yShapeRange = context->GetOutputShapeRange(0);
        ASSERT_NE(yShapeRange, nullptr);
        ASSERT_NE(yShapeRange->GetMin(), nullptr);
        ASSERT_NE(yShapeRange->GetMax(), nullptr);
        ExpectShapeEq(*yShapeRange->GetMin(), wantMin);
        ExpectShapeEq(*yShapeRange->GetMax(), wantMax);
    }
}

// ---------------------------------------------------------------------------
// InferDataType: y.dtype == x.dtype (spec dtype_policy, fp16/fp32 only).
// ---------------------------------------------------------------------------

TEST_F(L2NormalizeInferShape, infershape_dtype_passthrough)
{
    auto dataTypeFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpType)->infer_datatype;
    ASSERT_NE(dataTypeFunc, nullptr);

    const std::vector<ge::DataType> dtypes = {ge::DT_FLOAT16, ge::DT_FLOAT};
    for (auto dt : dtypes) {
        ge::DataType inDt = dt;
        ge::DataType outDt = ge::DT_UNDEFINED; // derived by the operator
        auto holder = gert::InferDataTypeContextFaker()
                          .NodeIoNum(1, 1)
                          .IrInstanceNum({1}, {1})
                          .NodeInputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                          .NodeOutputTd(0, dt, ge::FORMAT_ND, ge::FORMAT_ND)
                          .InputDataTypes({&inDt})
                          .OutputDataTypes({&outDt})
                          .Build();
        auto* context = holder.GetContext<gert::InferDataTypeContext>();
        ASSERT_NE(context, nullptr);
        EXPECT_EQ(dataTypeFunc(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), dt); // same_as_first_input
    }
}
