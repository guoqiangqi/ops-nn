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
 * \file test_dynamic_gru_v2_hidden_v2_infershape.cpp
 * \brief DynamicGRUV2HiddenV2 InferShape UT：六个输出均为 (T, B, H)，覆盖可选输入缺省与 shape 契约负例。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "kernel_run_context_facker.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"

namespace {
constexpr size_t kOutputNum = 6U;
const std::vector<uint32_t> kInputIrAll = {1, 1, 1, 1, 1};
const std::vector<uint32_t> kInputIrNoOpt = {1, 1, 0, 0, 0};
const std::vector<uint32_t> kOutputIr = {1, 1, 1, 1, 1, 1};

struct OutputShapes {
    OutputShapes() : shapes(kOutputNum)
    {
        for (auto& shape : shapes) {
            ptrs.push_back(&shape);
        }
    }
    std::vector<gert::StorageShape> shapes;
    std::vector<gert::StorageShape*> ptrs;
};

gert::KernelRunContextHolder BuildFaker(size_t inputNum, const std::vector<gert::StorageShape*>& inputs,
                                        OutputShapes& outputs, const std::vector<uint32_t>& inputIr,
                                        const std::vector<ge::DataType>& dtypes)
{
    gert::InferShapeContextFaker faker;
    faker.SetOpType("DynamicGruV2HiddenV2")
        .NodeIoNum(inputNum, kOutputNum)
        .IrInstanceNum(inputIr, kOutputIr)
        .InputShapes(inputs)
        .OutputShapes(outputs.ptrs);
    for (size_t i = 0U; i < dtypes.size(); ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), dtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0U; i < kOutputNum; ++i) {
        faker.NodeOutputTd(static_cast<int32_t>(i), ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    return faker.Build();
}

void ExpectOutputs(gert::InferShapeContext* context, const std::vector<int64_t>& expected)
{
    for (size_t i = 0U; i < kOutputNum; ++i) {
        const gert::Shape* shape = context->GetOutputShape(i);
        ASSERT_NE(shape, nullptr);
        ASSERT_EQ(shape->GetDimNum(), expected.size());
        for (size_t d = 0U; d < expected.size(); ++d) {
            EXPECT_EQ(shape->GetDim(d), expected[d]);
        }
    }
}
} // namespace

class DynamicGruV2HiddenV2InferShape : public testing::Test {
protected:
    void SetUp() override
    {
        auto* impl = gert::OpImplRegistry::GetInstance().GetOpImpl("DynamicGruV2HiddenV2");
        ASSERT_NE(impl, nullptr);
        inferShape_ = impl->infer_shape;
        ASSERT_NE(inferShape_, nullptr);
    }

    gert::OpImplRegisterV2::InferShapeKernelFunc inferShape_{nullptr};
};

// 正例 1：全部可选输入在位（bias + int32 长度表 + init_h）
TEST_F(DynamicGruV2HiddenV2InferShape, all_inputs)
{
    gert::StorageShape xw = {{4, 2, 24}, {4, 2, 24}};
    gert::StorageShape weight = {{8, 24}, {8, 24}};
    gert::StorageShape bias = {{24}, {24}};
    gert::StorageShape seq = {{2}, {2}};
    gert::StorageShape init = {{1, 2, 8}, {1, 2, 8}};
    OutputShapes outputs;

    auto holder = BuildFaker(5U, {&xw, &weight, &bias, &seq, &init}, outputs, kInputIrAll,
                             {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_INT32, ge::DT_FLOAT});
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShape_(context), ge::GRAPH_SUCCESS);
    ExpectOutputs(context, {4, 2, 8});
}

// 正例 2：可选输入全部缺省
TEST_F(DynamicGruV2HiddenV2InferShape, no_optional)
{
    gert::StorageShape xw = {{5, 3, 12}, {5, 3, 12}};
    gert::StorageShape weight = {{4, 12}, {4, 12}};
    OutputShapes outputs;

    auto holder =
        BuildFaker(2U, {&xw, &weight}, outputs, kInputIrNoOpt, {ge::DT_FLOAT, ge::DT_FLOAT});
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShape_(context), ge::GRAPH_SUCCESS);
    ExpectOutputs(context, {5, 3, 4});
}

// 正例 3：float16 逐元素掩码 (T, B, H)
TEST_F(DynamicGruV2HiddenV2InferShape, fp16_mask)
{
    gert::StorageShape xw = {{4, 2, 24}, {4, 2, 24}};
    gert::StorageShape weight = {{8, 24}, {8, 24}};
    gert::StorageShape seqMask = {{4, 2, 8}, {4, 2, 8}};
    OutputShapes outputs;

    auto holder = BuildFaker(3U, {&xw, &weight, &seqMask}, outputs, {1, 1, 0, 1, 0},
                             {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16});
    auto context = holder.GetContext<gert::InferShapeContext>();
    ASSERT_EQ(inferShape_(context), ge::GRAPH_SUCCESS);
    ExpectOutputs(context, {4, 2, 8});
}

// 负例 1：x_weight_input 不是 3D
TEST_F(DynamicGruV2HiddenV2InferShape, negative_xw_rank)
{
    gert::StorageShape xw = {{4, 24}, {4, 24}};
    gert::StorageShape weight = {{8, 24}, {8, 24}};
    OutputShapes outputs;

    auto holder =
        BuildFaker(2U, {&xw, &weight}, outputs, kInputIrNoOpt, {ge::DT_FLOAT, ge::DT_FLOAT});
    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShape_(context), ge::GRAPH_FAILED);
}

// 负例 2：weight_hidden 与 [H, 3H] 不一致
TEST_F(DynamicGruV2HiddenV2InferShape, negative_weight_shape)
{
    gert::StorageShape xw = {{4, 2, 24}, {4, 2, 24}};
    gert::StorageShape weight = {{8, 25}, {8, 25}};
    OutputShapes outputs;

    auto holder =
        BuildFaker(2U, {&xw, &weight}, outputs, kInputIrNoOpt, {ge::DT_FLOAT, ge::DT_FLOAT});
    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShape_(context), ge::GRAPH_FAILED);
}

// 负例 3：init_h 维度非法
TEST_F(DynamicGruV2HiddenV2InferShape, negative_init_rank)
{
    gert::StorageShape xw = {{4, 2, 24}, {4, 2, 24}};
    gert::StorageShape weight = {{8, 24}, {8, 24}};
    gert::StorageShape init = {{1, 1, 2, 8}, {1, 1, 2, 8}};
    OutputShapes outputs;

    auto holder = BuildFaker(3U, {&xw, &weight, &init}, outputs, {1, 1, 0, 0, 1},
                             {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT});
    auto context = holder.GetContext<gert::InferShapeContext>();
    EXPECT_EQ(inferShape_(context), ge::GRAPH_FAILED);
}
