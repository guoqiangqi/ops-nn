/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "base/context_builder/op_infer_shape_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "exe_graph/runtime/runtime_tensor.h"
#include "../../../op_graph/dynamic_augru_proto.h"

namespace ops {
ge::graphStatus InferShapeForDynamicAUGRU(gert::InferShapeContext* context);
ge::graphStatus InferDataType4DynamicAUGRU(gert::InferDataTypeContext* context);
} // namespace ops

namespace {
constexpr size_t kInputNum = 8;
constexpr size_t kOutputNum = 7;

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

// Keeps the input tensors alive alongside the context that points at them.
struct ShapeContextCase {
    std::vector<gert::Tensor> tensors;
    gert::ContextHolder<gert::InferShapeContext> holder;
};

// Builds a shape-inference context. `inputShapes` has one entry per IR input;
// an entry whose `inputInstances` count is 0 models an absent optional input.
ShapeContextCase BuildShapeContext(const std::vector<std::vector<int64_t>>& inputShapes,
                                   const std::vector<uint32_t>& inputInstances)
{
    ShapeContextCase result;
    std::vector<gert::Tensor*> tensorPtrs;
    for (size_t i = 0; i < inputShapes.size(); ++i) {
        if (inputInstances[i] == 0) {
            continue;
        }
        result.tensors.emplace_back(MakeStorageShape(inputShapes[i]),
                                    gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {}), ge::DT_FLOAT16);
    }
    for (auto& tensor : result.tensors) {
        tensorPtrs.push_back(&tensor);
    }

    gert::OpInferShapeContextBuilder builder;
    builder.OpType("DynamicAUGRU").OpName("dynamic_augru_shape");
    builder.IOInstanceNum(inputInstances, std::vector<uint32_t>(kOutputNum, 1));
    builder.InputTensors(tensorPtrs);
    for (size_t i = 0; i < kOutputNum; ++i) {
        builder.OutputTensorDesc(i, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    result.holder = builder.Build();
    return result;
}

// Builds a dtype-inference context. Absent optional inputs are modeled with
// DT_UNDEFINED descriptors (with every IR input instantiated, IR index equals
// node index, so there is no index ambiguity).
gert::ContextHolder<gert::InferDataTypeContext> BuildDataTypeContext(
    const std::array<ge::DataType, kInputNum>& inputDtypes)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DynamicAUGRU").OpName("dynamic_augru_dtype");
    builder.IONum(kInputNum, kOutputNum);
    for (size_t i = 0; i < kInputNum; ++i) {
        builder.InputTensorDesc(i, inputDtypes[i], ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < kOutputNum; ++i) {
        builder.OutputTensorDesc(i, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    return builder.Build();
}
} // namespace

TEST(DynamicAUGRUGraphInfershape, unknown_rank_with_missing_optional_inputs)
{
    auto shapeCase = BuildShapeContext({{-2}, {-2}, {-2}, {-2}, {}, {}, {}, {}},
                                       {1, 1, 1, 1, 0, 0, 0, 0});
    auto* context = shapeCase.holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferShapeForDynamicAUGRU(context), ge::GRAPH_SUCCESS);
    for (size_t i = 0; i < kOutputNum; ++i) {
        ASSERT_NE(context->GetOutputShape(i), nullptr);
        EXPECT_EQ(*context->GetOutputShape(i), gert::Shape({-1, -1, -1}));
    }
}

TEST(DynamicAUGRUGraphInfershape, merges_optional_dimensions)
{
    // bias_hidden {21} and seq_length {9,4,7} resolve time/batch/hidden;
    // bias_input and init_h are absent.
    auto shapeCase = BuildShapeContext({{-2}, {-2}, {-2}, {-2}, {}, {21}, {9, 4, 7}, {}},
                                       {1, 1, 1, 1, 0, 1, 1, 0});
    auto* context = shapeCase.holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(ops::InferShapeForDynamicAUGRU(context), ge::GRAPH_SUCCESS);
    for (size_t i = 0; i < kOutputNum; ++i) {
        EXPECT_EQ(*context->GetOutputShape(i), gert::Shape({9, 4, 7}));
    }

    // x with a conflicting batch dimension is rejected.
    auto conflict = BuildShapeContext({{-1, 5, -1}, {-2}, {-2}, {-2}, {}, {21}, {9, 4, 7}, {}},
                                      {1, 1, 1, 1, 0, 1, 1, 0});
    ASSERT_NE(conflict.holder.GetContext(), nullptr);
    EXPECT_EQ(ops::InferShapeForDynamicAUGRU(conflict.holder.GetContext()), ge::GRAPH_FAILED);
}

TEST(DynamicAUGRUGraphInfershape, rejects_invalid_known_rank)
{
    auto shapeCase = BuildShapeContext({{2, 5}, {5, 21}, {7, 21}, {-1, 2}, {}, {}, {}, {}},
                                       {1, 1, 1, 1, 0, 0, 0, 0});
    auto* context = shapeCase.holder.GetContext();
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(ops::InferShapeForDynamicAUGRU(context), ge::GRAPH_FAILED);
}

TEST(DynamicAUGRUGraphInfershape, inferdtype_follows_state_inputs)
{
    // Without state inputs the output dtype falls back to x; seq_length INT32
    // does not leak into the state-output dtype.
    auto fallback = BuildDataTypeContext({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                          ge::DT_UNDEFINED, ge::DT_UNDEFINED, ge::DT_INT32, ge::DT_UNDEFINED});
    auto* fallbackCtx = fallback.GetContext();
    ASSERT_NE(fallbackCtx, nullptr);
    ASSERT_EQ(ops::InferDataType4DynamicAUGRU(fallbackCtx), ge::GRAPH_SUCCESS);
    for (size_t i = 0; i < kOutputNum; ++i) {
        EXPECT_EQ(fallbackCtx->GetOutputDataType(i), ge::DT_FLOAT16);
    }

    // bias_hidden FLOAT overrides the x fallback.
    auto biasHidden = BuildDataTypeContext({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
                                            ge::DT_UNDEFINED, ge::DT_FLOAT, ge::DT_UNDEFINED, ge::DT_UNDEFINED});
    auto* biasHiddenCtx = biasHidden.GetContext();
    ASSERT_NE(biasHiddenCtx, nullptr);
    ASSERT_EQ(ops::InferDataType4DynamicAUGRU(biasHiddenCtx), ge::GRAPH_SUCCESS);
    for (size_t i = 0; i < kOutputNum; ++i) {
        EXPECT_EQ(biasHiddenCtx->GetOutputDataType(i), ge::DT_FLOAT);
    }
}

TEST(DynamicAUGRUGraphInfershape, registers_graph_infer_callbacks)
{
    auto registry = std::make_shared<gert::OpImplSpaceRegistryV2>();
    gert::OppSoDesc graphSo({ge::AscendString(DYNAMIC_AUGRU_GRAPH_REGISTRY_SO)}, "dynamic_augru_graph_ut");
    ASSERT_EQ(registry->AddSoToRegistry(graphSo), ge::GRAPH_SUCCESS);
    const auto* impl = registry->GetOpImpl("DynamicAUGRU");
    ASSERT_NE(impl, nullptr);
    EXPECT_NE(impl->infer_shape, nullptr);
    EXPECT_NE(impl->infer_datatype, nullptr);
}
