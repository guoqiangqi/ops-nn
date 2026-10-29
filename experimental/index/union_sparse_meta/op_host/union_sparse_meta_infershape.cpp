/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include <limits>

using namespace ge;

namespace ops {
namespace {
constexpr const char* kOpName = "UnionSparseMeta";
constexpr size_t kSparseIdx = 0;
constexpr size_t kSparseCount = 1;
constexpr size_t kCuSqlenQ = 2;
constexpr size_t kCuSqlenKv = 3;
constexpr size_t kBlockYAttr = 1;
constexpr size_t kUnionSizeAttr = 2;
constexpr size_t kCapacityAttr = 4;
constexpr size_t kNumGroupsAttr = 5;

graphStatus CheckInputShape(const gert::InferShapeContext* context, size_t index, size_t rank)
{
    const gert::Shape* shape = context->GetInputShape(index);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    if (shape->GetDimNum() != rank) {
        OP_LOGE(kOpName, "input %zu must be rank %zu, got %zu", index, rank, shape->GetDimNum());
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace

static graphStatus InferShapeUnionSparseMeta(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    if (CheckInputShape(context, kSparseIdx, 3) != GRAPH_SUCCESS ||
        CheckInputShape(context, kSparseCount, 2) != GRAPH_SUCCESS ||
        CheckInputShape(context, kCuSqlenQ, 1) != GRAPH_SUCCESS ||
        CheckInputShape(context, kCuSqlenKv, 1) != GRAPH_SUCCESS) {
        return GRAPH_FAILED;
    }
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* blockY = attrs->GetAttrPointer<int64_t>(kBlockYAttr);
    const int64_t* unionSize = attrs->GetAttrPointer<int64_t>(kUnionSizeAttr);
    const int64_t* capacity = attrs->GetAttrPointer<int64_t>(kCapacityAttr);
    const int64_t* numGroups = attrs->GetAttrPointer<int64_t>(kNumGroupsAttr);
    OP_CHECK_NULL_WITH_CONTEXT(context, blockY);
    OP_CHECK_NULL_WITH_CONTEXT(context, unionSize);
    OP_CHECK_NULL_WITH_CONTEXT(context, capacity);
    OP_CHECK_NULL_WITH_CONTEXT(context, numGroups);
    if ((*blockY != 8 && *blockY != 16 && *blockY != 128) || *capacity <= 0 || *numGroups < 0 ||
        *capacity > std::numeric_limits<int64_t>::max() / *blockY) {
        return GRAPH_FAILED;
    }
    (void)unionSize;

    const gert::Shape* sparseShape = context->GetInputShape(kSparseIdx);
    const int64_t heads = sparseShape->GetDim(0);
    gert::Shape* unionShape = context->GetOutputShape(0);
    gert::Shape* countShape = context->GetOutputShape(1);
    gert::Shape* maskShape = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, unionShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, countShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, maskShape);

    unionShape->SetDimNum(3);
    unionShape->SetDim(0, heads);
    unionShape->SetDim(1, *numGroups);
    unionShape->SetDim(2, *capacity);
    countShape->SetDimNum(2);
    countShape->SetDim(0, heads);
    countShape->SetDim(1, *numGroups);
    maskShape->SetDimNum(3);
    maskShape->SetDim(0, heads);
    maskShape->SetDim(1, *numGroups);
    maskShape->SetDim(2, *capacity * *blockY);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataTypeUnionSparseMeta(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    context->SetOutputDataType(0, DT_INT32);
    context->SetOutputDataType(1, DT_INT32);
    context->SetOutputDataType(2, DT_INT32);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(UnionSparseMeta)
    .InferShape(InferShapeUnionSparseMeta)
    .InferDataType(InferDataTypeUnionSparseMeta);
} // namespace ops
