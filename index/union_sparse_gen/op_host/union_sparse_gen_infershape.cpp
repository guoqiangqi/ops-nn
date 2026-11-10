/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "union_sparse_gen_contract.h"
#include "union_sparse_gen_dfx.h"
#include <limits>

using namespace ge;

namespace ops {
namespace {
constexpr const char* kOpName = "UnionSparseGen";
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
        OP_LOGE_FOR_INVALID_SHAPEDIM(kOpName, UnionSparseGenDfx::kInputNames[index], std::to_string(shape->GetDimNum()),
                                     std::to_string(rank));
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace

static graphStatus InferShapeUnionSparseGen(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    if (CheckInputShape(context, kSparseIdx, 3) != GRAPH_SUCCESS ||
        CheckInputShape(context, kSparseCount, 2) != GRAPH_SUCCESS ||
        CheckInputShape(context, kCuSqlenQ, 1) != GRAPH_SUCCESS) {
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
    if ((*blockY != 4 && *blockY != 8 && *blockY != 16 && *blockY != 128) || *capacity <= 0 || *numGroups < 0 ||
        *capacity > std::numeric_limits<int64_t>::max() / *blockY) {
        UnionSparseGenDfx::InvalidArgument("blockY,capacity,numQUnionGroups",
                                           "actual=" + std::to_string(*blockY) + "," + std::to_string(*capacity) + "," +
                                               std::to_string(*numGroups) +
                                               "; expected Y in {4,8,16,128}, U>0, G>=0 and U*Y <= INT64_MAX");
        return GRAPH_FAILED;
    }
    const auto* logical = attrs->GetAttrPointer<int64_t>(6);
    const auto* maxQ = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kMaxQ);
    const auto* maxKv = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kMaxKv);
    const auto* layout = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kLayout);
    const auto* residual = attrs->GetAttrPointer<int64_t>(UnionSparseGenContract::kResidual);
    int64_t expectedCapacity = 0;
    if (!logical || !maxQ || !maxKv || !layout || !residual ||
        !UnionSparseGenContract::Attributes(*maxQ, *maxKv, *layout) ||
        !UnionSparseGenContract::Capacity(context->GetInputShape(kSparseIdx)->GetDim(2), *unionSize, *logical,
                                          *residual, expectedCapacity) ||
        *capacity != expectedCapacity) {
        UnionSparseGenDfx::InvalidArgument(
            "length/layout/capacity contract",
            "maxQSeqlen=" + (maxQ ? std::to_string(*maxQ) : "absent") +
                ", maxKvSeqlen=" + (maxKv ? std::to_string(*maxKv) : "absent") +
                ", layoutSparsePattern=" + (layout ? std::to_string(*layout) : "absent") +
                ", residualBlockMode=" + (residual ? std::to_string(*residual) : "absent") + ", maxLogicalBlocks=" +
                (logical ? std::to_string(*logical) : "absent") + ", W=" + std::to_string(*unionSize) +
                ", K=" + std::to_string(context->GetInputShape(kSparseIdx)->GetDim(2)) +
                ", capacity=" + std::to_string(*capacity) +
                "; expected max attributes >=-1, layout=4, residual in {0,1}, W in {8,16,32}, K>0, 1<=Lmax<=INT32_MAX, "
                "U=min(W*(K+residual),Lmax)");
        return GRAPH_FAILED;
    }

    const gert::Shape* sparseShape = context->GetInputShape(kSparseIdx);
    const int64_t heads = sparseShape->GetDim(0);
    if (!UnionSparseGenContract::InputFits(heads, sparseShape->GetDim(1), sparseShape->GetDim(2)) ||
        !UnionSparseGenContract::OutputFits(heads, *numGroups, *capacity, *blockY)) {
        UnionSparseGenDfx::InvalidArgument(
            "geometry", "sparseIdx=" + UnionSparseGenDfx::ShapeText(*sparseShape) +
                            ", G=" + std::to_string(*numGroups) + ", U=" + std::to_string(*capacity) +
                            ", Y=" + std::to_string(*blockY) +
                            "; dimensions must be nonnegative and int32 byte extents must fit int64");
        return GRAPH_FAILED;
    }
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

static graphStatus InferDataTypeUnionSparseGen(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    context->SetOutputDataType(0, DT_INT32);
    context->SetOutputDataType(1, DT_INT32);
    context->SetOutputDataType(2, DT_INT32);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(UnionSparseGen).InferShape(InferShapeUnionSparseGen).InferDataType(InferDataTypeUnionSparseGen);
} // namespace ops
