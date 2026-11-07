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
 * \file embedding_hash_table_export_infershape.cpp
 * \brief embedding hash table export
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_api/op_util.h"

using namespace ge;
namespace ops {

static constexpr size_t INPUT_TABLE_HANDLE_IDX = 0;
static constexpr size_t INPUT_TABLE_SIZE_IDX = 1;
static constexpr size_t INPUT_EMBEDDING_DIMS_IDX = 2;
static constexpr size_t INPUT_BUCKET_SIZE_IDX = 3;

static constexpr size_t OUPUT_KEYS_IDX = 0;
static constexpr size_t OUPUT_COUNTERS_IDX = 1;
static constexpr size_t OUPUT_FILTER_FLAGS_IDX = 2;
static constexpr size_t OUPUT_VALUES_IDX = 3;
static constexpr size_t OUPUT_VALUES_DIM_NUM = 2;
static constexpr size_t DYNAMIC_OUTPUT_NUM = 4;
static constexpr int64_t UNKNOWN_DIM = -1;

// The four inputs are 1-D lists.  A list shape can carry either a known
// element count ([N]), an unknown count ([-1]), or an unknown rank ([-2]).
// GetShapeSize() is not suitable for this distinction because it returns a
// negative value for both dynamic encodings.
int64_t GetKnownListSize(const gert::Shape* shape)
{
    if (shape == nullptr || shape->GetDimNum() != 1) {
        return -1;
    }
    const int64_t listSize = shape->GetDim(0);
    return listSize >= 0 ? listSize : -1;
}

int64_t ResolveTableCount(const gert::InferShapeContext* context)
{
    int64_t numTable = GetKnownListSize(context->GetInputShape(INPUT_TABLE_SIZE_IDX));
    if (numTable >= 0) {
        return numTable;
    }

    numTable = GetKnownListSize(context->GetInputShape(INPUT_EMBEDDING_DIMS_IDX));
    if (numTable >= 0) {
        return numTable;
    }

    const int64_t outputNum = context->GetComputeNodeOutputNum();
    if (outputNum < 0 || outputNum % static_cast<int64_t>(DYNAMIC_OUTPUT_NUM) != 0) {
        return -1;
    }
    return outputNum / static_cast<int64_t>(DYNAMIC_OUTPUT_NUM);
}

void SetUnknownOutputShape(gert::Shape* shape, size_t dimNum)
{
    shape->SetDimNum(0);
    for (size_t i = 0; i < dimNum; ++i) {
        shape->AppendDim(UNKNOWN_DIM);
    }
}

// ----------------EmbeddingHashTableExport InferShape Begin-------------------
graphStatus CheckEmbeddingHashTableExportParams(const gert::InferShapeContext* context, int64_t numTable,
                                                int64_t numEmbeddingDim)
{
    if (numTable < 0) {
        std::string errMsg = "The shape size of table_sizes must be greater than or equal to 0";
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "table_sizes",
                                                  std::to_string(numTable).c_str(), errMsg.c_str());
        return GRAPH_FAILED;
    }

    if (numEmbeddingDim >= 0 && numEmbeddingDim != numTable) {
        std::string errMsg = "The shape sizes of embedding_dims and table_sizes must be the same, got shape size of "
                             "table_sizes is " +
                             std::to_string(numTable);
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "embedding_dims",
                                                  std::to_string(numEmbeddingDim).c_str(), errMsg.c_str());
        return GRAPH_FAILED;
    }
    auto tableHandleShape = context->GetInputShape(INPUT_TABLE_HANDLE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, tableHandleShape);
    int64_t tableHandleNum = GetKnownListSize(tableHandleShape);
    if (tableHandleNum >= 0 && tableHandleNum != numTable) {
        std::string errMsg = "The shape sizes of table_handles and table_sizes must be the same, got shape size of "
                             "table_sizes is " +
                             std::to_string(numTable);
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "table_handles",
                                                  std::to_string(tableHandleNum).c_str(), errMsg.c_str());
        return GRAPH_FAILED;
    }
    auto bucketSizeShape = context->GetInputShape(INPUT_BUCKET_SIZE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, bucketSizeShape);
    int64_t bucketSizeNum = GetKnownListSize(bucketSizeShape);
    if (bucketSizeNum >= 0 && bucketSizeNum != numTable) {
        std::string errMsg = "The shape sizes of bucket_sizes and table_sizes must be the same, got shape size of "
                             "table_sizes is " +
                             std::to_string(numTable);
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "bucket_sizes",
                                                  std::to_string(bucketSizeNum).c_str(), errMsg.c_str());
        return GRAPH_FAILED;
    }
    int64_t totalOutNum = context->GetComputeNodeOutputNum();
    int64_t exceptOutNum = static_cast<int64_t>(numTable * DYNAMIC_OUTPUT_NUM);
    OP_CHECK_IF(totalOutNum != exceptOutNum,
                OP_LOGE(context->GetNodeName(), "Expected the number of total outputs is %ld but actual is %ld",
                        exceptOutNum, totalOutNum),
                return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus InferShape4EmbeddingHashTableExportNull(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferShape4EmbeddingHashTableExportNull start");
    const int64_t numTable = ResolveTableCount(context);
    OP_CHECK_IF(numTable < 0, OP_LOGE(context->GetNodeName(), "Cannot determine the number of dynamic table outputs"),
                return GRAPH_FAILED);
    for (int64_t i = 0; i < numTable; i++) {
        gert::Shape* outKeyShape = context->GetOutputShape(OUPUT_KEYS_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outKeyShape);
        SetUnknownOutputShape(outKeyShape, 1);
        gert::Shape* outCounterShape = context->GetOutputShape(OUPUT_COUNTERS_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outCounterShape);
        SetUnknownOutputShape(outCounterShape, 1);
        gert::Shape* outFilterFlagShape = context->GetOutputShape(OUPUT_FILTER_FLAGS_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outFilterFlagShape);
        SetUnknownOutputShape(outFilterFlagShape, 1);
        gert::Shape* outValueShape = context->GetOutputShape(OUPUT_VALUES_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outValueShape);
        SetUnknownOutputShape(outValueShape, OUPUT_VALUES_DIM_NUM);
    }

    OP_LOGD(context->GetNodeName(), "InferShape4EmbeddingHashTableExportNull end");
    return GRAPH_SUCCESS;
}

graphStatus InferShape4EmbeddingHashTableExport(gert::InferShapeContext* context)
{
    auto tableSizeTensor = context->GetInputTensor(INPUT_TABLE_SIZE_IDX);
    const int64_t numTable = ResolveTableCount(context);
    OP_CHECK_IF(numTable < 0, OP_LOGE(context->GetNodeName(), "Cannot determine the number of dynamic table outputs"),
                return GRAPH_FAILED);
    const auto* tableSizeShape = context->GetInputShape(INPUT_TABLE_SIZE_IDX);
    auto embeddingDimTensor = context->GetInputTensor(INPUT_EMBEDDING_DIMS_IDX);
    const auto* embeddingDimShape = context->GetInputShape(INPUT_EMBEDDING_DIMS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, embeddingDimShape);
    const int64_t numEmbeddingDim = GetKnownListSize(embeddingDimShape);
    OP_CHECK_IF(CheckEmbeddingHashTableExportParams(context, numTable, numEmbeddingDim) == GRAPH_FAILED,
                OP_LOGE(context->GetNodeName(), "check split params failed."), return GRAPH_FAILED);

    const bool tableSizeDataKnown = tableSizeTensor != nullptr && Ops::Nn::IsConstTensor(tableSizeTensor) &&
                                    GetKnownListSize(tableSizeShape) == numTable;
    const bool embeddingDimDataKnown = embeddingDimTensor != nullptr && Ops::Nn::IsConstTensor(embeddingDimTensor) &&
                                       numEmbeddingDim == numTable;
    const int64_t* tableSizeValue = tableSizeDataKnown ? tableSizeTensor->GetData<int64_t>() : nullptr;
    const int64_t* embeddingDimValue = embeddingDimDataKnown ? embeddingDimTensor->GetData<int64_t>() : nullptr;

    // A const tensor with no data (for example, a dynamic input or an empty
    // placeholder from InferShapeContextFaker) is still unknown to InferShape.
    // Only readable const data is eligible for value validation/propagation.
    const bool tableSizeValuesKnown = tableSizeDataKnown && tableSizeValue != nullptr;
    const bool embeddingDimValuesKnown = embeddingDimDataKnown && embeddingDimValue != nullptr;
    for (int64_t i = 0; i < numTable; i++) {
        if (tableSizeValuesKnown && tableSizeValue[i] < 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "table_sizes",
                                                  std::to_string(tableSizeValue[i]).c_str(),
                                                  "Each table size must be greater than or equal to 0");
            return GRAPH_FAILED;
        }
        const int64_t tableSize = tableSizeValuesKnown ? tableSizeValue[i] : UNKNOWN_DIM;
        const int64_t embeddingDim = embeddingDimValuesKnown ? embeddingDimValue[i] : UNKNOWN_DIM;
        gert::Shape* outKeyShape = context->GetOutputShape(OUPUT_KEYS_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outKeyShape);
        outKeyShape->SetDimNum(0);
        outKeyShape->AppendDim(tableSize);
        gert::Shape* outCounterShape = context->GetOutputShape(OUPUT_COUNTERS_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outCounterShape);
        outCounterShape->SetDimNum(0);
        outCounterShape->AppendDim(tableSize);
        gert::Shape* outFilterFlagShape = context->GetOutputShape(OUPUT_FILTER_FLAGS_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outFilterFlagShape);
        outFilterFlagShape->SetDimNum(0);
        outFilterFlagShape->AppendDim(tableSize);
        gert::Shape* outValueShape = context->GetOutputShape(OUPUT_VALUES_IDX * numTable + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outValueShape);
        outValueShape->SetDimNum(0);
        outValueShape->AppendDim(tableSize);
        outValueShape->AppendDim(embeddingDim);
    }

    return GRAPH_SUCCESS;
}

graphStatus InferDataType4EmbeddingHashTableExport(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataType4EmbeddingHashTableExport start");
    int64_t totalOutNum = context->GetComputeNodeOutputNum();
    ;
    int64_t numTable = static_cast<int64_t>(totalOutNum / DYNAMIC_OUTPUT_NUM);
    for (int64_t i = 0; i < numTable; i++) {
        context->SetOutputDataType(OUPUT_KEYS_IDX * numTable + i, DT_INT64);         // keys
        context->SetOutputDataType(OUPUT_COUNTERS_IDX * numTable + i, DT_UINT64);    // counters
        context->SetOutputDataType(OUPUT_FILTER_FLAGS_IDX * numTable + i, DT_UINT8); // filter_flags
        context->SetOutputDataType(OUPUT_VALUES_IDX * numTable + i, DT_FLOAT);       // values
    }
    OP_LOGD(context->GetNodeName(), "InferDataType4EmbeddingHashTableExport end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EmbeddingHashTableExport)
    .InferShape(InferShape4EmbeddingHashTableExport)
    .InputsDataDependency({INPUT_TABLE_SIZE_IDX, INPUT_EMBEDDING_DIMS_IDX})
    .InferDataType(InferDataType4EmbeddingHashTableExport);
// ----------------EmbeddingHashTableExport InferShape End----------------------

} // namespace ops
