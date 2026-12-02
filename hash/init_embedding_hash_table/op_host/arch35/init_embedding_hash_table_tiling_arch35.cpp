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
 * \file init_embedding_hash_table_tiling_arch35.cpp
 * \brief InitEmbeddingHashTable tiling impl
 */
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "init_embedding_hash_table_tiling_arch35.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "util/shape_util.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
using namespace Ops::Base;

namespace {
// 有符号 int64 乘法溢出保护：溢出返回 false
inline bool CheckedMulInt64(int64_t a, int64_t b, int64_t& out)
{
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > 0 && b > 0 && a > INT64_MAX / b) {
        return false;
    }
    if (a > 0 && b < 0 && b < INT64_MIN / a) {
        return false;
    }
    if (a < 0 && b > 0 && a < INT64_MIN / b) {
        return false;
    }
    if (a < 0 && b < 0 && (a < INT64_MAX / b)) {
        return false;
    }
    out = a * b;
    return true;
}
} // namespace

namespace {
ge::graphStatus ReportTilingFailure(const char* opName, const std::string& reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}

constexpr uint32_t MAX_THREAD = 512;
constexpr uint64_t ADDR_ALING_FACTOR = 8;

constexpr uint32_t INPUT_TABLE_HANDLE_IDX = 0;
constexpr uint32_t OPTIONAL_INPUT_SAMPLED_VALUES_IDX = 1;
constexpr uint32_t REQUIRED_ATTR_BUCKET_SIZE_IDX = 0;
constexpr uint32_t REQUIRED_ATTR_EMBEDDING_DIM_IDX = 1;
constexpr uint32_t ATTR_INITIALIZER_MODE_IDX = 2;
constexpr uint32_t ATTR_CONSTANT_VALUE_IDX = 3;

constexpr uint32_t RANDOM_MODE = 0;
constexpr uint32_t CONSTANT_MODE = 1;

constexpr uint32_t BUCKET_HANDLE_SIZE = 1;
constexpr uint32_t BUCKET_COUNTER_SIZE = 1;
constexpr uint32_t BUCKET_FLAG_SIZE = 1;

constexpr size_t DEFAULT_WORKSPACE_SIZE = 0;
} // namespace

ge::graphStatus Tiling4InitEmbeddingHashTable(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4InitEmbeddingHashTable begins");
    const InitEmbeddingHashTableCompileInfo* compileInfo = context->GetCompileInfo<InitEmbeddingHashTableCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    InitEmbeddingHashTableTilingData tiling;

    auto* sampledValuesTensor = context->GetOptionalInputTensor(OPTIONAL_INPUT_SAMPLED_VALUES_IDX);
    auto sampledValuesDescPtr = context->GetOptionalInputDesc(OPTIONAL_INPUT_SAMPLED_VALUES_IDX);
    if (sampledValuesTensor != nullptr) {
        OP_CHECK_IF((sampledValuesDescPtr != nullptr) && (sampledValuesDescPtr->GetDataType() != ge::DT_FLOAT),
                    OP_LOGE_FOR_INVALID_DTYPE(
                        context->GetNodeName(), "sampled_values",
                        ge::TypeUtils::DataTypeToSerialString(sampledValuesDescPtr->GetDataType()).c_str(), "float32"),
                    return ge::GRAPH_FAILED);
    }

    auto const attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // kernel 读取 table_handle 首元素作为表地址：读取前校验形状已知时至少 1 个元素
    auto* tableHandleShape = context->GetInputShape(INPUT_TABLE_HANDLE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, tableHandleShape);
    const gert::Shape& handleShape = tableHandleShape->GetStorageShape();
    if (!Ops::Base::IsUnknownRank(handleShape) && !Ops::Base::IsUnknownShape(handleShape)) {
        OP_CHECK_IF(handleShape.GetShapeSize() < 1,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context->GetNodeName(), "table_handle",
                                                  std::to_string(handleShape.GetShapeSize()).c_str(),
                                                  "greater than or equal to 1"),
                    return ge::GRAPH_FAILED);
    }

    auto* bucketSize = attrs->GetAttrPointer<int64_t>(REQUIRED_ATTR_BUCKET_SIZE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, bucketSize);
    OP_CHECK_IF(*bucketSize < 0,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "bucket_size",
                                          std::to_string(static_cast<int64_t>(*bucketSize)).c_str(),
                                          "greater than or equal to 0"),
                return ge::GRAPH_FAILED);
    // 上界：桶数与维度均限制在 int32 正范围内，保证后续乘法链不回绕（表总大小仍受设备内存约束）
    OP_CHECK_IF(*bucketSize > static_cast<int64_t>(INT32_MAX),
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "bucket_size",
                                          std::to_string(static_cast<int64_t>(*bucketSize)).c_str(),
                                          "less than or equal to 2^31 - 1"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "InitEmbeddingHashTable bucketSize : %ld", static_cast<int64_t>(*bucketSize));

    auto* embeddingDim = attrs->GetAttrPointer<int64_t>(REQUIRED_ATTR_EMBEDDING_DIM_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, embeddingDim);
    OP_CHECK_IF(*embeddingDim < 0,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "embedding_dim",
                                          std::to_string(static_cast<int64_t>(*embeddingDim)).c_str(),
                                          "greater than or equal to 0"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(*embeddingDim > static_cast<int64_t>(INT32_MAX),
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "embedding_dim",
                                          std::to_string(static_cast<int64_t>(*embeddingDim)).c_str(),
                                          "less than or equal to 2^31 - 1"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "InitEmbeddingHashTable embeddingDim : %ld", static_cast<int64_t>(*embeddingDim));

    auto* initializerMode = attrs->GetAttrPointer<char>(ATTR_INITIALIZER_MODE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, initializerMode);
    int64_t mode{0};
    float constValue{0};
    auto* constantValue = attrs->GetAttrPointer<float>(ATTR_CONSTANT_VALUE_IDX);
    if (strcmp(initializerMode, "random") == 0) {
        mode = RANDOM_MODE;
        auto sampledValuesShapePtr = context->GetOptionalInputShape(OPTIONAL_INPUT_SAMPLED_VALUES_IDX);
        OP_CHECK_IF(sampledValuesShapePtr == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "sampled_values",
                                                             "The shape of sampled_values is required in random mode"),
                    return ge::GRAPH_FAILED);
        auto sampledValuesShape = sampledValuesShapePtr->GetStorageShape();
        int64_t sampledValuesShapeSize = sampledValuesShape.GetShapeSize();
        int64_t expectedSampledNum = 0;
        OP_CHECK_IF(!CheckedMulInt64(*embeddingDim, *bucketSize, expectedSampledNum),
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "bucket_size, embedding_dim",
                                              (std::to_string(*bucketSize) + " * " + std::to_string(*embeddingDim))
                                                  .c_str(),
                                              "a product within the int64 range"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(expectedSampledNum != sampledValuesShapeSize,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(
                        context->GetNodeName(), "sampled_values", std::to_string(sampledValuesShapeSize).c_str(),
                        ("InitEmbeddingHashTable in random mode, sampled_values shape should equal to bucketSize * "
                         "embeddingDim, which is " +
                         std::to_string(expectedSampledNum))
                            .c_str()),
                    return ge::GRAPH_FAILED);
    } else if (strcmp(initializerMode, "constant") == 0) {
        OP_CHECK_NULL_WITH_CONTEXT(context, constantValue);
        mode = CONSTANT_MODE;
        constValue = static_cast<float>(*constantValue);
    } else {
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "initializer_mode", initializerMode, "random or constant");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "InitEmbeddingHashTable mode : %ld", static_cast<int64_t>(mode));
    OP_LOGD(context->GetNodeName(), "InitEmbeddingHashTable constantValue : %f", static_cast<float>(*constantValue));

    int64_t bucketValueSize = static_cast<int64_t>(
        CeilDiv(static_cast<uint64_t>(*embeddingDim) * sizeof(float), ADDR_ALING_FACTOR));
    int64_t bucketLength = BUCKET_HANDLE_SIZE + BUCKET_COUNTER_SIZE + BUCKET_FLAG_SIZE + bucketValueSize;
    OP_LOGD(context->GetNodeName(), "InitEmbeddingHashTable bucketLength : %ld", static_cast<int64_t>(bucketLength));
    int64_t totalBucketUnits = 0;
    OP_CHECK_IF(!CheckedMulInt64(*bucketSize, bucketLength, totalBucketUnits),
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "bucket_size, embedding_dim",
                                          (std::to_string(*bucketSize) + " buckets * " +
                                           std::to_string(bucketLength * static_cast<int64_t>(sizeof(int64_t))) + " bytes")
                                              .c_str(),
                                          "a total table size within the int64 byte range"),
                    return ge::GRAPH_FAILED);

    int64_t threadDim = std::min(static_cast<uint32_t>(compileInfo->maxThread), MAX_THREAD);
    int64_t numBlocks = CeilDiv(static_cast<int64_t>(*bucketSize), threadDim);
    numBlocks = std::min(numBlocks, compileInfo->coreNum);
    // bucket_size 为 0 时仍需合法启动配置（核内无桶可写，空转返回）
    context->SetBlockDim(std::max<int64_t>(1, numBlocks));

    context->SetTilingKey(0);
    tiling.set_bucketSize(static_cast<int64_t>(*bucketSize));
    tiling.set_embeddingDim(static_cast<int64_t>(*embeddingDim));
    tiling.set_initializerMode(static_cast<int64_t>(mode));
    tiling.set_constantValue(static_cast<float>(constValue));
    tiling.set_bucketLength(static_cast<int64_t>(bucketLength));
    tiling.set_useThreadDim(static_cast<int64_t>(threadDim));

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = DEFAULT_WORKSPACE_SIZE;
    OP_LOGD(context->GetNodeName(), "Tiling4InitEmbeddingHashTable ends");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4InitEmbeddingHashTable(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<InitEmbeddingHashTableCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNum <= 0), OP_LOGE(context->GetNodeName(), "The core num is invalid."),
                return ge::GRAPH_FAILED);
    compileInfo->maxThread = GetSimtMaxThreadNum(context);
    OP_CHECK_IF((compileInfo->maxThread <= 0),
                ReportTilingFailure(context->GetNodeName(),
                                    "The thread num is invalid: " + std::to_string(compileInfo->maxThread) +
                                        ", check the platform information."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(InitEmbeddingHashTable)
    .Tiling(Tiling4InitEmbeddingHashTable)
    .TilingParse<InitEmbeddingHashTableCompileInfo>(TilingPrepare4InitEmbeddingHashTable);
} // namespace optiling
