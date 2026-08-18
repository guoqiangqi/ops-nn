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
 * \file npu_alloc_float_status_tiling_arch35.cpp
 * \brief Tiling implementation for NPUAllocFloatStatus (MDE §3.2 / §7.2)
 */

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "util/platform_util.h"
#include <graph/utils/type_utils.h>
#include <string>
#include "../../op_kernel/arch35/npu_alloc_float_status_tiling_data.h"
#include "../../op_kernel/arch35/npu_alloc_float_status_tiling_key.h"

namespace optiling {

// MDE §4.4: DCache 128KB，无静态 UB
constexpr uint32_t DCACHE_SIZE = 128 * 1024;
constexpr uint32_t STATIC_UB_ESTIMATE = 0;

struct NPUAllocFloatStatusCompileInfo {};

// ========== output index constant (SE §6.3 单参数约束: data 输出) ==========
static constexpr int32_t kDataIdx = 0;

// SE §6.3: data 输出 shape 固定 (8,)，即8个float32元素
static constexpr int32_t OUTPUT_ELEMENT_COUNT = 8;

// ========== ValidateDtype (SE §6.3 单参数约束: data dtype=DT_FLOAT) ==========
static ge::graphStatus ValidateDtype(gert::TilingContext* context)
{
    // 算子无输入，仅校验输出 data 的 dtype（SE §6.3: data dtype=DT_FLOAT）
    auto outputDesc = context->GetOutputDesc(kDataIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    auto dataType = outputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "data",
                                                      ge::TypeUtils::DataTypeToSerialString(dataType),
                                                      "The dtype of data must be FLOAT"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ValidateFormat (SE §6.3 单参数约束: data format=FORMAT_ND) ==========
static ge::graphStatus ValidateFormat(gert::TilingContext* context)
{
    // SE §6.3: data format 仅支持 ND
    auto outputDesc = context->GetOutputDesc(kDataIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputDesc);
    auto storageFormat = outputDesc->GetFormat().GetStorageFormat();
    OP_CHECK_IF(storageFormat != ge::FORMAT_ND,
                OP_LOGE_FOR_INVALID_FORMAT(context->GetNodeName(), "data", ge::GetFormatName(storageFormat), "ND"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ValidateShape (SE §6.3 单参数约束: data shape 固定 (8,)) ==========
static ge::graphStatus ValidateShape(gert::TilingContext* context)
{
    // SE §6.3: data shape 固定为 (8,)，维度数必须为 1，dim0 必须等于 8
    auto outputShape = context->GetOutputShape(kDataIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    auto& storageShape = outputShape->GetStorageShape();
    OP_CHECK_IF(storageShape.GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "data",
                                                      ("dimNum=" + std::to_string(storageShape.GetDimNum())).c_str(),
                                                      "The dimNum of data must be 1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(storageShape.GetDim(0) != OUTPUT_ELEMENT_COUNT,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "data",
                                                      ("dim0=" + std::to_string(storageShape.GetDim(0))).c_str(),
                                                      "The dim0 of data must be 8"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ValidateInputs ==========
static ge::graphStatus ValidateInputs(gert::TilingContext* context)
{
    // SE §6.3 单参数约束: dtype
    OP_CHECK_IF(ValidateDtype(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateDtype failed"),
                return ge::GRAPH_FAILED);
    // SE §6.3 单参数约束: format
    OP_CHECK_IF(ValidateFormat(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateFormat failed"),
                return ge::GRAPH_FAILED);
    // SE §6.3 单参数约束: shape
    OP_CHECK_IF(ValidateShape(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateShape failed"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== GetPlatformInfo ==========
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ========== ComputeTiling ==========
static ge::graphStatus ComputeTiling(NPUAllocFloatStatusTilingData* tiling)
{
    // MDE §3.2: 算子输出固定为8个float32，单核处理
    tiling->needCoreNum = 1;
    return ge::GRAPH_SUCCESS;
}

// ========== GetWorkspaceSize ==========
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    // MDE §1.2: 仅系统 workspace，无用户 workspace
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

// ========== GetTilingKey ==========
static uint64_t GetTilingKey()
{
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(NPU_ALLOC_FLOAT_STATUS_SCH_MODE_ALLOC));
}

// ========== DumpTilingData (DFX) ==========
static void DumpTilingData(gert::TilingContext* context, const NPUAllocFloatStatusTilingData* tiling)
{
    OP_LOGD(context, "NPUAllocFloatStatusTilingData: needCoreNum=%d", tiling->needCoreNum);
}

// ========== TilingFunc ==========
static ge::graphStatus NPUAllocFloatStatusTilingFunc(gert::TilingContext* context)
{
    // 1. validate inputs (SE §6.3 参数约束)
    OP_CHECK_IF(ValidateInputs(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ValidateInputs failed"),
                return ge::GRAPH_FAILED);

    // 2. get platform info
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 3. compute tiling
    NPUAllocFloatStatusTilingData* tiling = context->GetTilingData<NPUAllocFloatStatusTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(NPUAllocFloatStatusTilingData), 0, sizeof(NPUAllocFloatStatusTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ComputeTiling(tiling) != ge::GRAPH_SUCCESS, OP_LOGE(context, "ComputeTiling error"),
                return ge::GRAPH_FAILED);

    DumpTilingData(context, tiling);

    // 4. get workspace size
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 5. set block dim and local memory (MDE §4.4)
    context->SetBlockDim(tiling->needCoreNum);
    OP_CHECK_IF((ubSize <= DCACHE_SIZE + STATIC_UB_ESTIMATE),
                OP_LOGE(context, "ubSize %lu <= DCACHE_SIZE + STATIC_UB_ESTIMATE", ubSize), return ge::GRAPH_FAILED);
    auto res = context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE));
    OP_CHECK_IF((res != ge::GRAPH_SUCCESS), OP_LOGE(context, "SetLocalMemorySize failed, ubSize=%lu", ubSize),
                return ge::GRAPH_FAILED);

    // 6. set tiling key
    context->SetTilingKey(GetTilingKey());
    return ge::GRAPH_SUCCESS;
}

// ========== TilingParse ==========
static ge::graphStatus TilingParseForNPUAllocFloatStatus([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// ========== Registration ==========
IMPL_OP_OPTILING(NPUAllocFloatStatus)
    .Tiling(NPUAllocFloatStatusTilingFunc)
    .TilingParse<NPUAllocFloatStatusCompileInfo>(TilingParseForNPUAllocFloatStatus);

} // namespace optiling
