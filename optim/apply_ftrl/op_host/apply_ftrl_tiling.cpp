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
 * \file apply_ftrl_tiling.cpp
 * \brief
 */
#include "apply_ftrl_tiling.h"

#include <graph/utils/type_utils.h>

#include "error_util.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "adv_api/math/power_tiling.h" // AscendC::GetPowerTmpBufferFactorSize

using namespace ge;

namespace optiling {
constexpr int64_t BLOCK_ALIGN_VL_MULTIPLE = 8;
constexpr int64_t QUEUE_COUNT = 7;                // 4 IN + 3 OUT
constexpr int64_t DOUBLE_BUFFER_DEPTH = 2;        // queue depth
constexpr int64_t POW_SRCDST_FLOATS_PER_ELEM = 4; // powSrc(2) + powDst(2) fp32 per element
constexpr int64_t POW_SPAN_FACTOR = 2;            // Power runs over the fused 2*ubFactor span
constexpr int64_t SCALAR_BATCH_FIXED_BYTES = 128;
constexpr int64_t BF16_EXTRA_FIXED_BYTES = 288;

constexpr int32_t SCALAR_INPUT_LR_INDEX = 4;
constexpr int32_t INPUT_NUM = 8;
const static std::map<int32_t, std::string> TENSOR_INDEX_LIST = {{1, "accum"}, {2, "linear"}, {3, "grad"}};
const static std::map<int32_t, std::string> SCALAR_INDEX_LIST = {{4, "lr"}, {5, "l1"}, {6, "l2"}, {7, "lr_power"}};

static inline int64_t CeilDivI64(int64_t a, int64_t b) { return (b == 0) ? 0 : (a + b - 1) / b; }
static inline int64_t CeilAlignI64(int64_t a, int64_t align) { return (align == 0) ? a : CeilDivI64(a, align) * align; }
static inline int64_t FloorAlignI64(int64_t a, int64_t align) { return (align == 0) ? a : (a / align) * align; }

ge::graphStatus ApplyFtrlRegbaseTiling::CheckScalarShape(int32_t inputIdx)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    std::string paramName = SCALAR_INDEX_LIST.at(inputIdx);
    OP_CHECK_IF((!storageShape.IsScalar() && storageShape.GetShapeSize() != 1),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(tilingContext_->GetNodeName(), paramName.c_str(),
                                                      Ops::Base::ToString(storageShape).c_str(),
                                                      "The param must be a scalar(0D) or have shape size 1"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::CheckSameShape(int32_t inputIdx, const gert::Shape& input0Shape)
{
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::CheckSameDtype(int32_t inputIdx, const ge::DataType& input0Dtype)
{
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::CheckShapeAndType()
{
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputVarDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputVarDesc);
    auto inputDtype = inputVarDesc->GetDataType();
    // check scalar inputs (lr / l1 / l2 / lr_power)
    for (const auto& pair : SCALAR_INDEX_LIST) {
        OP_CHECK_IF(
            CheckScalarShape(pair.first) != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_SHAPEDIM(
                tilingContext_->GetNodeName(), pair.second.c_str(),
                std::to_string(tilingContext_->GetInputShape(pair.first)->GetStorageShape().GetDimNum()).c_str(), "0D"),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (std::string("var and ") + pair.second).c_str(),
                        (ge::TypeUtils::DataTypeToSerialString(inputDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(tilingContext_->GetInputDesc(pair.first)->GetDataType()))
                            .c_str(),
                        (std::string("The dtypes of input ") + pair.second + " and var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
    }
    // check tensor inputs (accum / linear / grad)
    for (const auto& pair : TENSOR_INDEX_LIST) {
        OP_CHECK_IF(CheckSameShape(pair.first, inputStorageShape) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (std::string("var and ") + pair.second).c_str(),
                        (Ops::Base::ToString(inputStorageShape) + " and " +
                         Ops::Base::ToString(tilingContext_->GetInputShape(pair.first)->GetStorageShape()))
                            .c_str(),
                        (std::string("The shapes of input ") + pair.second + " and var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                        tilingContext_->GetNodeName(), (std::string("var and ") + pair.second).c_str(),
                        (ge::TypeUtils::DataTypeToSerialString(inputDtype) + " and " +
                         ge::TypeUtils::DataTypeToSerialString(tilingContext_->GetInputDesc(pair.first)->GetDataType()))
                            .c_str(),
                        (std::string("The dtypes of input ") + pair.second + " and var must be the same").c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::GetPlatformInfo(uint64_t& ubSize, int64_t& coreNum, uint32_t& vecRegBytes,
                                                         uint64_t& sysWorkspaceSize)
{
    fe::PlatFormInfos* platformInfoPtr = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(tilingContext_, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(tilingContext_, "ubSize is 0"), return ge::GRAPH_FAILED);
    vecRegBytes = ascendcPlatform.GetVecRegLen();
    OP_CHECK_IF(vecRegBytes == 0 || (vecRegBytes % sizeof(float)) != 0,
                OP_LOGE(tilingContext_, "invalid vector register length: %u", vecRegBytes), return ge::GRAPH_FAILED);
    sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::GetShapeInfo(int64_t& totalElements, ge::DataType& dataType)
{
    auto inputVar = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputVar);
    auto varShape = inputVar->GetStorageShape();
    totalElements = varShape.GetShapeSize();

    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16 && dataType != ge::DT_BF16,
                OP_LOGE(tilingContext_, "ApplyFtrl: only float32 / float16 / bfloat16 are supported, got %d",
                        static_cast<int>(dataType)),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::ComputeMultiCoreSplit(int64_t totalElements, int64_t coreNum,
                                                              int64_t blockAlignElem, int64_t& blockFactor,
                                                              int64_t& usedCoreNum)
{
    blockFactor = CeilAlignI64(CeilDivI64(totalElements, coreNum), blockAlignElem);
    OP_CHECK_IF(blockFactor <= 0, OP_LOGE(tilingContext_, "invalid blockFactor=%ld", blockFactor),
                return ge::GRAPH_FAILED);
    usedCoreNum = CeilDivI64(totalElements, blockFactor);
    OP_CHECK_IF(usedCoreNum <= 0, OP_LOGE(tilingContext_, "invalid usedCoreNum=%ld", usedCoreNum),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::ComputeUbSplit(uint64_t ubSize, ge::DataType dataType, int64_t blockFactor,
                                                       int64_t ubAlignElem, int64_t& ubFactor, int64_t& powTmpBytes)
{
    const bool isFp32 = (dataType == ge::DT_FLOAT);
    const bool isBf16 = (dataType == ge::DT_BF16);
    const int64_t fp32Size = static_cast<int64_t>(sizeof(float));
    const int64_t typeSize = isFp32 ? fp32Size : 2; // fp16/bf16 = 2 bytes

    uint32_t powMaxLiveNode = 0;
    uint32_t powExtraBuffer = 0;
    AscendC::GetPowerTmpBufferFactorSize(/*baseIsTensor=*/true, /*expIsTensor=*/false, /*typeIsInt=*/false,
                                         /*typeSize=*/static_cast<uint32_t>(sizeof(float)), powMaxLiveNode,
                                         powExtraBuffer);

    // Per-element footprint (bytes), scaling linearly with ubFactor.
    // The T<->fp32 Cast is fused into VF load/store, so no fp32 up-cast buffers.
    //
    // UB layout (per core, ubFactor = number of real elements per tile):
    //
    //   [varInQue_]     2 * ubFactor * sizeof(T)   ─┐
    //   [accumInQue_]   2 * ubFactor * sizeof(T)    │  7 queues, depth 2 (double-buffer)
    //   [linearInQue_]  2 * ubFactor * sizeof(T)    │  → 7 * 2 * sizeof(T) per element
    //   [gradInQue_]    2 * ubFactor * sizeof(T)    │
    //   [varOutQue_]    2 * ubFactor * sizeof(T)    │
    //   [accumOutQue_]  2 * ubFactor * sizeof(T)    │
    //   [linearOutQue_] 2 * ubFactor * sizeof(T)   ─┘
    //   [powSrcBuf_]    2 * ubFactor * sizeof(float)  [accum_new | accum]
    //   [powDstBuf_]    2 * ubFactor * sizeof(float)  [anp | ap]
    //                  → 2 + 2 = 4 floats per element = 4 * sizeof(float) per element
    //   [powTmpBuf_]    powMaxLiveNode * 2*ubFactor * sizeof(float) + powExtraBuffer
    //                  → scales with ubFactor (per-element: powMaxLiveNode * 2 * sizeof(float))
    //
    //   bytesPerElem = 7*2*sizeof(T)  +  4*sizeof(float)  +  powMaxLiveNode*2*sizeof(float)
    //                  ^^^^^^^^^^^^^^^    ^^^^^^^^^^^^^^^^     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
    //                  queues             powSrc+powDst       Power tmp (over 2*ubFactor span)
    //
    int64_t bytesPerElem = QUEUE_COUNT * DOUBLE_BUFFER_DEPTH * typeSize;
    bytesPerElem += POW_SRCDST_FLOATS_PER_ELEM * fp32Size;
    bytesPerElem += static_cast<int64_t>(powMaxLiveNode) * POW_SPAN_FACTOR * fp32Size;

    int64_t fixedBytes = SCALAR_BATCH_FIXED_BYTES + (isBf16 ? BF16_EXTRA_FIXED_BYTES : 0) +
                         static_cast<int64_t>(powExtraBuffer);

    OP_CHECK_IF(static_cast<int64_t>(ubSize) <= fixedBytes,
                OP_LOGE(tilingContext_, "UB too small: ubSize=%lu <= fixedBytes=%ld", ubSize, fixedBytes),
                return ge::GRAPH_FAILED);

    int64_t ubCapacityElem = FloorAlignI64((static_cast<int64_t>(ubSize) - fixedBytes) / bytesPerElem, ubAlignElem);
    OP_CHECK_IF(ubCapacityElem <= 0, OP_LOGE(tilingContext_, "UB too small: ubCapacityElem=%ld", ubCapacityElem),
                return ge::GRAPH_FAILED);

    ubFactor = ubCapacityElem;

    if (ubFactor > blockFactor) {
        ubFactor = FloorAlignI64(blockFactor, ubAlignElem);
        if (ubFactor <= 0) {
            ubFactor = ubAlignElem;
        }
    }

    powTmpBytes = static_cast<int64_t>(powMaxLiveNode) * (POW_SPAN_FACTOR * ubFactor) * fp32Size +
                  static_cast<int64_t>(powExtraBuffer);
    return ge::GRAPH_SUCCESS;
}

void ApplyFtrlRegbaseTiling::SetTilingKey(ge::DataType dataType)
{
    uint32_t dTypeVar = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(tilingContext_, dTypeVar);
}

ge::graphStatus ApplyFtrlRegbaseTiling::FillTiling(int64_t totalElements, ge::DataType dataType, uint64_t ubSize,
                                                   int64_t coreNum, uint32_t vecRegBytes, ApplyFtrlTilingData* tiling)
{
    const int64_t ubAlignElem = static_cast<int64_t>(vecRegBytes) / static_cast<int64_t>(sizeof(float));
    const int64_t blockAlignElem = ubAlignElem * BLOCK_ALIGN_VL_MULTIPLE;

    int64_t blockFactor = 0;
    int64_t usedCoreNum = 0;
    OP_CHECK_IF(
        ComputeMultiCoreSplit(totalElements, coreNum, blockAlignElem, blockFactor, usedCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(tilingContext_, "ComputeMultiCoreSplit error"), return ge::GRAPH_FAILED);

    int64_t ubFactor = 0;
    int64_t powTmpBytes = 0;
    OP_CHECK_IF(ComputeUbSplit(ubSize, dataType, blockFactor, ubAlignElem, ubFactor, powTmpBytes) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "ComputeUbSplit error"), return ge::GRAPH_FAILED);

    tiling->totalElements = totalElements;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->powTmpBytes = powTmpBytes;
    tilingContext_->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    SetTilingKey(dataType);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::RunTiling()
{
    if (tilingContext_ == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_, "Shape and dtype check failed."),
                return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    uint32_t vecRegBytes = 0;
    uint64_t sysWorkspaceSize = 0;
    OP_CHECK_IF(GetPlatformInfo(ubSize, coreNum, vecRegBytes, sysWorkspaceSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalElements = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(GetShapeInfo(totalElements, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "GetShapeInfo error"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;

    ApplyFtrlTilingData* tiling = tilingContext_->GetTilingData<ApplyFtrlTilingData>();
    OP_CHECK_IF((tiling == nullptr), OP_LOGE(tilingContext_, "Get ApplyFtrlTilingData from GE context failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(memset_s(tiling, sizeof(ApplyFtrlTilingData), 0, sizeof(ApplyFtrlTilingData)) != EOK,
                OP_LOGE(tilingContext_, "set tiling data error"), return ge::GRAPH_FAILED);

    if (totalElements == 0) {
        tiling->totalElements = 0;
        tiling->blockFactor = 0;
        tiling->ubFactor = 0;
        tiling->powTmpBytes = 0;
        tilingContext_->SetBlockDim(1);
        SetTilingKey(dataType);
        return ge::GRAPH_SUCCESS;
    }

    return FillTiling(totalElements, dataType, ubSize, coreNum, vecRegBytes, tiling);
}

ge::graphStatus Tiling4ApplyFtrl(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4ApplyFtrl running begin");
    ApplyFtrlRegbaseTiling tiling(context);
    return tiling.RunTiling();
}

ge::graphStatus TilingPrepareForApplyFtrl(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForApplyFtrl running begin");
    return ge::GRAPH_SUCCESS;
}

struct ApplyFtrlCompileInfo {};

IMPL_OP_OPTILING(ApplyFtrl).Tiling(Tiling4ApplyFtrl).TilingParse<ApplyFtrlCompileInfo>(TilingPrepareForApplyFtrl);

} // namespace optiling
