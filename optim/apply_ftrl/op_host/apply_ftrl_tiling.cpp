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
 * \brief ApplyFtrl host tiling (arch35 / Ascend950) — RegBase rewrite.
 *
 * Tiling strategy (承接 DESIGN §3 / hard-constraint 3):
 *   1. Multi-core split first: blockFactor = CeilAlign(CeilDiv(total, coreNum),
 *      blockAlignElem) so each active core owns a contiguous, DMA-aligned GM slice.
 *      blockAlignElem is derived from the vector-register width (GetVecRegLen), NOT
 *      a literal; coreNum is fetched dynamically (GetCoreNumAiv). Both come from the
 *      platform, never hard-coded.
 *   2. UB split next: ubFactor = register-aligned tile count (ubAlignElem =
 *      GetVecRegLen()/sizeof(fp32)), derived DYNAMICALLY from the real UB size
 *      (GetCoreMemSize). The per-element footprint is built from
 *      the actual buffer layout PLUS the fused-Power temporary space, whose size
 *      is obtained from the documented Power tiling API
 *      (AscendC::GetPowerTmpBufferFactorSize, adv_api/math/power_tiling.h) rather
 *      than a hand-tuned magic constant. fp16/bf16 co-reside fp32 cast buffers,
 *      so their per-element footprint differs from fp32.
 *
 * TilingKey: single datatype dimension (D_T_VAR) via ASCENDC_TPL_SEL_PARAM.
 * Workspace: 16MB system workspace. Empty tensor (N=0) -> single idle core.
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

constexpr size_t SYS_WORKSPACE = 16777216; // 16MB system workspace

// Alignment granularities are NOT hard-coded: the base (register-aligned) tile
// granularity ubAlignElem is derived at runtime from the platform vector-register
// width (PlatformAscendC::GetVecRegLen, in bytes) divided by sizeof(fp32), and the
// multi-core block granularity is that base scaled by the tiling-policy multiple
// below. BLOCK_ALIGN_VL_MULTIPLE is a SPLIT POLICY (each active core owns at least
// this many register-lengths for a contiguous, cache-friendly GM slice), not a
// hardware size — so it stays an explicit named constant rather than a magic 512.
constexpr int64_t BLOCK_ALIGN_VL_MULTIPLE = 8;

// -----------------------------------------------------------------------------
// Per-element UB footprint, derived STRUCTURALLY from the kernel buffer layout
// (apply_ftrl_regbase.h InitUbBuffers), NOT a hand-tuned tile constant.
//
// Explicit per-element buffers (bytes, scale linearly with ubFactor):
//   - 7 double-buffered queues (4 IN + 3 OUT), depth 2, each sizeof(T)
//   - fp16/bf16 only: 4 fp32 up-cast scratch buffers (var/accum/linear/grad)
//   - powSrc + powDst : each spans 2*ubFactor floats (the fused [a|b] layout),
//                       i.e. 2 floats per element each -> 16 bytes/element total
// The fused-Power temporary space is added on top, sized via the documented
// Power tiling API (GetPowerTmpBufferFactorSize) — see ComputeUbSplit.
constexpr int64_t QUEUE_COUNT = 7;                // 4 IN + 3 OUT
constexpr int64_t DOUBLE_BUFFER_DEPTH = 2;        // queue depth
constexpr int64_t HALF_CAST_BUF_COUNT = 4;        // var/accum/linear/grad fp32 up-cast (half path only)
constexpr int64_t POW_SRCDST_FLOATS_PER_ELEM = 4; // powSrc(2) + powDst(2) fp32 per element
constexpr int64_t POW_SPAN_FACTOR = 2;            // Power runs over the fused 2*ubFactor span
// Fixed (per-core, NOT per-element) UB scratch, subtracted once from UB size:
//   scalarBatchBuf_ = 4 aligned 32B slots = 128B (all dtypes)
//   bf16 extra      = scalarBatchF32Buf_(256B) + bf16ConstBuf_(32B) = 288B
constexpr int64_t SCALAR_BATCH_FIXED_BYTES = 128;
constexpr int64_t BF16_EXTRA_FIXED_BYTES = 288;

constexpr int32_t SCALAR_INPUT_LR_INDEX = 4;
constexpr int32_t INPUT_NUM = 8;
const static std::map<int32_t, std::string> TENSOR_INDEX_LIST = {{1, "accum"}, {2, "linear"}, {3, "grad"}};
const static std::map<int32_t, std::string> SCALAR_INDEX_LIST = {{4, "lr"}, {5, "l1"}, {6, "l2"}, {7, "lr_power"}};

static inline int64_t CeilDivI64(int64_t a, int64_t b) { return (b == 0) ? 0 : (a + b - 1) / b; }
static inline int64_t CeilAlignI64(int64_t a, int64_t align) { return (align == 0) ? a : CeilDivI64(a, align) * align; }
static inline int64_t FloorAlignI64(int64_t a, int64_t align) { return (align == 0) ? a : (a / align) * align; }

// -----------------------------------------------------------------------------
// Shape / dtype validation (semantics preserved from the atvoss version).
// -----------------------------------------------------------------------------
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

// -----------------------------------------------------------------------------
// Platform / shape acquisition.
// -----------------------------------------------------------------------------
ge::graphStatus ApplyFtrlRegbaseTiling::GetPlatformInfo(uint64_t& ubSize, int64_t& coreNum, uint32_t& vecRegBytes)
{
    fe::PlatFormInfos* platformInfoPtr = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(tilingContext_, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(tilingContext_, "ubSize is 0"), return ge::GRAPH_FAILED);
    // Vector-register width (bytes) — the hardware source of every UB/block tile
    // alignment granularity (see ComputeMultiCoreSplit / ComputeUbSplit). Must be a
    // whole number of fp32 elements so the derived element granularity is exact.
    vecRegBytes = ascendcPlatform.GetVecRegLen();
    OP_CHECK_IF(vecRegBytes == 0 || (vecRegBytes % sizeof(float)) != 0,
                OP_LOGE(tilingContext_, "invalid vector register length: %u", vecRegBytes), return ge::GRAPH_FAILED);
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

// -----------------------------------------------------------------------------
// Split: multi-core first (512-element aligned), then UB (256B aligned).
// -----------------------------------------------------------------------------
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

    // Query the Power temporary-space requirement from the documented tiling API
    // (adv_api/math/power_tiling.h). base is a Tensor, exponent is a scalar, float.
    //   maxTmpBuffer = maxLiveNodeCount * inputSize * typeSize + extraBuffer
    uint32_t powMaxLiveNode = 0;
    uint32_t powExtraBuffer = 0;
    AscendC::GetPowerTmpBufferFactorSize(/*baseIsTensor=*/true, /*expIsTensor=*/false, /*typeIsInt=*/false,
                                         /*typeSize=*/static_cast<uint32_t>(sizeof(float)), powMaxLiveNode,
                                         powExtraBuffer);

    // Per-element footprint (bytes), scaling linearly with ubFactor:
    //   queues + (half cast) + powSrc/powDst(fp32) + Power tmp(fp32, over 2*ubFactor span)
    int64_t bytesPerElem = QUEUE_COUNT * DOUBLE_BUFFER_DEPTH * typeSize;
    if (!isFp32) {
        bytesPerElem += HALF_CAST_BUF_COUNT * fp32Size;
    }
    bytesPerElem += POW_SRCDST_FLOATS_PER_ELEM * fp32Size;
    bytesPerElem += static_cast<int64_t>(powMaxLiveNode) * POW_SPAN_FACTOR * fp32Size;

    // Fixed (per-core) scratch, subtracted once: scalar batch buffers + Power extra.
    int64_t fixedBytes = SCALAR_BATCH_FIXED_BYTES + (isBf16 ? BF16_EXTRA_FIXED_BYTES : 0) +
                         static_cast<int64_t>(powExtraBuffer);

    OP_CHECK_IF(static_cast<int64_t>(ubSize) <= fixedBytes,
                OP_LOGE(tilingContext_, "UB too small: ubSize=%lu <= fixedBytes=%ld", ubSize, fixedBytes),
                return ge::GRAPH_FAILED);

    // Dynamic tile: fill the UB left after the fixed scratch, aligned down to the
    // register-derived granularity (ubAlignElem = vecRegBytes / sizeof(fp32)).
    int64_t ubCapacityElem = FloorAlignI64((static_cast<int64_t>(ubSize) - fixedBytes) / bytesPerElem, ubAlignElem);
    OP_CHECK_IF(ubCapacityElem <= 0, OP_LOGE(tilingContext_, "UB too small: ubCapacityElem=%ld", ubCapacityElem),
                return ge::GRAPH_FAILED);

    ubFactor = ubCapacityElem;

    // Never allocate more per-core UB than a core will ever process.
    if (ubFactor > blockFactor) {
        ubFactor = FloorAlignI64(blockFactor, ubAlignElem);
        if (ubFactor <= 0) {
            ubFactor = ubAlignElem;
        }
    }

    // Reserve the Power sharedTmpBuffer for the full fused span (2*ubFactor) so the
    // Power runs in a single (non-chunked, peak-performance) pass. Sized exactly per
    // the API formula; the kernel InitBuffers this many bytes.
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
    // Alignment granularities derived from the fetched vector-register width:
    //   ubAlignElem    = vecRegBytes / sizeof(fp32)   (register-aligned UB tile)
    //   blockAlignElem = ubAlignElem * split-policy multiple (contiguous core slice)
    // Both are whole numbers of 32B blocks for every supported dtype, so GM offsets
    // stay DMA-aligned. No 64 / 512 / 256B literals.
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

// -----------------------------------------------------------------------------
// RunTiling entry.
// -----------------------------------------------------------------------------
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
    OP_CHECK_IF(GetPlatformInfo(ubSize, coreNum, vecRegBytes) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    int64_t totalElements = 0;
    ge::DataType dataType = ge::DT_FLOAT;
    OP_CHECK_IF(GetShapeInfo(totalElements, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "GetShapeInfo error"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    currentWorkspace[0] = SYS_WORKSPACE;

    ApplyFtrlTilingData* tiling = tilingContext_->GetTilingData<ApplyFtrlTilingData>();
    OP_CHECK_IF((tiling == nullptr), OP_LOGE(tilingContext_, "Get ApplyFtrlTilingData from GE context failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(memset_s(tiling, sizeof(ApplyFtrlTilingData), 0, sizeof(ApplyFtrlTilingData)) != EOK,
                OP_LOGE(tilingContext_, "set tiling data error"), return ge::GRAPH_FAILED);

    // Empty tensor (N=0): single idle core, kernel Process() short-circuits.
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
