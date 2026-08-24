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
 *      512) — 512-element aligned so each active core owns a contiguous,
 *      DMA-aligned GM slice; coreNum is fetched dynamically from the platform
 *      (GetCoreNumAiv), never hard-coded.
 *   2. UB split next: ubFactor = 256B(=64 fp32 elem)-aligned tile count, capped
 *      by a per-tile target and by blockFactor. fp16/bf16 co-reside fp32 cast
 *      buffers, so their per-element footprint differs from fp32.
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

using namespace ge;

namespace optiling {

constexpr size_t SYS_WORKSPACE = 16777216; // 16MB system workspace
constexpr int64_t BLOCK_ALIGN_ELEM = 512;  // multi-core block factor alignment (elements)
constexpr int64_t UB_ALIGN_ELEM = 64;      // UB tile alignment: 256B / sizeof(fp32)
// Per-tile element target (elements). Kept intentionally SMALL: this kernel is
// double-buffered (queue depth 2), so many small tiles let CopyIn(tile n+1)
// overlap Compute(tile n) — the MTE2/VEC cross-tile overlap that keeps the vector
// pipeline fed. Enlarging this (measured at 8192) fills UB to ~100%, collapses the
// double-buffering headroom, serialises MTE↔VEC and regressed fp32 large shapes
// ~2.2x while overflowing UB for fp16/bf16. So the per-tile overhead is instead
// attacked inside the kernel (fusing the two double-float Power calls), not by
// growing the tile. Do not raise this without re-checking UB_BUFFER_COUNT_HALF.
constexpr int64_t TILE_ELEM_NUM_TARGET = 1024;
constexpr int64_t SIZE_FP32 = 4;
// Per-element UB footprint in 4-byte (fp32) units. See apply_ftrl_regbase.h.
// The fused-Power rewrite replaces the 5 old fp32 scratch buffers (anp/ap/t0/t1/
// mask) with 2 double-width buffers (powSrc/powDst, each 2*ubFactor floats), i.e.
// 4 units of per-element footprint — one unit LESS than before.
//   fp32 : 4 IN q x2 + 3 OUT q x2 + (powSrc 2 + powDst 2)           = 18
//   half : (4 IN + 3 OUT) x2 half-queues (7u) + 4 cast + (2+2) pow  = 15
constexpr int64_t UB_BUFFER_COUNT_FP32 = 18;
constexpr int64_t UB_BUFFER_COUNT_HALF = 15;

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
ge::graphStatus ApplyFtrlRegbaseTiling::GetPlatformInfo(uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = tilingContext_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(tilingContext_, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(tilingContext_, "ubSize is 0"), return ge::GRAPH_FAILED);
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
                                                              int64_t& blockFactor, int64_t& usedCoreNum)
{
    blockFactor = CeilAlignI64(CeilDivI64(totalElements, coreNum), BLOCK_ALIGN_ELEM);
    OP_CHECK_IF(blockFactor <= 0, OP_LOGE(tilingContext_, "invalid blockFactor=%ld", blockFactor),
                return ge::GRAPH_FAILED);
    usedCoreNum = CeilDivI64(totalElements, blockFactor);
    OP_CHECK_IF(usedCoreNum <= 0, OP_LOGE(tilingContext_, "invalid usedCoreNum=%ld", usedCoreNum),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyFtrlRegbaseTiling::ComputeUbSplit(uint64_t ubSize, ge::DataType dataType, int64_t blockFactor,
                                                       int64_t& ubFactor)
{
    int64_t ubBufCount = (dataType == ge::DT_FLOAT) ? UB_BUFFER_COUNT_FP32 : UB_BUFFER_COUNT_HALF;
    int64_t ubCapacityElem = FloorAlignI64(static_cast<int64_t>(ubSize) / SIZE_FP32 / ubBufCount, UB_ALIGN_ELEM);
    OP_CHECK_IF(ubCapacityElem <= 0, OP_LOGE(tilingContext_, "UB too small: ubCapacityElem=%ld", ubCapacityElem),
                return ge::GRAPH_FAILED);

    ubFactor = (TILE_ELEM_NUM_TARGET < ubCapacityElem) ? TILE_ELEM_NUM_TARGET : ubCapacityElem;

    // Never allocate more per-core UB than a core will ever process.
    if (ubFactor > blockFactor) {
        ubFactor = FloorAlignI64(blockFactor, UB_ALIGN_ELEM);
        if (ubFactor <= 0) {
            ubFactor = UB_ALIGN_ELEM;
        }
    }
    return ge::GRAPH_SUCCESS;
}

void ApplyFtrlRegbaseTiling::SetTilingKey(ge::DataType dataType)
{
    uint32_t dTypeVar = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(tilingContext_, dTypeVar);
}

ge::graphStatus ApplyFtrlRegbaseTiling::FillTiling(int64_t totalElements, ge::DataType dataType, uint64_t ubSize,
                                                   int64_t coreNum, ApplyFtrlTilingData* tiling)
{
    int64_t blockFactor = 0;
    int64_t usedCoreNum = 0;
    OP_CHECK_IF(ComputeMultiCoreSplit(totalElements, coreNum, blockFactor, usedCoreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "ComputeMultiCoreSplit error"), return ge::GRAPH_FAILED);

    int64_t ubFactor = 0;
    OP_CHECK_IF(ComputeUbSplit(ubSize, dataType, blockFactor, ubFactor) != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "ComputeUbSplit error"), return ge::GRAPH_FAILED);

    tiling->totalElements = totalElements;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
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
    OP_CHECK_IF(GetPlatformInfo(ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext_, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);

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
        tilingContext_->SetBlockDim(1);
        SetTilingKey(dataType);
        return ge::GRAPH_SUCCESS;
    }

    return FillTiling(totalElements, dataType, ubSize, coreNum, tiling);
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
