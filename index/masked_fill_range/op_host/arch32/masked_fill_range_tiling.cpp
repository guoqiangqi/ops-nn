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
 * \file masked_fill_range_tiling.cpp
 * \brief
 */

#include "masked_fill_range_tiling.h"

#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
constexpr size_t SYS_WORK_SPACE_SIZE = 16 * 1024 * 1024;

struct TilingDataStructMaskedFillRange {
    uint32_t coreNum = 0;
    uint64_t batchSize = 0;
    uint64_t dimSize = 0;
    uint64_t numRanges = 0;
    uint64_t totalElements = 0;
    uint64_t dtypeSize = 0;
    uint64_t frontCoreNum = 0;
    uint64_t frontCoreBatch = 0;
    uint64_t tailCoreBatch = 0;
    uint64_t ubSize = 0;
};

class MaskedFillRangeTilingOp {
public:
    explicit MaskedFillRangeTilingOp(gert::TilingContext* context_) : context(context_) {};
    void Init();
private:
    void GetPlatformInfo();
    void ComputeShapeInfo();
    void ComputeCoreSplit();
    void SetKernelTiling();
    void TilingDataPrint() const;
    gert::TilingContext* context = nullptr;
    TilingDataStructMaskedFillRange tilingData;
};

void MaskedFillRangeTilingOp::TilingDataPrint() const
{
    OP_LOGD(context->GetNodeName(), "coreNum: %u.", tilingData.coreNum);
    OP_LOGD(context->GetNodeName(), "batchSize: %lu.", tilingData.batchSize);
    OP_LOGD(context->GetNodeName(), "dimSize: %lu.", tilingData.dimSize);
    OP_LOGD(context->GetNodeName(), "numRanges: %lu.", tilingData.numRanges);
    OP_LOGD(context->GetNodeName(), "totalElements: %lu.", tilingData.totalElements);
    OP_LOGD(context->GetNodeName(), "dtypeSize: %lu.", tilingData.dtypeSize);
    OP_LOGD(context->GetNodeName(), "frontCoreNum: %lu.", tilingData.frontCoreNum);
    OP_LOGD(context->GetNodeName(), "frontCoreBatch: %lu.", tilingData.frontCoreBatch);
    OP_LOGD(context->GetNodeName(), "tailCoreBatch: %lu.", tilingData.tailCoreBatch);
    OP_LOGD(context->GetNodeName(), "ubSize: %lu.", tilingData.ubSize);
}

void MaskedFillRangeTilingOp::GetPlatformInfo()
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    tilingData.coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    tilingData.ubSize = ubSizePlatForm;
}

void MaskedFillRangeTilingOp::ComputeShapeInfo()
{
    const gert::StorageShape* xShape = context->GetInputShape(0);
    int64_t xDims = xShape->GetStorageShape().GetDimNum();

    auto attrs = context->GetAttrs();
    int64_t axis = -1;
    auto axisPtr = attrs->GetAttrPointer<int64_t>(0);
    if (axisPtr != nullptr) {
        axis = *axisPtr;
    }
    axis = axis >= 0 ? axis : axis + xDims;
    OP_LOGD(context->GetNodeName(), "normalized axis: %ld", static_cast<long>(axis));

    // Normalize tensor layout:
    //   batchSize = product of dims before axis
    //   dimSize   = size of the axis dim * product of dims after axis
    // This treats the last-dim fill case: [batchSize, dimSize] where the fill range
    // applies to the inner dim. For axis=-1 (the primary supported case), tail dims product is 1.
    tilingData.batchSize = 1;
    for (int64_t i = 0; i < axis; i++) {
        tilingData.batchSize *= xShape->GetStorageShape().GetDim(i);
    }
    uint64_t axisDim = xShape->GetStorageShape().GetDim(axis);
    uint64_t tailSize = 1;
    for (int64_t i = axis + 1; i < xDims; i++) {
        tailSize *= xShape->GetStorageShape().GetDim(i);
    }
    tilingData.dimSize = axisDim * tailSize;

    tilingData.totalElements = tilingData.batchSize * tilingData.dimSize;

    // Get numRanges from start tensor shape (start shape is (num, N))
    const gert::StorageShape* startShape = context->GetInputShape(1);
    tilingData.numRanges = startShape->GetStorageShape().GetDim(0);

    // Get dtype size
    auto dtype = context->GetInputDesc(0)->GetDataType();
    switch (dtype) {
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            tilingData.dtypeSize = 4;
            break;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            tilingData.dtypeSize = 2;
            break;
        case ge::DT_INT8:
            tilingData.dtypeSize = 1;
            break;
        default:
            tilingData.dtypeSize = 4;
            break;
    }
}

void MaskedFillRangeTilingOp::ComputeCoreSplit()
{
    uint64_t N = tilingData.batchSize;
    uint32_t coreNum = tilingData.coreNum;

    if (N == 0) {
        tilingData.frontCoreNum = 0;
        tilingData.frontCoreBatch = 0;
        tilingData.tailCoreBatch = 0;
        return;
    }

    tilingData.tailCoreBatch = N / coreNum;
    if (tilingData.tailCoreBatch == 0) {
        tilingData.frontCoreNum = N;
        tilingData.frontCoreBatch = 1;
        tilingData.tailCoreBatch = 0;
    } else {
        uint64_t remainder = N % coreNum;
        if (remainder == 0) {
            tilingData.frontCoreNum = coreNum;
            tilingData.frontCoreBatch = tilingData.tailCoreBatch;
            tilingData.tailCoreBatch = 0;
        } else {
            tilingData.frontCoreNum = remainder;
            tilingData.frontCoreBatch = tilingData.tailCoreBatch + 1;
        }
    }
}

void MaskedFillRangeTilingOp::SetKernelTiling()
{
    MaskedFillRangeTilingData kernelTiling;
    kernelTiling.set_coreNum(tilingData.coreNum);
    kernelTiling.set_batchSize(tilingData.batchSize);
    kernelTiling.set_dimSize(tilingData.dimSize);
    kernelTiling.set_numRanges(tilingData.numRanges);
    kernelTiling.set_totalElements(tilingData.totalElements);
    kernelTiling.set_dtypeSize(tilingData.dtypeSize);
    kernelTiling.set_frontCoreNum(tilingData.frontCoreNum);
    kernelTiling.set_frontCoreBatch(tilingData.frontCoreBatch);
    kernelTiling.set_tailCoreBatch(tilingData.tailCoreBatch);
    kernelTiling.set_ubSize(tilingData.ubSize);

    // Compute used core number for SetBlockDim
    uint64_t usedCoreNum = tilingData.frontCoreNum;
    if (tilingData.tailCoreBatch > 0) {
        usedCoreNum = tilingData.coreNum;
    }
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetTilingKey(0);

    size_t *currentWorkSpace = context->GetWorkspaceSizes(1);
    currentWorkSpace[0] = SYS_WORK_SPACE_SIZE;

    kernelTiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                              context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(kernelTiling.GetDataSize());
}

void MaskedFillRangeTilingOp::Init()
{
    GetPlatformInfo();
    ComputeShapeInfo();
    ComputeCoreSplit();
    SetKernelTiling();
    TilingDataPrint();
}

static ge::graphStatus MaskedFillRangeTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling for MaskedFillRange start.");
    MaskedFillRangeTilingOp tilingOp(context);
    tilingOp.Init();
    OP_LOGD(context->GetNodeName(), "Tiling for MaskedFillRange end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForMaskedFillRange(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For MaskedFillRange start.");
    auto compileInfo = context->GetCompiledInfo<MaskedFillRangeCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<uint64_t>(ubSizePlatForm);
    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0),
                OP_LOGE(context->GetNodeName(), "Failed to get ub size."),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For MaskedFillRange end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MaskedFillRange)
    .Tiling(MaskedFillRangeTilingFunc)
    .TilingParse<MaskedFillRangeCompileInfo>(TilingPrepareForMaskedFillRange);
}
