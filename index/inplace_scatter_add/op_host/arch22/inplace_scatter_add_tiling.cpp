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
 * \file inplace_scatter_add.cc
 * \brief
 */

#include "inplace_scatter_add_tiling.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cinttypes>
#include <limits>
#include <string>
#include <vector>

namespace optiling {
namespace {
void ReportInplaceScatterAddTilingError(const char* opName, const char* reason)
{
    const char* name = (opName == nullptr || opName[0] == '\0') ? "InplaceScatterAdd" : opName;
    OP_LOGE_WITHOUT_REPORT(name, "%s", reason);
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {name, reason};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
}
} // namespace
constexpr int32_t BYTE_BLOCK = 32;
constexpr size_t SYS_WORK_SPACE_SIZE = 16 * 1024 * 1024;
constexpr int32_t SMALL_TAIL = 128;
constexpr int32_t BIT_MOVE = 2;

struct TilingDataStructInplaceScatterAdd {
    uint32_t M = 0;
    uint64_t N = 0;
    uint32_t K = 0;
    uint64_t NAligned = 0;
    uint32_t frontCoreNum = 0;
    uint32_t tailCoreNum = 0;
    uint32_t frontCoreIndicesNum = 0;
    uint32_t tailCoreIndicesNum = 0;
    uint32_t ubSize = 0;

    uint32_t tilingKey = 0b000; // 0b111 means varIsInt32, indexIsInt64, isBigTail
};

class InplaceScatterAddTilingOp {
public:
    explicit InplaceScatterAddTilingOp(gert::TilingContext* context_) : context(context_) {};
    ge::graphStatus Init();

private:
    void SetKernelTiling();
    void TilingDataPrint() const;
    uint64_t GetDTypeSize(ge::DataType dataType) const;
    gert::TilingContext* context = nullptr;
    TilingDataStructInplaceScatterAdd tilingData;
};

uint64_t InplaceScatterAddTilingOp::GetDTypeSize(ge::DataType dataType) const
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return sizeof(float);
        case ge::DT_INT32:
            return sizeof(int32_t);
        default:
            return 1;
    }
}

void InplaceScatterAddTilingOp::TilingDataPrint() const
{
    OP_LOGD(context, "M: %d.", tilingData.M);
    OP_LOGD(context, "N: %" PRIu64 ".", tilingData.N);
    OP_LOGD(context, "K: %d.", tilingData.K);
    OP_LOGD(context, "NAligned: %" PRIu64 ".", tilingData.NAligned);
    OP_LOGD(context, "frontCoreNum: %d.", tilingData.frontCoreNum);
    OP_LOGD(context, "tailCoreNum: %d.", tilingData.tailCoreNum);
    OP_LOGD(context, "frontCoreIndicesNum: %d.", tilingData.frontCoreIndicesNum);
    OP_LOGD(context, "tailCoreIndicesNum: %d.", tilingData.tailCoreIndicesNum);
    OP_LOGD(context, "ubSize: %d * sizeof(float).", tilingData.ubSize);
    OP_LOGD(context, "BlockDim: %d.", tilingData.frontCoreNum + tilingData.tailCoreNum);
    OP_LOGD(context, "tilingKey: %d.", tilingData.tilingKey);
}

void InplaceScatterAddTilingOp::SetKernelTiling()
{
    InplaceScatterAddTilingData kernelTiling;
    kernelTiling.set_M(tilingData.M);
    kernelTiling.set_N(tilingData.N);
    kernelTiling.set_K(tilingData.K);
    kernelTiling.set_NAligned(tilingData.NAligned);
    kernelTiling.set_frontCoreNum(tilingData.frontCoreNum);
    kernelTiling.set_tailCoreNum(tilingData.tailCoreNum);
    kernelTiling.set_frontCoreIndicesNum(tilingData.frontCoreIndicesNum);
    kernelTiling.set_tailCoreIndicesNum(tilingData.tailCoreIndicesNum);
    kernelTiling.set_ubSize(tilingData.ubSize);

    context->SetBlockDim(tilingData.frontCoreNum + tilingData.tailCoreNum);
    context->SetTilingKey(tilingData.tilingKey);

    kernelTiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(kernelTiling.GetDataSize());
}

ge::graphStatus InplaceScatterAddTilingOp::Init()
{
    if (context == nullptr) {
        ReportInplaceScatterAddTilingError("InplaceScatterAdd", "tiling context is null");
        return ge::GRAPH_FAILED;
    }
    const auto* varShape = context->GetInputShape(0);
    const auto* indicesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    const auto& var = varShape->GetStorageShape();
    const auto& indices = indicesShape->GetStorageShape();
    const auto opName = context->GetNodeName();
    if (var.GetDimNum() == 0 || indices.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "var, indices",
            (std::to_string(var.GetDimNum()) + ", " + std::to_string(indices.GetDimNum())).c_str(),
            "expected a non-scalar input and one-dimensional indices (actual ranks shown)");
        return ge::GRAPH_FAILED;
    }
    const auto rows = static_cast<uint64_t>(var.GetDim(0));
    const auto count = static_cast<uint64_t>(indices.GetDim(0));
    // Index values and source positions are stored as int32_t.
    constexpr uint64_t maxRows = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) + 1;
    if (rows > maxRows || count > maxRows) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(opName, "var, indices",
                                               (std::to_string(rows) + ", " + std::to_string(count)).c_str(),
                                               "row and index counts must be in [0, 2147483648]");
        return ge::GRAPH_FAILED;
    }

    const uint64_t dtypeSize = GetDTypeSize(context->GetInputDesc(0)->GetDataType());
    // Both supported var dtypes occupy four bytes per element.
    constexpr uint64_t maxElements = std::numeric_limits<int64_t>::max() / sizeof(int32_t);
    const uint64_t rowFactor = std::max({rows, count, uint64_t{1}});
    uint64_t tail = 1;
    for (size_t i = 1; i < var.GetDimNum(); ++i) {
        if (var.GetDim(i) == 0) {
            tail = 0;
            break;
        }
    }
    for (size_t i = 1; tail != 0 && i < var.GetDimNum(); ++i) {
        const auto dim = static_cast<uint64_t>(var.GetDim(i));
        if (dim > maxElements / rowFactor / tail) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                opName, "var, indices",
                ("rows=" + std::to_string(rows) + ", indices=" + std::to_string(count) +
                 ", partial tail=" + std::to_string(tail) + ", next dim=" + std::to_string(var.GetDim(i)))
                    .c_str(),
                "input and updates must fit in a signed 64-bit byte span");
            return ge::GRAPH_FAILED;
        }
        tail *= dim;
    }
    tilingData.M = static_cast<uint32_t>(rows);
    tilingData.N = tail;
    tilingData.K = static_cast<uint32_t>(count);
    const uint64_t alignedNum = BYTE_BLOCK / dtypeSize;
    tilingData.NAligned = ((tail + alignedNum - 1) / alignedNum) * alignedNum;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context, "ascendcPlatform CoreNum: %d.", coreNum);

    if (coreNum == 0) {
        ReportInplaceScatterAddTilingError(context->GetNodeName(), "platform core count is zero");
        return ge::GRAPH_FAILED;
    }
    tilingData.tailCoreIndicesNum = tilingData.K / coreNum;
    if (tilingData.tailCoreIndicesNum == 0) {
        tilingData.frontCoreIndicesNum = 1;
        tilingData.frontCoreNum = tilingData.K;
    } else {
        tilingData.frontCoreIndicesNum = tilingData.tailCoreIndicesNum + 1;
        tilingData.frontCoreNum = tilingData.K - tilingData.tailCoreIndicesNum * coreNum;
        tilingData.tailCoreNum = coreNum - tilingData.frontCoreNum;
    }

    if (tilingData.N > SMALL_TAIL) {
        tilingData.tilingKey = tilingData.tilingKey + 1;
    }

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    tilingData.ubSize = static_cast<uint32_t>(ubSizePlatForm) / dtypeSize;

    size_t* currentWorkSpace = context->GetWorkspaceSizes(1);
    currentWorkSpace[0] = SYS_WORK_SPACE_SIZE;

    SetKernelTiling();
    TilingDataPrint();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InplaceScatterAddTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling for InplaceScatterAdd start.");
    InplaceScatterAddTilingOp tilingOp(context);
    if (tilingOp.Init() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "Tiling for InplaceScatterAdd end.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForInplaceScatterAdd(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        ReportInplaceScatterAddTilingError("InplaceScatterAdd", "tiling parse context is null");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "Tiling Prepare For InplaceScatterAdd start.");
    auto compileInfo = context->GetCompiledInfo<InplaceScatterAddCompileInfo>();
    if (compileInfo == nullptr) {
        ReportInplaceScatterAddTilingError(context->GetNodeName(), "compiled tiling information is null");
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        ReportInplaceScatterAddTilingError(context->GetNodeName(), "platform information is null");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    if (compileInfo->ubSizePlatForm <= 0) {
        ReportInplaceScatterAddTilingError(context->GetNodeName(), "failed to obtain a positive UB size");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context, "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);
    OP_LOGD(context, "Tiling Prepare For InplaceScatterAdd end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InplaceScatterAdd)
    .Tiling(InplaceScatterAddTilingFunc)
    .TilingParse<InplaceScatterAddCompileInfo>(TilingPrepareForInplaceScatterAdd);
} // namespace optiling
