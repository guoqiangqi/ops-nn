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
 * \file custom_scatter_add_tiling.cpp
 * \brief Tiling implementation for custom_scatter_add
 */
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "index/sort_lib/op_host/arch35/sort_lib_tiling.h"
#include "../../op_kernel/arch35/custom_scatter_add_tiling_data.h"
#include "../../op_kernel/arch35/custom_scatter_add_tiling_key.h"

namespace optiling {

constexpr uint32_t DCACHE_SIZE = SortLib::DCACHE_SIZE;  // 32KB
constexpr uint32_t STATIC_UB_ESTIMATE = 512;            // SIMT 参数缓冲（5 × 64B，含对齐余量）
constexpr int32_t MAX_VAR_RANK = 8;
constexpr int64_t PHASE_THREAD_NUM = 1024;              // Phase1/Phase3 每核线程数（stride-loop 粒度）

struct CustomScatterAddCompileInfo {};

// ══ 命名常量（SE §2.2）════
constexpr int32_t kVarIdx = 0;
constexpr int32_t kIndexIdx = 1;
constexpr int32_t kSrcIdx = 2;
constexpr int32_t kAttrDimIdx = 0;

static int64_t AlignUp128(int64_t value)
{
    return ((value + 127) / 128) * 128;
}

static int64_t GetNormalizedDim(gert::TilingContext* context, int32_t rank)
{
    auto attrs = context->GetAttrs();
    int64_t dim = 0;
    if (attrs != nullptr) {
        const auto* dimPtr = attrs->GetAttrPointer<int64_t>(kAttrDimIdx);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    return (dim < 0) ? (dim + rank) : dim;
}

// ══ ValidateDtype（SE §2.2 Dtype 列 + §5.3 组合）══
static ge::graphStatus ValidateDtype(gert::TilingContext* context)
{
    // SE §2.2: var dtype ∈ {float32, float16, int32, bfloat16}
    auto varDesc = context->GetInputDesc(kVarIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    ge::DataType varDtype = varDesc->GetDataType();
    OP_CHECK_IF(varDtype != ge::DT_FLOAT && varDtype != ge::DT_FLOAT16 &&
                    varDtype != ge::DT_INT32 && varDtype != ge::DT_BF16,
        OP_LOGE(context, "var dtype must be float32/float16/int32/bfloat16"),
        return ge::GRAPH_FAILED);

    // SE §2.2: index dtype ∈ {int32, int64}
    auto idxDesc = context->GetInputDesc(kIndexIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxDesc);
    ge::DataType idxDtype = idxDesc->GetDataType();
    OP_CHECK_IF(idxDtype != ge::DT_INT32 && idxDtype != ge::DT_INT64,
        OP_LOGE(context, "index dtype must be int32/int64"),
        return ge::GRAPH_FAILED);

    // SE §5.3: src.dtype == var.dtype
    auto srcDesc = context->GetInputDesc(kSrcIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, srcDesc);
    OP_CHECK_IF(srcDesc->GetDataType() != varDtype,
        OP_LOGE(context, "src dtype must equal var dtype"),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ══ ValidateShape（SE §2.2 / §5.3 / MDE §3.2.1）══
static ge::graphStatus ValidateShape(gert::TilingContext* context)
{
    auto varShape = context->GetInputShape(kVarIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    const gert::Shape& varStorage = varShape->GetStorageShape();
    int32_t varRank = static_cast<int32_t>(varStorage.GetDimNum());

    // SE §2.2 / MDE §3.2.1: 1 <= rank(var) <= 8
    OP_CHECK_IF(varRank < 1 || varRank > MAX_VAR_RANK,
        OP_LOGE(context, "var rank must be in [1, 8], got %d", varRank),
        return ge::GRAPH_FAILED);

    auto idxShape = context->GetInputShape(kIndexIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, idxShape);
    const gert::Shape& idxStorage = idxShape->GetStorageShape();
    int32_t idxRank = static_cast<int32_t>(idxStorage.GetDimNum());

    auto srcShape = context->GetInputShape(kSrcIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, srcShape);
    const gert::Shape& srcStorage = srcShape->GetStorageShape();
    int32_t srcRank = static_cast<int32_t>(srcStorage.GetDimNum());

    // MDE §3.2.1: rank(var) == rank(index) == rank(src)
    OP_CHECK_IF(idxRank != varRank,
        OP_LOGE(context, "index rank must equal var rank, got %d vs %d", idxRank, varRank),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(srcRank != varRank,
        OP_LOGE(context, "src rank must equal var rank, got %d vs %d", srcRank, varRank),
        return ge::GRAPH_FAILED);

    int64_t dimNorm = GetNormalizedDim(context, varRank);

    // MDE §3.2.1: index.size(d) <= src.size(d)（所有 d）；index.size(d) <= var.size(d)（d != dim）
    for (int32_t d = 0; d < varRank; d++) {
        int64_t idxDim = static_cast<int64_t>(idxStorage.GetDim(static_cast<size_t>(d)));
        int64_t varDim = static_cast<int64_t>(varStorage.GetDim(static_cast<size_t>(d)));
        int64_t srcDim = static_cast<int64_t>(srcStorage.GetDim(static_cast<size_t>(d)));
        OP_CHECK_IF(idxDim > srcDim,
            OP_LOGE(context, "index.size(%d)=%ld must <= src.size(%d)=%ld", d, idxDim, d, srcDim),
            return ge::GRAPH_FAILED);
        if (d != dimNorm) {
            OP_CHECK_IF(idxDim > varDim,
                OP_LOGE(context, "index.size(%d)=%ld must <= var.size(%d)=%ld (d != dim)",
                        d, idxDim, d, varDim),
                return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}

// ══ ValidateAttr（SE §2.4: dim ∈ [-rank, rank-1]）══
static ge::graphStatus ValidateAttr(gert::TilingContext* context,
                                    const CustomScatterAddCompileInfo* compileInfo)
{
    (void)compileInfo;
    auto varShape = context->GetInputShape(kVarIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    int32_t varRank = static_cast<int32_t>(varShape->GetStorageShape().GetDimNum());

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto* dimPtr = attrs->GetAttrPointer<int64_t>(kAttrDimIdx);
    int64_t dim = (dimPtr != nullptr) ? *dimPtr : 0;
    // SE §2.4: dim ∈ [-rank, rank-1]
    OP_CHECK_IF(dim < -static_cast<int64_t>(varRank) || dim >= static_cast<int64_t>(varRank),
        OP_LOGE(context, "dim must be in [-%d, %d], got %ld", varRank, varRank - 1, dim),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// ══ ValidateInputs 调度器 ══
static ge::graphStatus ValidateInputs(gert::TilingContext* context,
                                      const CustomScatterAddCompileInfo* compileInfo)
{
    OP_CHECK_IF(ValidateDtype(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ValidateDtype failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateShape(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ValidateShape failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateAttr(context, compileInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ValidateAttr failed"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context,
                                       uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0,
        OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0,
        OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// DFX: 打印 TilingData 全部标量字段（仅 Debug 构建生效）
static void DumpTilingData(gert::TilingContext* context,
                           const CustomScatterAddTilingData* tiling)
{
    OP_LOGD(context,
        "CustomScatterAddTilingData: needCoreNum=%d, totalIndexNum=%ld, "
        "totalVarElems=%ld, varRank=%d, dimNormalized=%d, "
        "varDims=[8 elements], varStrides=[8 elements], "
        "indexDims=[8 elements], indexStrides=[8 elements], "
        "numTileData=%u, tileCount=%u, activeCores=%u, tmpUbSize=%u, "
        "sortWsBytes=%ld, wsLinearIdxOff=%ld, wsSortedOff=%ld, wsPermOff=%ld",
        tiling->needCoreNum, tiling->totalIndexNum,
        tiling->totalVarElems, tiling->varRank, tiling->dimNormalized,
        tiling->numTileData, tiling->tileCount, tiling->activeCores,
        tiling->tmpUbSize, tiling->sortWsBytes, tiling->wsLinearIdxOff,
        tiling->wsSortedOff, tiling->wsPermOff);
}

static ge::graphStatus CustomScatterAddTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "CustomScatterAddTiling is running");

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    CustomScatterAddCompileInfo compileInfo;
    OP_CHECK_IF(ValidateInputs(context, &compileInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "ValidateInputs error"), return ge::GRAPH_FAILED);

    CustomScatterAddTilingData* tiling =
        context->GetTilingData<CustomScatterAddTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (memset_s(tiling, sizeof(CustomScatterAddTilingData), 0,
                 sizeof(CustomScatterAddTilingData)) != EOK) {
        OP_LOGE(context, "set tiling data error");
        return ge::GRAPH_FAILED;
    }

    // ── 1. 解析 var shape：各维尺寸与行主序步长 ──
    auto varShape = context->GetInputShape(kVarIdx);
    const gert::Shape& varStorage = varShape->GetStorageShape();
    int32_t varRank = static_cast<int32_t>(varStorage.GetDimNum());
    tiling->varRank = varRank;
    int64_t totalVarElems = 1;
    for (int32_t d = 0; d < varRank; d++) {
        tiling->varDims[d] = static_cast<int64_t>(varStorage.GetDim(static_cast<size_t>(d)));
        totalVarElems *= tiling->varDims[d];
    }
    int64_t varAcc = 1;
    for (int32_t d = varRank - 1; d >= 0; d--) {
        tiling->varStrides[d] = varAcc;
        varAcc *= tiling->varDims[d];
    }
    tiling->totalVarElems = totalVarElems;

    // ── 2. 解析 index shape：各维尺寸与行主序步长（散点数 N = index.numel()）──
    auto idxShape = context->GetInputShape(kIndexIdx);
    const gert::Shape& idxStorage = idxShape->GetStorageShape();
    int64_t totalIndexNum = 1;
    for (int32_t d = 0; d < varRank; d++) {
        tiling->indexDims[d] = static_cast<int64_t>(idxStorage.GetDim(static_cast<size_t>(d)));
        totalIndexNum *= tiling->indexDims[d];
    }
    int64_t idxAcc = 1;
    for (int32_t d = varRank - 1; d >= 0; d--) {
        tiling->indexStrides[d] = idxAcc;
        idxAcc *= tiling->indexDims[d];
    }
    tiling->totalIndexNum = totalIndexNum;

    // ── 2.5 解析 src shape：各维尺寸与行主序步长 + 场景判断（SAME / SUBSET）──
    auto srcShape = context->GetInputShape(kSrcIdx);
    OP_CHECK_NULL_WITH_CONTEXT(context, srcShape);
    const gert::Shape& srcStorage = srcShape->GetStorageShape();
    bool isSubset = false;
    int64_t srcAcc = 1;
    int64_t totalSrcElems = 1;
    for (int32_t d = varRank - 1; d >= 0; d--) {
        tiling->srcDims[d] = static_cast<int64_t>(srcStorage.GetDim(static_cast<size_t>(d)));
        tiling->srcStrides[d] = srcAcc;
        srcAcc *= tiling->srcDims[d];
        totalSrcElems *= tiling->srcDims[d];
        if (tiling->srcDims[d] != tiling->indexDims[d]) {
            isSubset = true;
        }
    }
    uint32_t shapeMode = isSubset ? SCATTER_ADD_SHAPE_SUBSET : SCATTER_ADD_SHAPE_SAME;

    // ── 3. dim 归一化 ──
    tiling->dimNormalized = static_cast<int32_t>(GetNormalizedDim(context, varRank));

    // ── 3.5 key dtype 判断（linear_index/srcPos 统一按 max(var,src) 元素数）──
    int64_t maxElem = (tiling->totalVarElems > totalSrcElems) ?
                      tiling->totalVarElems : totalSrcElems;
    uint32_t keyDtype = (maxElem <= 32767) ? SCATTER_ADD_KEY_I16
                      : (maxElem <= static_cast<int64_t>(2147483647)) ? SCATTER_ADD_KEY_I32
                      : SCATTER_ADD_KEY_I64;
    uint32_t keySize = (keyDtype == SCATTER_ADD_KEY_I16) ? 2
                     : (keyDtype == SCATTER_ADD_KEY_I32) ? 4 : 8;
    ge::DataType keyValueType = (keyDtype == SCATTER_ADD_KEY_I16) ? ge::DT_INT16
                              : (keyDtype == SCATTER_ADD_KEY_I32) ? ge::DT_INT32
                              : ge::DT_INT64;

    // ── 4. SortLib tiling（Phase2）──
    // 排序对象为 linear_idx（keySize 字节），置换为 int32（indexSize=4）
    bool isInt32Safe = SortLib::IsInt32Safe(tiling->totalIndexNum);
    uint32_t countMode = isInt32Safe ? SCATTER_ADD_COUNT_U32 : SCATTER_ADD_COUNT_I64;
    auto sortR = SortLib::SortTilingCompute(
        tiling->totalIndexNum, coreNum,
        static_cast<uint64_t>(ubSize - STATIC_UB_ESTIMATE),
        keySize, 4, isInt32Safe, keyValueType);
    OP_CHECK_IF(sortR.errCode != SortLib::SORT_TILING_OK,
        OP_LOGE(context, "SortTilingCompute failed, errCode=%d", sortR.errCode),
        return ge::GRAPH_FAILED);
    tiling->needCoreNum = (sortR.coreNumNeed > 0) ? sortR.coreNumNeed : 1;
    tiling->numTileData = sortR.numTileData;
    tiling->tileCount = sortR.tileCount;
    tiling->activeCores = sortR.activeCores;
    tiling->tmpUbSize = sortR.tmpUbSize;
    tiling->isSingleCore = sortR.isSingleCore;

    // ── 5. workspace 布局（MDE §4.3，各段 128B 对齐）──
    int64_t n = tiling->totalIndexNum;
    tiling->sortWsBytes = sortR.workspaceBytes;
    tiling->wsLinearIdxOff = AlignUp128(tiling->sortWsBytes);
    tiling->wsSortedOff = AlignUp128(tiling->wsLinearIdxOff + n * keySize);
    tiling->wsPermOff = AlignUp128(tiling->wsSortedOff + n * keySize);
    int64_t userWsSize = tiling->wsPermOff + n * 4;
    if (isSubset) {
        tiling->wsSrcPosOff = AlignUp128(userWsSize);
        userWsSize = tiling->wsSrcPosOff + n * keySize;
    } else {
        tiling->wsSrcPosOff = 0;
    }

    DumpTilingData(context, tiling);

    // ── 6. 系统 workspace（框架内部占用）──
    auto ascendcPlatform =
        platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] =
        static_cast<size_t>(userWsSize + static_cast<int64_t>(sysWorkspaceSize));

    // ── 7. 核数与调度 ──
    // Phase1/Phase3 按各自数据量用核（每核至少处理 PHASE_THREAD_NUM 个元素，stride-loop 粒度），
    // SortLib 用 activeCores（= min(coreNum, tileCount)）。
    // SetBlockDim 取各阶段最大核数，多余核在对应阶段自然空转（VF stride-loop）或跳过（SortLib）。
    int64_t phaseCores = (tiling->totalIndexNum + PHASE_THREAD_NUM - 1) / PHASE_THREAD_NUM;
    phaseCores = (phaseCores < coreNum) ? phaseCores : coreNum;
    if (phaseCores < 1) { phaseCores = 1; }
    int64_t sortCores = static_cast<int64_t>(tiling->needCoreNum);
    int64_t blockDim = phaseCores;
    if (sortCores > blockDim) { blockDim = sortCores; }
    context->SetBlockDim(static_cast<int32_t>(blockDim));
    context->SetScheduleMode(1);  // 开启 SyncAll

    OP_CHECK_IF(ubSize <= DCACHE_SIZE,
        OP_LOGE(context, "ubSize %lu too small", ubSize),
        return ge::GRAPH_FAILED);
    context->SetLocalMemorySize(
        static_cast<uint32_t>(ubSize - DCACHE_SIZE));

    context->SetTilingKey(GET_TPL_TILING_KEY(
        static_cast<uint64_t>(countMode), static_cast<uint64_t>(shapeMode),
        static_cast<uint64_t>(keyDtype)));

    OP_LOGI(context->GetNodeName(),
        "TilingResult: needCoreNum=%d, totalIndexNum=%ld, totalVarElems=%ld, "
        "varRank=%d, dimNormalized=%d, countMode=%u, shapeMode=%u, keyDtype=%u, userWs=%ld",
        tiling->needCoreNum, tiling->totalIndexNum, tiling->totalVarElems,
        tiling->varRank, tiling->dimNormalized, countMode, shapeMode, keyDtype, userWsSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCustomScatterAdd(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CustomScatterAdd)
    .Tiling(CustomScatterAddTilingFunc)
    .TilingParse<CustomScatterAddCompileInfo>(TilingParseForCustomScatterAdd);

}  // namespace optiling
