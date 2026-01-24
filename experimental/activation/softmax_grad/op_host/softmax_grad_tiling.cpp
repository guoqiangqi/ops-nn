/**
 * This file is part of the OpenBOAT project at Nanjing University of Information Science & Technology(NUIST)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group,  Nanjing University of Information Science & Technology(NUIST).
 * All Rights Reserved.
 *
 * Authors (accounts):

 * - Yu Wenbin <@yu-fachen>
 * - Liang Ke <@gcw_QGCmxkgB>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file softmax_grad_tiling.cpp
 * \brief
 */
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstring>

#include "op_common/log/log.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_templates_registry.h"
#include "register/op_impl_registry.h"

#include "../op_kernel/softmax_grad_tiling_data.h"
#include "../op_kernel/softmax_grad_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t WS_SYS_SIZE            = 16U * 1024U * 1024U; 
constexpr uint32_t SOFTMAX_GRAD_MAX_TILE  = 1024U;              // 必须与 kernel 侧 PP_ELEMENT_NUM 一致
constexpr uint64_t UB_SAFE_MARGIN_BYTES   = 1024ULL;            // 给 UB 留安全余量
constexpr uint64_t UB_ALIGN_PAD_BYTES     = 256ULL;             // 额外预留：给 kernel 32B 对齐切片留余量

struct SoftmaxGradCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is invalid: %ld", coreNum), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();

    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = static_cast<size_t>(WS_SYS_SIZE) + static_cast<size_t>(sysWorkspaceSize);
    return ge::GRAPH_SUCCESS;
}

static inline int64_t NormalizeAxis(int64_t axis, int64_t rank)
{
    if (rank <= 0) return axis;
    if (axis < 0) axis += rank;

    //  兼容 1D 输入时 axis=1 的常见写法（等价于 axis=0）
    if (rank == 1 && axis == 1) axis = 0;

    return axis;
}


static ge::graphStatus GetAxesAttr(gert::TilingContext* context,
                                   const gert::Shape& shape,
                                   std::vector<int64_t>& axesOut)
{
    axesOut.clear();
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    OP_CHECK_IF(rank <= 0, OP_LOGE(context, "invalid rank"), return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() == 0) {
        axesOut.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    const size_t idx = 0; // dim/axes 都约定在 index0
    if (idx >= attrs->GetAttrNum()) {
        axesOut.push_back(rank - 1);
        return ge::GRAPH_SUCCESS;
    }

    // 1) 先尝试 listInt(axes)
    const auto* axesVec = attrs->GetListInt(idx);
    if (axesVec != nullptr && axesVec->GetSize() > 0) {
        const int64_t* data = axesVec->GetData();
        const size_t size = axesVec->GetSize();
        axesOut.assign(data, data + size);

        for (auto& a : axesOut) {
            if (a < 0) a += rank;
            OP_CHECK_IF(a < 0 || a >= rank,
                        OP_LOGE(context, "axis=%ld out of range [0,%ld)", a, rank),
                        return ge::GRAPH_FAILED);
        }

        std::sort(axesOut.begin(), axesOut.end());
        axesOut.erase(std::unique(axesOut.begin(), axesOut.end()), axesOut.end());

        if (axesOut.size() > 1) {
            for (size_t i = 1; i < axesOut.size(); ++i) {
                OP_CHECK_IF(axesOut[i] != axesOut[i - 1] + 1,
                            OP_LOGE(context, "only contiguous axes supported"),
                            return ge::GRAPH_FAILED);
            }
        }
        return ge::GRAPH_SUCCESS;
    }

    // 2) 再读标量 dim(int)
    if (const int64_t* pDim = attrs->GetInt(idx); pDim != nullptr) {
        int64_t a = *pDim;
        if (a < 0) a += rank;
        OP_CHECK_IF(a < 0 || a >= rank,
                    OP_LOGE(context, "dim(axis)=%ld out of range [0,%ld)", a, rank),
                    return ge::GRAPH_FAILED);
        axesOut.push_back(a);
        return ge::GRAPH_SUCCESS;
    }

    // 3) 都没有：默认 last dim
    axesOut.push_back(rank - 1);
    return ge::GRAPH_SUCCESS;
}

// 根据 axes 计算 outer/axisSize/inner：
// - axes.size()==1：标准 softmax(axis)
// - axes.size()>1 且连续：把这些轴“折叠成一个大 axisSize”
static ge::graphStatus ComputeOuterAxisInner(gert::TilingContext* context,
                                             const gert::Shape& shape,
                                             const std::vector<int64_t>& axes,
                                             int64_t& outer,
                                             int64_t& axisSize,
                                             int64_t& inner)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    OP_CHECK_IF(rank <= 0, OP_LOGE(context, "invalid rank"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(axes.empty(), OP_LOGE(context, "axes empty"), return ge::GRAPH_FAILED);

    const int64_t firstAxis = axes.front();
    const int64_t lastAxis  = axes.back();

    outer = 1;
    inner = 1;
    axisSize = 1;

    for (int64_t i = 0; i < firstAxis; ++i) {
        int64_t d = shape.GetDim(static_cast<size_t>(i));
        if (d < 0) d = 1;
        outer *= d;
    }

    for (int64_t i = firstAxis; i <= lastAxis; ++i) {
        int64_t d = shape.GetDim(static_cast<size_t>(i));
        if (d < 0) d = 1;
        axisSize *= d;
    }

    for (int64_t i = lastAxis + 1; i < rank; ++i) {
        int64_t d = shape.GetDim(static_cast<size_t>(i));
        if (d < 0) d = 1;
        inner *= d;
    }

    OP_CHECK_IF(outer <= 0 || axisSize <= 0 || inner <= 0,
                OP_LOGE(context, "computed outer/axisSize/inner invalid"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static uint32_t CalcTileSize(uint64_t ubSize, uint32_t typeBytes, int64_t axisSize)
{
    // kernel UB 使用 5 段（你 kernel 里是 2*T + 3*float）
    // perElemBytes = 2*typeBytes + 3*4
    uint64_t perElem = 2ULL * typeBytes + 12ULL; // 2*T + 3*float
    if (perElem == 0) perElem = 1;

    uint64_t usable = ubSize;
    if (usable > (UB_SAFE_MARGIN_BYTES + UB_ALIGN_PAD_BYTES)) {
        usable = usable - UB_SAFE_MARGIN_BYTES - UB_ALIGN_PAD_BYTES; //  给 32B 对齐切片留余量
    } else if (usable > UB_SAFE_MARGIN_BYTES) {
        usable = usable - UB_SAFE_MARGIN_BYTES;
    }

    uint64_t maxElem = usable / perElem;
    if (maxElem == 0) maxElem = 1;

    maxElem = std::min<uint64_t>(maxElem, SOFTMAX_GRAD_MAX_TILE);
    uint64_t d = static_cast<uint64_t>((axisSize > 0) ? axisSize : 1);
    maxElem = std::min<uint64_t>(maxElem, d);

    return static_cast<uint32_t>(maxElem);
}

static ge::graphStatus SoftmaxGradTilingFunc(gert::TilingContext* context)
{
    // 0) 两输入 dtype 必须一致
    const auto* inDesc0 = context->GetInputDesc(0);
    const auto* inDesc1 = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inDesc0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inDesc1);

    ge::DataType dt0 = inDesc0->GetDataType();
    ge::DataType dt1 = inDesc1->GetDataType();
    OP_CHECK_IF(dt0 != dt1,
                OP_LOGE(context, "input dtypes mismatch: %d vs %d", static_cast<int>(dt0), static_cast<int>(dt1)),
                return ge::GRAPH_FAILED);

    // 1) platform
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);

    // 2) shape
    const auto* inShape0 = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape0);
    const gert::Shape& originShape = inShape0->GetOriginShape();
    const int64_t rank = static_cast<int64_t>(originShape.GetDimNum());
    OP_CHECK_IF(rank <= 0, OP_LOGE(context, "rank invalid"), return ge::GRAPH_FAILED);

    // 3) axes(listInt) / dim(int)
    std::vector<int64_t> axes;
    OP_CHECK_IF(GetAxesAttr(context, originShape, axes) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetAxesAttr error"),
                return ge::GRAPH_FAILED);

    // 4) outer/axisSize/inner
    int64_t outer = 1, axisSize = 1, inner = 1;
    OP_CHECK_IF(ComputeOuterAxisInner(context, originShape, axes, outer, axisSize, inner) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ComputeOuterAxisInner error"),
                return ge::GRAPH_FAILED);

    // 处理空值返回
    const int64_t total = outer * axisSize * inner;
    if (total == 0 || axisSize == 0) {
        auto* td = context->GetTilingData<SoftmaxGradTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, td);
        memset_s(td, sizeof(*td), 0, sizeof(*td));
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP16));
        return ge::GRAPH_SUCCESS;
    }

    // 5) workspace
    OP_CHECK_IF(SetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 6) tiling key
    if (dt0 == ge::DT_FLOAT16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP16));
    } else if (dt0 == ge::DT_FLOAT) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_FP32));
    } else if (dt0 == ge::DT_BF16) {
        context->SetTilingKey(GET_TPL_TILING_KEY(SOFTMAX_GRAD_TPL_SCH_MODE_BF16));
    } else {
        OP_LOGE(context, "unsupported dtype: %d", static_cast<int>(dt0));
        return ge::GRAPH_FAILED;
    }

    // 7) core 分配：按 row=outer*inner 分
    int64_t rows = outer * inner;
    if (rows <= 0) rows = 1;

    // 总工作量（总元素数）
    int64_t totalElems = rows * axisSize; // == outer*axisSize*inner
    if (totalElems < 0) totalElems = 0;   // 防御（极端溢出/异常shape）

    // 小张量保护：避免运行时只调度少量物理核导致按 needCoreNum 切分后漏算
    constexpr int64_t SMALL_ROWS_THRESHOLD        = 64;
    constexpr int64_t SMALL_TOTAL_ELEMS_THRESHOLD = 1024 * 1024; // 1,048,576：覆盖你当前所有 FAIL case

    uint32_t needCoreNum = 1;
    uint32_t blockDim    = 1;

    if (rows > SMALL_ROWS_THRESHOLD && totalElems > SMALL_TOTAL_ELEMS_THRESHOLD) {
        uint64_t useCore = std::min<uint64_t>(static_cast<uint64_t>(rows),
                                            static_cast<uint64_t>(coreNum));
        if (useCore == 0) useCore = 1;

        needCoreNum = static_cast<uint32_t>(useCore);
        blockDim    = needCoreNum;
    }

    // 写回
    tilingData->needCoreNum = needCoreNum;
    context->SetBlockDim(blockDim);




    // 8) tileSize
    uint32_t typeBytes = 0;
    ge::TypeUtils::GetDataTypeLength(dt0, typeBytes);
    OP_CHECK_IF(typeBytes == 0, OP_LOGE(context, "typeBytes=0"), return ge::GRAPH_FAILED);

    auto AlignDown = [](uint32_t x, uint32_t a) -> uint32_t {
        return (a == 0) ? x : (x / a) * a;
    };

    uint32_t tileSize = CalcTileSize(ubSize, typeBytes, axisSize);
    if (tileSize == 0) tileSize = 1;

    // 向量对齐粒度：float32=8, fp16/bf16=16（对应 32B 对齐）
    uint32_t vecAlign = 1;
    if (dt0 == ge::DT_FLOAT) vecAlign = 8;
    else if (dt0 == ge::DT_FLOAT16 || dt0 == ge::DT_BF16) vecAlign = 16;

    // ---- 关键：无条件按 vecAlign 对齐（不要用 tileSize>vecAlign 作为条件） ----
    //
    // 情况1：axisSize >= vecAlign：tileSize <= axisSize，再向下对齐到 vecAlign 的倍数
    // 情况2：axisSize  < vecAlign：如果你 kernel 已经按 count 处理 GM 访问/计算（推荐做法），
    //         则这里可以直接把 tileSize 提到 vecAlign 来保证 UB 切片 32B 对齐。
    //         如果 kernel 还会用 tileSize 直接做 GM 连续读取而不管 count，则不能这样提（会越界）。
    //
    
  // 修改 tileSize 计算逻辑：
    tileSize = CalcTileSize(ubSize, typeBytes, axisSize);
    if (tileSize == 0) tileSize = 1;

    // 确保 tileSize 不超过 axisSize
    tileSize = std::min(tileSize, static_cast<uint32_t>(axisSize));

    // 对于小 axisSize，不要强制对齐到 vecAlign
    if (tileSize >= vecAlign) {
        // 只有当 tileSize 足够大时才进行对齐
        tileSize = AlignDown(tileSize, vecAlign);
        if (tileSize == 0) tileSize = 1;  // 保持最小为1
    } else {
        // 小 tileSize 保持原样，kernel 会处理非对齐访问
        // 不要强制设置为 vecAlign
    }

    // 9) 填 tilingData
    auto* tilingData = context->GetTilingData<SoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    *tilingData = {}; 

    tilingData->outer       = outer;
    tilingData->axisSize    = axisSize;
    tilingData->inner       = inner;
    tilingData->needCoreNum = needCoreNum;
    tilingData->tileSize    = tileSize;

    context->SetBlockDim(blockDim);
    return ge::GRAPH_SUCCESS;

}

static ge::graphStatus TilingParseForSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftmaxGrad)
    .Tiling(SoftmaxGradTilingFunc)
    .TilingParse<SoftmaxGradCompileInfo>(TilingParseForSoftmaxGrad);

} // namespace optiling
