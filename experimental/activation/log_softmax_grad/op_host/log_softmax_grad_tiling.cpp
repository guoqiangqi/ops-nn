/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_tiling.cpp
 * \brief Tiling for LogSoftmaxGrad AscendC kernel (ND / generic axis)
 */

#include <limits>
#include <set>

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"

#include "activation/log_softmax_grad/op_kernel/log_softmax_grad_tiling_data.h"
#include "activation/log_softmax_grad/op_kernel/log_softmax_grad_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t BLOCK_DIM_HARD_CAP         = 32;        // AICore 数上限
constexpr uint32_t BLOCK_DIM_FALLBACK        = 8;          // Fallback blockDim
constexpr uint32_t WORKSPACE_SIZE_BYTES      = 0U;         // 当前 AscendC kernel 未使用 GM workspace
constexpr int32_t  ATTR_DIM_INDEX            = 0;          // dim / axis 属性在 Attr 列表中的索引
constexpr int32_t  MAX_RANK_SUPPORTED        = 8;          // 简单限制一下最大维度
constexpr int64_t  UB_SAFE_TILE_CAP          = (1LL << 15);
constexpr int64_t  UB_SAFE_TILE_CAP_INNERGT1 = 4096;

// 平台相关的编译期信息：只放 core 数和 UB 大小即可
struct LogSoftmaxGradCompileInfo {
    int64_t totalCoreNum=0;  // 可用 AICore 数
    int64_t ubSize=0;        // 单个 core 的 UB 大小（字节）
    platform_ascendc::SocVersion curSocVersion = platform_ascendc::SocVersion::ASCEND910B;
};



// ========== 小工具函数 ==========

// 安全乘法，检查溢出 / 负数
static inline int64_t SafeMul(int64_t a, int64_t b)
{
    if (a == 0 || b == 0) {
        return 0;
    }
    const int64_t kMax = std::numeric_limits<int64_t>::max();
    if (a > 0 && b > 0 && a > kMax / b) {
        return -1;
    }
    if (a < 0 && b < 0 && -a > kMax / -b) {
        return -1;
    }
    if (a > 0 && b < 0 && -b > kMax / a) {
        return -1;
    }
    if (a < 0 && b > 0 && -a > kMax / b) {
        return -1;
    }
    return a * b;
}

// 归一化 dim：支持负数下标
static inline int64_t NormalizeAxis(int64_t dim, int64_t rank)
{
    if (rank <= 0) {
        return -1;
    }
    if (dim < 0) {
        dim += rank;
    }
    return dim;
}

// 根据 shape 和 axis 计算 outer/axisLen/inner
static std::tuple<int64_t, int64_t, int64_t> ComputeOuterAxisInner(const gert::Shape &shape, int64_t axis)
{
    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    int64_t outer = 1;
    int64_t inner = 1;

    for (int64_t i = 0; i < axis; ++i) {
        int64_t v = shape.GetDim(i);
        outer = SafeMul(outer, v);
    }
    int64_t axisLen = shape.GetDim(axis);
    for (int64_t i = axis + 1; i < rank; ++i) {
        int64_t v = shape.GetDim(i);
        inner = SafeMul(inner, v);
    }
    return std::make_tuple(outer, axisLen, inner);
}

// 根据 axisLen / inner / UB 能力粗略选一个 tileSize
static int32_t ChooseTileSize(int64_t axisLen, int64_t inner, int64_t ubCap)
{
    if (axisLen <= 0 || ubCap <= 0) {
        return 1;
    }

    // inner > 1 时用更保守的 cap，避免 UB 行列太“扁平”
    int64_t maxTile = (inner > 1) ? UB_SAFE_TILE_CAP_INNERGT1 : UB_SAFE_TILE_CAP;

    // 不能超过 UB 理论能装的上限
    if (maxTile > ubCap) {
        maxTile = ubCap;
    }

    int64_t tile = (axisLen < maxTile) ? axisLen : maxTile;
    if (tile <= 0) {
        tile = 1;
    }

    return static_cast<int32_t>(tile);
}


// ========== 平台信息：UB 大小、core 数量 ==========

static ge::graphStatus GetPlatformInfo(gert::TilingContext *context,
                                       uint64_t &ubSize,
                                       int64_t &coreNum)
{
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0,
                OP_LOGE(context, "LogSoftmaxGrad: coreNum is 0"),
                return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0,
                OP_LOGE(context, "LogSoftmaxGrad: UB size is 0"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}


// ========== 获取 shape / axis / dtype 等信息 ==========

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext *context,
                                         int64_t &outerSize,
                                         int64_t &axisSize,
                                         int64_t &innerSize,
                                         int64_t &totalElems,
                                         int64_t &totalSlices,
                                         int64_t &axis,
                                         ge::DataType &dataType)
{
    auto inputYShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputYShapePtr);

    auto originShape = inputYShapePtr->GetOriginShape();
    const int64_t rank = static_cast<int64_t>(originShape.GetDimNum());
    OP_CHECK_IF(rank <= 0 || rank > MAX_RANK_SUPPORTED,
                OP_LOGE(context,
                        "LogSoftmaxGrad: rank[%ld] invalid, must be in (0, %d]",
                        rank, MAX_RANK_SUPPORTED),
                return ge::GRAPH_FAILED);

    // ---------- 读取 dim/axis 属性 ----------
    auto *attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const int64_t *dimPtr = attrs->GetAttrPointer<int64_t>(ATTR_DIM_INDEX);
    int64_t dimVal = (dimPtr != nullptr) ? *dimPtr : -1;  // 默认 -1（最后一维）
    axis = NormalizeAxis(dimVal, rank);
    OP_CHECK_IF(axis < 0 || axis >= rank,
                OP_LOGE(context,
                        "LogSoftmaxGrad: normalized axis[%ld] out of range [0, %ld)",
                        axis, rank),
                return ge::GRAPH_FAILED);

    // ---------- 计算 outer/axis/inner ----------
    int64_t outer = 0;
    int64_t axisLen = 0;
    int64_t inner = 0;
    std::tie(outer, axisLen, inner) = ComputeOuterAxisInner(originShape, axis);

    // 计算 totalElems / totalSlices（= outer * inner）
    int64_t tmp = SafeMul(outer, axisLen);
    tmp = SafeMul(tmp, inner);
    OP_CHECK_IF(tmp < 0,
                OP_LOGE(context, "LogSoftmaxGrad: SafeMul overflow when computing totalElems"),
                return ge::GRAPH_FAILED);
    totalElems = tmp;

    int64_t slices = SafeMul(outer, inner);
    OP_CHECK_IF(slices < 0,
                OP_LOGE(context, "LogSoftmaxGrad: SafeMul overflow when computing totalSlices"),
                return ge::GRAPH_FAILED);
    totalSlices = slices;

    outerSize = outer;
    axisSize  = axisLen;
    innerSize = inner;

    // ---------- dtype ----------
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {
        ge::DT_FLOAT16,
        ge::DT_FLOAT,
        ge::DT_BF16
    };
    OP_CHECK_IF(supportedDtype.count(dataType) == 0,
                OP_LOGE(context, "LogSoftmaxGrad: unsupported dtype %d", static_cast<int32_t>(dataType)),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}


// ========== Workspace 信息 ==========

static ge::graphStatus GetWorkspaceSize(gert::TilingContext *context)
{
    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    // 当前 AscendC kernel 未用到 GM workspace，设置为 0
    workspaceSizes[0] = WORKSPACE_SIZE_BYTES;
    return ge::GRAPH_SUCCESS;
}


// ========== 主 Tiling 函数 ==========

static ge::graphStatus LogSoftmaxGradTilingFunc(gert::TilingContext *context)
{
    // 1. 获取 UB / coreNum：
    //    - 优先使用 compileInfo（Template Tiling 推荐）
    //    - 如果 compileInfo 为空，则回退到运行时平台信息
    uint64_t ubSize = 0;
    int64_t coreNum = 0;

    auto *compileInfo =
        reinterpret_cast<const LogSoftmaxGradCompileInfo *>(context->GetCompileInfo());
    if (compileInfo != nullptr &&
        compileInfo->ubSize > 0 &&
        compileInfo->totalCoreNum > 0) {
        ubSize  = static_cast<uint64_t>(compileInfo->ubSize);
        coreNum = compileInfo->totalCoreNum;
        OP_LOGI(context,
                "LogSoftmaxGradTiling: use compileInfo, ubSize=%lu coreNum=%ld",
                ubSize, coreNum);
    } else {
        OP_LOGI(context,
                "LogSoftmaxGradTiling: compileInfo empty, fallback to runtime PlatformInfo.");
        OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "LogSoftmaxGrad: GetPlatformInfo failed"),
                    return ge::GRAPH_FAILED);
    }

    // 2. shape + axis + dtype
    int64_t outerSize   = 0;
    int64_t axisSize    = 0;
    int64_t innerSize   = 0;
    int64_t totalElems  = 0;
    int64_t totalSlices = 0;
    int64_t axis        = -1;
    ge::DataType dataType = ge::DT_UNDEFINED;

    OP_CHECK_IF(
        GetShapeAttrsInfo(context,
                          outerSize, axisSize, innerSize,
                          totalElems, totalSlices,
                          axis, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "LogSoftmaxGrad: GetShapeAttrsInfo failed"),
        return ge::GRAPH_FAILED);

    // 3. workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "LogSoftmaxGrad: GetWorkspaceSize failed"),
                return ge::GRAPH_FAILED);

    // 4. 计算 tileSize / needCoreNum
    int32_t elemSize = GetSizeByDataType(dataType); // 来自 util/math_util.h
    // UB 里每个元素大致需要：gy(T) + y(T) + gy(fp32) + y(fp32)
    int64_t bytesPerElem = 2LL * elemSize + 2LL * static_cast<int64_t>(sizeof(float));
    OP_CHECK_IF(bytesPerElem <= 0,
                OP_LOGE(context, "LogSoftmaxGrad: bytesPerElem invalid"),
                return ge::GRAPH_FAILED);

    int64_t ubCap = static_cast<int64_t>(ubSize / bytesPerElem);
    if (ubCap <= 0) {
        ubCap = 1;
    }

    int32_t tileSize = ChooseTileSize(axisSize, innerSize, ubCap);
    if (tileSize <= 0) {
        tileSize = 1;
    }

    // needCoreNum: 不超过 totalSlices，也不超过物理 core 数
    int64_t needCoreNum = coreNum;
    if (needCoreNum <= 0) {
        needCoreNum = 1;
    }
    if (totalSlices > 0 && needCoreNum > totalSlices) {
        needCoreNum = totalSlices;
    }

    // 5. 写入 tiling data（标准 C++ struct）
    auto *tiling = context->GetTilingData<LogSoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(LogSoftmaxGradTilingData), 0,
                         sizeof(LogSoftmaxGradTilingData)) != EOK,
                OP_LOGE(context, "LogSoftmaxGrad: memset_s tiling data failed"),
                return ge::GRAPH_FAILED);

    tiling->outerSize   = outerSize;
    tiling->axisSize    = axisSize;
    tiling->innerSize   = innerSize;
    tiling->totalElems  = totalElems;
    tiling->needCoreNum = needCoreNum;
    tiling->tileSize    = tileSize;

    OP_LOGI(context,
            "LogSoftmaxGradTiling: outer=%ld axis=%ld inner=%ld slices=%ld "
            "tile=%d coreNum=%ld",
            outerSize, axisSize, innerSize, totalSlices,
            tileSize, needCoreNum);

    // 6. blockDim + tilingKey
    uint32_t blockDim = 1;
    if (needCoreNum > 0) {
        blockDim = static_cast<uint32_t>(needCoreNum);
        if (blockDim > BLOCK_DIM_HARD_CAP) {
            blockDim = BLOCK_DIM_HARD_CAP;
        }
    } else {
        blockDim = BLOCK_DIM_FALLBACK;
    }
    context->SetBlockDim(blockDim);

    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP16);
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(LOG_SOFTMAX_GRAD_TPL_SCH_MODE_FP32);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(LOG_SOFTMAX_GRAD_TPL_SCH_MODE_BF16);
    } else {
        OP_LOGE(context, "LogSoftmaxGrad: unsupported dtype when setting tilingKey");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}


// ========== TilingParse（仅用于离线生成 compileInfo，可为空实现） ==========

static ge::graphStatus TilingParseForLogSoftmaxGrad(gert::TilingParseContext *context)
{
    // 1. 拿到编译期的 CompileInfo 指针（由框架分配内存）
    auto *compileInfo = context->GetCompiledInfo<LogSoftmaxGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    // 2. 获取平台信息
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0,
                OP_LOGE(context, "LogSoftmaxGrad TilingParse: coreNum[%ld] invalid", coreNum),
                return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0,
                OP_LOGE(context, "LogSoftmaxGrad TilingParse: ubSize is 0"),
                return ge::GRAPH_FAILED);

    compileInfo->totalCoreNum = coreNum;
    compileInfo->ubSize       = static_cast<int64_t>(ubSize);

    OP_LOGI(context,
            "LogSoftmaxGrad TilingParse: coreNum=%ld ubSize=%lu",
            coreNum, ubSize);

    return ge::GRAPH_SUCCESS;
}
// static ge::graphStatus TilingParseForLogSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context)
// {
//     return ge::GRAPH_SUCCESS;
// }


// 注册 tiling（名字 LogSoftmaxGrad 要和 op proto 里保持一致）
IMPL_OP_OPTILING(LogSoftmaxGrad)
    .Tiling(LogSoftmaxGradTilingFunc)
    .TilingParse<LogSoftmaxGradCompileInfo>(TilingParseForLogSoftmaxGrad);

} // namespace optiling
