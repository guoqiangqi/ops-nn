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
 * \file median_custom_tiling.cpp
 * \brief MedianCustom 算子 tiling：计算 batch/redLen/mid/dtype/nSeg + 核切分 + workspace
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "examples/median_custom/op_kernel/median_custom_tiling_data.h"
#include "examples/median_custom/op_kernel/median_custom_tiling_key.h"

namespace optiling {

static const gert::Shape g_vec_1_shape = {1};

struct MedianCustomCompileInfo {};

inline const gert::Shape &EnsureNotScalar(const gert::Shape &in_shape) {
  if (in_shape.IsScalar()) { return g_vec_1_shape; }
  return in_shape;
}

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

static ge::graphStatus MedianCustomTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto xs = EnsureNotScalar(inputX->GetStorageShape());
    int64_t numel = xs.GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    int64_t dt;
    switch (dataType) {
        case ge::DT_FLOAT16: dt = 0; break;
        case ge::DT_FLOAT:   dt = 1; break;
        case ge::DT_INT32:   dt = 2; break;
        case ge::DT_BF16:    dt = 3; break;
        case ge::DT_INT64:   dt = 4; break;
        default: OP_LOGE(context, "invalid dtype"); return ge::GRAPH_FAILED;
    }

    int dn = xs.GetDimNum();
    int64_t redLen = dn > 0 ? xs.GetDim(dn - 1) : 1; if (redLen <= 0) redLen = 1;
    int64_t batch = numel / redLen;

    MedianCustomTilingData* tiling = context->GetTilingData<MedianCustomTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(MedianCustomTilingData), 0, sizeof(MedianCustomTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->batch = batch;
    tiling->redLen = redLen;
    tiling->mid = (redLen - 1) / 2;
    tiling->dtype = dt;
    tiling->nSeg = 0;

    const int64_t MAXCORE = coreNum;
    bool fp = (dt == 0 || dt == 1 || dt == 3);
    int64_t cores;
    if (fp && redLen > 8192 && batch > 0) {
        if (redLen <= 24576) {                                  // BigSel：单核整行常驻 UB + 向量化二分计数（快）
            tiling->nSeg = 0;
            cores = batch < MAXCORE ? batch : MAXCORE;
        } else if (batch == 1) {                                // 单行大N：BigSort 多核分段排序+选择（正确，~0.5x 保底）
            int64_t minSeg = (redLen + 8191) / 8192;
            int64_t nSeg = (redLen + 2047) / 2048;
            if (nSeg < minSeg) nSeg = minSeg;
            if (nSeg > MAXCORE) nSeg = MAXCORE;
            tiling->nSeg = nSeg;
            cores = nSeg;
        } else {                                                // 多行大N：BigSel→Big 每行（正确，~0.5x 保底）
            tiling->nSeg = 0;
            cores = batch < MAXCORE ? batch : MAXCORE;
        }
    } else {
        cores = batch < 8 ? (batch == 0 ? 1 : batch) : 8;
        if (redLen > 8192 && batch < 8 && dt != 4) cores = 8;
    }
    if (cores < 1) cores = 1;
    context->SetBlockDim(cores);

    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 32ull * 1024 * 1024 + (size_t)numel * 32;            // 16MB 系统保留 + BigSort 有序 pair 余量

    context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForMedianCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MedianCustom).Tiling(MedianCustomTilingFunc).TilingParse<MedianCustomCompileInfo>(TilingParseForMedianCustom);
} // namespace optiling
