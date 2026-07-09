/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file dynamic_quant_update_scatter_tiling_data.h
 * \brief DynamicQuantUpdateScatter arch35 (Ascend950) plain tiling-data struct.
 *
 * arch35 走 regbase 出包路径(host GetTilingData<T> 直写裸 buffer + kernel
 * GET_TILING_DATA_WITH_STRUCT 直读),故用 plain POD。字段名/顺序/类型与 A2 的
 * framework 版 DynamicQuantUpdateScatterTilingData(见 op_host tiling.h 的
 * BEGIN_TILING_DATA_DEF)逐字段一一对应(全部 int64_t),使 arch35 计算头(A2 verbatim)
 * 通过 tilingPtr->field 访问成员无需改动即可复用。参考 apply_adam_w_quant 的
 * arch35 tiling_data 布局。
 */

#ifndef DYNAMIC_QUANT_UPDATE_SCATTER_ARCH35_TILING_DATA_H
#define DYNAMIC_QUANT_UPDATE_SCATTER_ARCH35_TILING_DATA_H

#include <cstdint>

struct DynamicQuantUpdateScatterRegbaseTilingData {
    int64_t coreNum = 0;
    int64_t eachCoreBsNum = 0;
    int64_t lastCoreBsNum = 0;
    int64_t updateAxisShape = 0;
    int64_t srcBsStride = 0;
    int64_t dstBsStride = 0;
    int64_t indexElements = 0;
    int64_t numHead = 0;
    int64_t sizePerHead = 0;
    int64_t dataAxisShape = 0;
    int64_t numOneBlock = 0;
    int64_t innerLoopEle = 0;
    int64_t indicesShapeRank = 0;
    int64_t srcFirBsStride = 0;
    int64_t dstFirSecBsStride = 0;
    int64_t updateDim0 = 0;
    int64_t updateDim1 = 0;
    int64_t varElements = 0;
    int64_t varScalesElements = 0;
    int64_t updatesElements = 0;
    int64_t quantReptNum = 0;
    int64_t varOrigLastDimSize = 0;
    int64_t sizeSrcPerHead = 0;
    int64_t innerLoopFullRpt = 0;
    int64_t innerLoopTimes = 0;
    int64_t innerLoopTail = 0;
    int64_t innerLoopTimesLastCore = 0;
    int64_t innerLoopTailLastCore = 0;
};

#endif // DYNAMIC_QUANT_UPDATE_SCATTER_ARCH35_TILING_DATA_H
