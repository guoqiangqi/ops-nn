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
 * \file adaptive_avg_pool3d_grad_tiling_fields.h
 * \brief AdaptiveAvgPool3DGrad NCDHW big/small kernel 共用的 tiling 成员字段与解析逻辑。
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_TILING_FIELDS_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_TILING_FIELDS_H_

#include <cstdint>

namespace AdaptiveAvgPool3dGradOp {

/*
 * 功能：3D 自适应平均池化反向 NCDHW big/small kernel 共用的 tiling 成员字段与解析。
 * 说明：ParseTilingData 为成员模板，兼容 big/small 两种同名字段的 tiling 结构；
 *       buffer 大小字段与 wGradInputAligned_（两侧默认值不同）保留在派生类。
 */
class AdaptiveAvgPool3dGradNcdhwTilingFields {
public:
    template <typename TilingT>
    __aicore__ inline void ParseTilingData(const TilingT& tilingData)
    {
        dGradInput_ = tilingData.dInput;
        hGradInput_ = tilingData.hInput;
        wGradInput_ = tilingData.wInput;

        dOutput_ = tilingData.dOutput;
        hOutput_ = tilingData.hOutput;
        wOutput_ = tilingData.wOutput;

        highAxisInner_ = tilingData.highAxisInner;
        highAxisTail_ = tilingData.highAxisTail;
        highAxisOuter_ = tilingData.highAxisOuter;

        dOutputInner_ = tilingData.dOutputInner;
        dOutputTail_ = tilingData.dOutputTail;
        dOutputOuter_ = tilingData.dOutputOuter;

        hOutputInner_ = tilingData.hOutputInner;
        hOutputTail_ = tilingData.hOutputTail;
        hOutputOuter_ = tilingData.hOutputOuter;

        wOutputInner_ = tilingData.wOutputInner;
        wOutputTail_ = tilingData.wOutputTail;
        wOutputOuter_ = tilingData.wOutputOuter;

        normalCoreProcessNum_ = tilingData.normalCoreProcessNum;
        tailCoreProcessNum_ = tilingData.tailCoreProcessNum;
        usedCoreNum_ = tilingData.usedCoreNum;
    }

protected:
    uint32_t blockIdx_ = 0;

    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t dGradInput_ = 1;
    int64_t hGradInput_ = 1;
    int64_t wGradInput_ = 1;

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;

    int64_t dOutputInner_ = 1;
    int64_t dOutputTail_ = 1;
    int64_t dOutputOuter_ = 1;
    int64_t dOutputActual_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;
    int64_t hOutputActual_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;

    int64_t hGradInputActual_ = 0;
    int64_t dGradInputActual_ = 0;
    int64_t wGradInputActual_ = 0;

    int64_t gradInputPlaneSize_ = 0;

    int64_t highAxisGradInputOffset_ = 0;
    int64_t hAxisGradInputOffset_ = 0;
    int64_t dAxisGradInputOffset_ = 0;
    int64_t wAxisGradInputOffset_ = 0;
};

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_TILING_FIELDS_H_
