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
 * \file adaptive_avg_pool2d_grad_axes_fields.h
 * \brief AdaptiveAvgPool2DGrad big/small kernel 共用的轴索引与窗口成员字段。
 */

#ifndef ADAPTIVE_AVG_POOL2D_GRAD_AXES_FIELDS_H_
#define ADAPTIVE_AVG_POOL2D_GRAD_AXES_FIELDS_H_

#include <cstdint>

namespace AdaptiveAvgPool2dGradOp {

/*
 * 功能：2D 自适应平均池化反向 big/small kernel 共用的轴索引、窗口起止与派生偏移字段。
 * 说明：wGradInputAligned_ 在 big/small 两侧默认值不同，保留在派生类。
 */
class AdaptiveAvgPool2dGradAxesFields {
protected:
    uint32_t blockIdx_ = 0;
    int64_t highAxisActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t hGradInputActual_ = 0;
    int64_t wGradInputActual_ = 0;
    int64_t gradInputPlaneSize_ = 0;
    int64_t highAxisGradInputOffset_ = 0;
    int64_t hAxisGradInputOffset_ = 0;
    int64_t wAxisGradInputOffset_ = 0;
    int64_t hStLeftCornerIdx_ = 0;
    int64_t wStLeftCornerIdx_ = 0;
    int64_t hEndRightCornerIdx_ = 0;
    int64_t wEndRightCornerIdx_ = 0;
};

} // namespace AdaptiveAvgPool2dGradOp

#endif // ADAPTIVE_AVG_POOL2D_GRAD_AXES_FIELDS_H_
