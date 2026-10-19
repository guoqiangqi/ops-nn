/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv2d_demo_tiling_data.h
 * \brief Conv2DDemo TilingData 结构体定义（plain C++ struct，host 与 kernel 共享）。
 *        host 侧经 context->GetTilingData<Conv2DDemoTilingData>() 直写，
 *        kernel 侧经 GET_TILING_DATA_WITH_STRUCT 读取，两端布局必须保持一致。
 */

#ifndef _CONV2D_DEMO_TILING_DATA_H_
#define _CONV2D_DEMO_TILING_DATA_H_

#include <stdint.h>

struct TConv2DDemoTiling {
    uint64_t singleCoreBatch = 0; // 单core上Batch的大小
    uint64_t hoL0 = 0;            // L0上Ho切块大小（mCut = hout*wout）
    uint64_t woL0 = 0;            // L0上Wo切块大小（未使用，固定0）
    uint64_t kL0 = 0;             // L0上k方向切块大小
    uint64_t nL0 = 0;             // L0上n方向切块大小
    uint64_t kAL1 = 0;            // AL1的K方向切块大小，为kL0的倍数
    uint64_t kBL1 = 0;            // BL1的K方向切块大小，为kL0的倍数
    uint32_t strideH = 0;         // 算子属性：stride、dilation、pad
    uint32_t strideW = 0;
    uint32_t dilationH = 0;
    uint32_t dilationW = 0;
    uint32_t padTop = 0;
    uint32_t padBottom = 0;
    uint32_t padLeft = 0;
    uint32_t padRight = 0;
};

struct Conv2DDemoRunInfo {
    uint64_t batch = 0;
    uint64_t cin = 0;
    uint64_t hin = 0;
    uint64_t win = 0;
    uint64_t cout = 0;
    uint64_t kh = 0;
    uint64_t kw = 0;
    uint64_t hout = 0;
    uint64_t wout = 0;
    uint64_t batchDim = 0;
    uint64_t nDim = 0;
    uint8_t hasBias = 0;
};

struct Conv2DDemoTilingData {
    TConv2DDemoTiling conv2dApiDemoTiling;
    Conv2DDemoRunInfo conv2dDemoRunInfo;
};
#endif // _CONV2D_DEMO_TILING_DATA_H_
