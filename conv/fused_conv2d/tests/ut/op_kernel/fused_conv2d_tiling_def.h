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
 * \file fused_conv2d_tiling_def.h
 * \brief hand-built mirror of optiling::FusedConv2dTilingData for the kernel UT
 *
 * HAND-BUILT MIRROR。这不是生成的：它逐字段、按声明顺序复制
 * conv/fused_conv2d/op_host/fused_conv2d_tiling.h 里的 BEGIN_TILING_DATA_DEF。
 * **那边加、删、挪、改类型，这边必须同步。**
 *
 * 为什么手写而不是生成：cmake/ut.cmake 的 AddOpTestCase 在
 * ${UT_DIR}/${opName}_tiling_def.h 存在时强制包含它，不存在才去用刚编出来的
 * tiling .so 生成一份。手写这条是 conv2d_v2 的 kernel UT 的做法，好处是自洽 ——
 * 填 blob 和解 blob 用的是同一个结构体定义，两边不可能对布局有分歧，而且这个
 * 测试不依赖 host tiling UT（或 tiling 代码生成脚本）先跑过。
 */

#ifndef _GE_FUSED_CONV2D_TILING_H_
#define _GE_FUSED_CONV2D_TILING_H_

#include "securec.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)

struct FusedConv2dTilingData {
    // ---- FusedConv2dShape::Params ----
    uint32_t batch = 0;
    uint32_t cin = 0;
    uint32_t hin = 0;
    uint32_t win = 0;
    uint32_t cout1 = 0;
    uint32_t cout2 = 0;
    uint32_t kh = 0;
    uint32_t kw = 0;
    uint32_t stride1 = 0;
    uint32_t stride2 = 0;
    uint32_t padH1 = 0;
    uint32_t padW1 = 0;
    uint32_t padH2 = 0;
    uint32_t padW2 = 0;
    uint32_t elemBytes = 0; // 2 = fp16 定点，1 = int8 量化
    // ---- tiling 的决定 ----
    uint32_t hb = 0;            // 一个 band 出多少行 conv2 输出
    uint32_t chunkTotal = 0;    // batch * (ho2 / hb)
    uint32_t chunksPerCore = 0; // ceil(chunkTotal / blockDim)
    uint32_t blockDim = 0;
    // ---- 逐层的量化配置 ----
    uint32_t fixedShift1 = 0; // 定点定标：mmad 用原值，fixpipe/BT 用 58-它
    uint32_t fixedShift2 = 0;
    uint32_t hasBias1 = 0; // bias 可选：0 = 不带，首条 mmad 用 cmatrixInitVal 清零
    uint32_t hasBias2 = 0;
    uint32_t relu1 = 0; // fixpipe 的 reluEn
    uint32_t relu2 = 0;
    uint32_t quantScale1 = 0; // int8 通路的标量重量化系数（float 的位型）
    uint32_t quantScale2 = 0;
};

#pragma pack()

inline void InitTilingData(uint8_t* tiling, FusedConv2dTilingData* constData)
{
    if (constData != nullptr && tiling != nullptr) {
        memcpy_s(constData, sizeof(FusedConv2dTilingData), tiling, sizeof(FusedConv2dTilingData));
    }
}

#define GET_TILING_DATA(tilingData, tilingArg) \
    FusedConv2dTilingData tilingData;          \
    InitTilingData(tilingArg, &tilingData)

#endif // _GE_FUSED_CONV2D_TILING_H_
