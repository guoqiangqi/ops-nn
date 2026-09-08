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
 * MIRROR of optiling::FusedConv2dTilingData。几何那 56 个字段**不是手抄的**：
 * 它们和 op_host/fused_conv2d_tiling.h、和 tiling 的下发、和 kernel 的解包，
 * 四处都由共用头里的 FC2D_FLAT_FIELDS 展开，漏一个或错一个名字都编不过。
 * 剩下的 9 个（blockDim 和量化配置）仍然是手抄的，那边加删挪要同步。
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
// 几何字段的唯一清单。
#include "../../../op_kernel/fused_conv2d_shape.h"

#pragma pack(1)

struct FusedConv2dTilingData {
    // ---- host 算好的几何。顺序由 FC2D_FLAT_FIELDS 定，和 tiling 结构体一致 ----
#define FC2D_DECL_FIELD(member, name) uint32_t name = 0;
    FC2D_FLAT_FIELDS(FC2D_DECL_FIELD)
#undef FC2D_DECL_FIELD
    // ---- 分核 ----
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
