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
 * HAND-BUILT MIRROR. This is not generated; it duplicates, field for field and
 * in declaration order, the BEGIN_TILING_DATA_DEF block in
 * conv/fused_conv2d/op_host/fused_conv2d_tiling.h:
 *
 *     cin, hin, win, cout1, cout2, ho2, wo2, chunkTotal, chunksPerCore, blockDim
 *
 * all uint32_t. If a field is added, moved or retyped there, mirror it here.
 *
 * Why hand-written rather than generated: cmake/ut.cmake's AddOpTestCase force-
 * includes ${UT_DIR}/${opName}_tiling_def.h when it exists and only otherwise
 * falls back to generating a header out of the freshly built tiling .so. The
 * hand-written form is what conv2d_v2's kernel UT does, and it makes this test
 * hermetic: the SAME struct definition is used to fill the blob in the test and
 * to decode it in the kernel, so the two cannot disagree about layout, and the
 * test does not depend on the host tiling UT (or the tiling codegen script)
 * having run first.
 *
 * The kernel only reads chunksPerCore and chunkTotal; the rest is carried so
 * the byte layout matches the real tiling data.
 */

#ifndef _GE_FUSED_CONV2D_TILING_H_
#define _GE_FUSED_CONV2D_TILING_H_

#include "securec.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)

struct FusedConv2dTilingData {
    uint32_t cin = 0;
    uint32_t hin = 0;
    uint32_t win = 0;
    uint32_t cout1 = 0;
    uint32_t cout2 = 0;
    uint32_t ho2 = 0;
    uint32_t wo2 = 0;
    uint32_t chunkTotal = 0;    // number of output row-chunks
    uint32_t chunksPerCore = 0; // ceil(chunkTotal / blockDim)
    uint32_t blockDim = 0;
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
