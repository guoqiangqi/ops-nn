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
 * \file swiglu_mx_quant_apt.cpp
 * \brief Kernel entry for SwigluMxQuant operator (ascend950 regbase).
 *
 * TilingKey encoding (4-digit):
 *   Thousands: input dtype (1=fp16, 2=bf16)
 *   Hundreds:  output dtype (0=FP4_E2M1, 1=FP4_E1M2, 2=FP8_E4M3FN, 3=FP8_E5M2)
 *   Tens:      strategy (0=ACT1_AX1, 1=ACT1_AX2, 2=ACT2_AX1, 3=ACT2_AX2)
 *   Ones:      path (0=standard, 1=odd-scale, 4=full-load, 5=full-load+odd-scale)
 *
 * For odd-scale paths (ones=1 or 5), SwigluMxQuantPost is called after the main
 * compute to interleave unpaired scale rows from workspace into mxscale output.
 * Reference: dynamic_mx_quant.cpp Post calling pattern.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "swiglu_mx_quant_struct.h"
#include "arch35/swiglu_mx_quant_regbase.h"

#define FLOAT_OVERFLOW_MODE_CTRL 60

using namespace SwigluMxQuantNs;
using namespace AscendC;

extern "C" __global__ __aicore__ void swiglu_mx_quant(
    GM_ADDR x, GM_ADDR group_index, GM_ADDR y, GM_ADDR mxscale,
    GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }

    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

#if (__NPU_ARCH__ == 3510)
    int64_t oriOverflowMode = AscendC::GetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>();
#endif

    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);

    // ========================================================================
    // FP16 input, FP4_E2M1 output (thousands=1, hundreds=0)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E2M1_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();

    // ========================================================================
    // FP16 input, FP4_E1M2 output (thousands=1, hundreds=1)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP4E1M2_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();

    // ========================================================================
    // FP16 input, FP8_E4M3FN output (thousands=1, hundreds=2)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E4M3_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();

    // ========================================================================
    // FP16 input, FP8_E5M2 output (thousands=1, hundreds=3)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16_FP8E5M2_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<half, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();

    // ========================================================================
    // BF16 input, FP4_E2M1 output (thousands=2, hundreds=0)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E2M1_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();

    // ========================================================================
    // BF16 input, FP4_E1M2 output (thousands=2, hundreds=1)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP4E1M2_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int4b_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();

    // ========================================================================
    // BF16 input, FP8_E4M3FN output (thousands=2, hundreds=2)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E4M3_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();

    // ========================================================================
    // BF16 input, FP8_E5M2 output (thousands=2, hundreds=3)
    // ========================================================================
    // -- ACT1_AX1 (tens=0) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT1_AX2 (tens=1) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT1_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX1 (tens=2) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX1)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX1_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX1_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX1_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    // -- ACT2_AX2 (tens=3) --
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX2)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX2_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX2_FULL)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, mxscale, &tilingData, group_index);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_BF16_FP8E5M2_ACT2_AX2_FULL_ODD)) {
        GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling);
        SwigluMxQuantNs::SwigluMxQuantRegbase<bfloat16_t, int8_t> op;
        op.Init(x, y, mxscale, userWS, &tilingData, group_index);
        op.Process();
        SwigluMxQuantPost postOp;
        postOp.Init(mxscale, userWS, &tilingData);
        postOp.Process();
    }

#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(oriOverflowMode);
#endif
}
