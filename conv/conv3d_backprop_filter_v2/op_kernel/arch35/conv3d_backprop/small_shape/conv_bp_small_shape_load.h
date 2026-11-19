/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_load.h
 * \brief LoadIn模块：GM→L1双条Dn2Nz（MTE2阶段），多块驻留批装载。
 * 布局（NCDHW，dnNum恒1——dk折叠进基本块轴、dilation=1下窗口恒有效）：
 *   A1(dedy)：源 [驻留批bKLen行×cout段]，相邻howo步长1、相邻cout步长dhwO；
 *             NZ目的 [cout16组][Kpad批行][16]，Kpad=Ceil(bKLen,16)*16（与通用kal1_批装载同构）
 *   B1(fmap)：源本轮din平面内 [批窗口hiCopyLen*wi行×ciSlice]，相邻cin步长dhwI；
 *             NZ目的 [ci16组][hw行][16]，与load3d的fmatrix视图[c1g][h][w][c0]一致
 *   B1patch行 = 批窗口跨hiSpan行（stride感知，含hk-1窗尾；见CalB1HiWindow）；
 *             stride/pad下首尾行可能落在pad区，GM仅搬有效行[srcHi, +hiCopyLen)，
 *             上下pad由load3d fmatrix填0（padList[2]=padUpLocal/padList[3]=255）
 *   hiCopyLen==0（整批窗口全pad）时返回false：本批B贡献为0，A装载一并跳过，
 *   由串联类跳过本批Mmad并释放L1集
 *   批内子块j的load2d源偏移/load3d游走由MmadCompute按通用路径kbIdx公式处理
 */

#ifndef CONV_BP_SMALL_SHAPE_LOAD_H
#define CONV_BP_SMALL_SHAPE_LOAD_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// dyRoundOff/fmapRoundOff：本轮(batch,dout)的A/B源基址（含本核m/n/dk块偏移，由串联类计算）
// bStart/bKLen：驻留批K起点与批长（min(residencyK, howo-bStart)）
// 返回false：整批B窗口全pad（hiCopyLen==0），本批贡献为0，调用方跳过Mmad
template <typename SrcT>
__aicore__ inline bool LoadIn(const SmallShapeCtx<SrcT>& ctx, uint64_t dyRoundOff, uint64_t fmapRoundOff,
                              uint32_t bStart, uint32_t bKLen)
{
    // B(fmap)：驻留批窗口跨hiSpan行（一次含hk-1窗尾，摊薄块间窗尾重复搬运）；
    // stride/pad下仅搬有效行，上下pad行由load3d fmatrix填0（见CalB1HiWindow）
    const B1HiWindow win = CalB1HiWindow(ctx.cfg, bStart, bKLen);
    if (win.hiCopyLen == 0) {
        return false;
    }

    // A(dedy)：驻留批[bStart, +bKLen)的howo行 × 本核cout段（一次装载覆盖整批，MTE2命令数÷驻留深度）
    Dn2NzParams aParams = {};
    aParams.dnNum = 1;
    aParams.nValue = bKLen;    // 批howo行数（K方向，w内层连续）
    aParams.dValue = ctx.mLen; // cout段长（NZ内16对齐补齐）
    aParams.srcDValue = ctx.dhwO;
    aParams.dstNzC0Stride = CeilDivU64(bKLen, SS_C0) * SS_C0; // 批Kpad行距
    aParams.dstNzNStride = 1;
    aParams.dstNzMatrixStride = 1;
    DataCopy(ctx.l1a, ctx.dyGm[dyRoundOff + bStart], aParams);

    Dn2NzParams bParams = {};
    bParams.dnNum = 1;
    bParams.nValue = static_cast<uint16_t>(win.hiCopyLen) * ctx.cfg.wi; // 单din平面内hw行（w内层连续）
    bParams.dValue = ctx.ciSlice;                                       // ci段长（NZ内16对齐补齐）
    bParams.srcDValue = ctx.dhwI;
    bParams.srcDnMatrixStride = ctx.hwI;
    bParams.dstNzC0Stride = bParams.nValue;
    bParams.dstNzNStride = 1;
    bParams.dstNzMatrixStride = CeilDivU64(ctx.ciSlice, SS_C0) * bParams.nValue * SS_C0;
    DataCopy(ctx.l1b, ctx.fmapGm[fmapRoundOff + static_cast<uint64_t>(win.srcHi) * ctx.cfg.wi], bParams);
    return true;
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_LOAD_H
