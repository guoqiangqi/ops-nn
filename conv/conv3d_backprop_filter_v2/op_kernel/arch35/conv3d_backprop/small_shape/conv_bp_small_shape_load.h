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
 * 布局（NCDHW，dnNum恒1——dk折叠进基本块轴、H/W向pad∈{0,1}/stride∈{1,2}、D向pad=0/stride=1、
 *       dilation=1下D向窗口恒有效）：
 *   A1(dedy)：源 [驻留批bKLen行×cout段]，相邻howo步长1、相邻cout步长dhwO；
 *             NZ目的 [cout16组][Kpad批行][16]，Kpad=Ceil(bKLen,16)*16（与通用kal1_批装载同构）
 *   B1(fmap)：源本轮din平面内 [实装hiCopyLen*wi行×ciSlice]，相邻cin步长dhwI；
 *             NZ目的 [ci16组][hw行][16]，与load3d的fmatrix视图[c1g][h][w][c0]一致
 *   B1patch行 = (批覆盖ho行数-1)*strideH+hk，按CalBHWindow对[0,hi)顶/底钳位
 *   （顶部钳位量为padList[2]虚拟零行、底部截断由padList[3]=255虚拟零行补齐）；
 *   批内子块j的load2d源偏移/load3d游走由MmadCompute按通用路径kbIdx公式处理
 */

#ifndef CONV_BP_SMALL_SHAPE_LOAD_H
#define CONV_BP_SMALL_SHAPE_LOAD_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// dyRoundOff/fmapRoundOff：本轮(batch,dout)的A/B源基址（含本核m/n/dk块偏移，由串联类计算）
// bStart/bKLen：驻留批K起点与批长（min(residencyK, howo-bStart)）
template <typename SrcT>
__aicore__ inline void LoadIn(const SmallShapeCtx<SrcT>& ctx, uint64_t dyRoundOff, uint64_t fmapRoundOff,
                              uint32_t bStart, uint32_t bKLen)
{
    // A(dedy)：驻留批[bStart, +bKLen)的howo行 × 本核cout段（一次装载覆盖整批，MTE2命令数÷驻留深度；
    // dedy按输出位置索引，stride/pad不影响A侧）
    Dn2NzParams aParams = {};
    aParams.dnNum = 1;
    aParams.nValue = bKLen;    // 批howo行数（K方向，w内层连续）
    aParams.dValue = ctx.mLen; // cout段长（NZ内16对齐补齐）
    aParams.srcDValue = ctx.dhwO;
    aParams.dstNzC0Stride = CeilDivU64(bKLen, SS_C0) * SS_C0; // 批Kpad行距
    aParams.dstNzNStride = 1;
    aParams.dstNzMatrixStride = 1;
    DataCopy(ctx.l1a, ctx.dyGm[dyRoundOff + bStart], aParams);

    // B(fmap)：驻留批窗口覆盖的输入行patch（一次含(hk-1)*dilation窗尾，摊薄块间窗尾重复搬运）；
    // H向行跨度=(hoRows-1)*strideH+hk（stride感知），顶部越界钳位为padList[2]虚拟零行、
    // 底部截断到hi（padList[3]=255虚拟零行补齐），实际装载行数与GM起始行由CalBHWindow给出；
    // hoRows为漂移感知的批覆盖输出行数（批首列偏移r=bStart%wo计入，r=0时退化为(bKLen-1)/wo+1）
    const uint32_t srcHo = bStart / ctx.cfg.wo;
    const uint32_t hoRows = (bStart % ctx.cfg.wo + bKLen - 1) / ctx.cfg.wo + 1;
    const BHWindowParams bh = CalBHWindow(ctx.cfg, srcHo, hoRows);
    Dn2NzParams bParams = {};
    bParams.dnNum = 1;
    bParams.nValue = static_cast<uint16_t>(bh.loadRows) * ctx.cfg.wi; // 实装输入行×wi（w内层连续）
    bParams.dValue = ctx.ciSlice;                                     // ci段长（NZ内16对齐补齐）
    bParams.srcDValue = ctx.dhwI;
    bParams.srcDnMatrixStride = ctx.hwI;
    bParams.dstNzC0Stride = bParams.nValue;
    bParams.dstNzNStride = 1;
    bParams.dstNzMatrixStride = CeilDivU64(ctx.ciSlice, SS_C0) * bParams.nValue * SS_C0;
    DataCopy(ctx.l1b, ctx.fmapGm[fmapRoundOff + static_cast<uint64_t>(bh.srcRow) * ctx.cfg.wi], bParams);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_LOAD_H
