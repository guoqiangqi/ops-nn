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
 * \file conv_bp_small_shape_compute.h
 * \brief MmadCompute模块：L1→L0搬运 + Mmad（L0C全量累加，无GM部分和），驻留批内子块迭代。
 * 参数式（NCDHW/fp16-bf16定-config翻译自通用路径的kbIdx子块公式）：
 *   A1→L0A（LoadData2D转置，对照通用LoadL12L0a fp16非splitW分支）：
 *             kStep=dstStride=Ceil(mLen,16)（M的m0组数，dst侧M组步进）；
 *             srcStride=Ceil(bKLen,16)（源内K行距=批Kpad/16）；
 *             mStep=Ceil(kLen,16)（本次读取的K组数=子块长）；
 *             源偏移=j*baseK*16（子块j行偏移，对照通用srcL12L0aOffset_=(kOffset*k0)*m0）
 *   B1→L0B（LoadData3D单命令，对照通用ExecuteMTE1L0b的kbIdx公式）：
 *             l1H=批窗口行数（与LoadIn实装行数严格一致）、l1W=wi、
 *             channelSize=Ceil(nLen,hk*wk*16)*16、kExtension=N轴结构范围
 *             Ceil(ciSlice,16)*16*hwK（3510 load3d的N轴按[cin16][hkwk][c0]结构单元组织，
 *             与通用路径baseUseN_口径一致；pad通道垃圾列被Mmad消费进L0C，StoreOut按
 *             nSize=ciSlice只写真实列）、kStartPt=0、mStartPt=批首%wo+j*baseK（与通用路径
 *             批首%wo+kbIdx*baseK公式同源的漂移项；串联类LCM(wo,16)批首钳位下漂移为0，
 *             角落场景批按行尾钳位）、mExtension=kLen按16填充
 *             （尾部窗读越l1H进相邻通道组垃圾，只读不写且Mmad k=kLen不消费）；
 *             repeat={0,1,0,Ceil(nExt,16)}（dstStride按N轴16组数步进）
 *   Mmad：m=(mLen==1?16:mLen)（m==1硬件限制需补16，L0C多余列由fixpipe真实mSize截断）、
 *             n=nExt、k=kLen、cmatrixInitVal仅全核首子块为true；小块(m*n<2560)补PIPE_M同步
 * 事件（批首Wait<MTE2_MTE1>由串联类执行一次；l0pp为当前L0半区索引，子块级乒乓）：
 *   装载(j)→[末子块]Set<MTE1_MTE2>(集释放，MTE1队列位于批内全部load之后)→
 *   Set/Wait<MTE1_M>(l0pp)→Mmad(j)→Set<M_MTE1>(l0pp，半区释放)
 */

#ifndef CONV_BP_SMALL_SHAPE_COMPUTE_H
#define CONV_BP_SMALL_SHAPE_COMPUTE_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

// bStart/bKLen：驻留批K起点与批长；j：批内子块序号；nChunk：批内子块数；
// l0pp：当前L0A/L0B半区索引（0/1，子块级乒乓）；l1Set：当前L1集索引（批末释放）；
// isFirstMmad：全核首子块
template <typename SrcT>
__aicore__ inline void MmadCompute(const SmallShapeCtx<SrcT>& ctx, uint32_t bStart, uint32_t bKLen, uint32_t j,
                                   uint32_t nChunk, uint32_t l0pp, uint32_t l1Set, bool& isFirstMmad)
{
    // 子块绝对K起点=bStart+j*baseK；尾界为当前驻留批终点bStart+bKLen（LCM(wo,16)钳位/行尾
    // 钳位使批长非baseK整倍时，批内尾子块必须按批尾收缩，否则load2d/load3d/mmad越批读入
    // A1/B1批数据之外的garbage；末批批尾即本核K区间终点kOffset+kLenTotal，不切K/切K(HWOUT)
    // 均自然覆盖，批首恒对齐的老口径行为不变）
    const uint32_t kStart = bStart + j * ctx.cfg.baseK;
    const uint32_t kEnd = bStart + bKLen;
    const uint32_t kLen = (kStart + ctx.cfg.baseK <= kEnd) ? ctx.cfg.baseK : (kEnd - kStart);
    // 3510 load3d硬约束：mExtension按16填充（垃圾不被Mmad k消费）
    const uint32_t mExt = CeilDivU64(kLen, SS_C0) * SS_C0;
    // N轴结构范围：load3d的N轴（k轴）按[cin16][hkwk][c0]结构单元组织，范围为ciSlice按
    // 16对齐×hwK（与通用路径InitStepNParams的baseUseN_口径一致）；尾n块ciSlice非16整倍时
    // 若按nLen截断会破坏结构单元，tap/通道提取错位导致L0C列内容系统性错位
    const uint32_t nExt = CeilDivU64(ctx.ciSlice, SS_C0) * SS_C0 * ctx.hwK;
    const uint32_t kExt = nExt;
    // mLen==1需按m0补齐（mmad m==1硬件限制）；kStep=Ceil(mLen,16)对补齐前后一致
    const uint32_t mmadM = (ctx.mLen == 1) ? SS_C0 : ctx.mLen;

    // A1→L0A：[cout16组][Kpad批行][16] --按子块偏移转置--> L0A NZ [k16组][m][16]
    LoadData2DParamsV2 load2d = {};
    load2d.mStartPosition = 0;
    load2d.kStartPosition = 0;
    load2d.kStep = CeilDivU64(ctx.mLen, SS_C0);  // M组数
    load2d.dstStride = load2d.kStep;             // dst侧M组步进
    load2d.srcStride = CeilDivU64(bKLen, SS_C0); // 源内K行距=批Kpad/16
    load2d.mStep = CeilDivU64(kLen, SS_C0);      // 本次读取K组数=子块长
    load2d.ifTranspose = 1;
    const uint32_t aSrcOff = j * ctx.cfg.baseK * SS_C0; // 子块源偏移（通用(kOffset*k0)*m0）
    LoadData(ctx.l0a, ctx.l1a[aSrcOff], load2d);

    // B1→L0B：load3d按(hk,wk)窗提取，N轴=ci*hwK展开为[cin16][hkwk][c0]；
    // strided walk（strideW/strideH为硬件原生步进，与通用路径InitParams同源）、
    // padList四向虚拟零填充（与通用路径InitSetFmatrixParams/CalB1HiCopyParams一致：
    // [0]/[1]=padL/padR原始值、[2]=本批顶部钳位量、[3]=255兼容值覆盖底部padD与尾部越界读）
    const uint32_t srcHo = bStart / ctx.cfg.wo;
    const uint32_t hoRows = (bStart % ctx.cfg.wo + bKLen - 1) / ctx.cfg.wo + 1; // 漂移感知（r=0退化原值）
    const BHWindowParams bh = CalBHWindow(ctx.cfg, srcHo, hoRows);
    const uint32_t hkwk16 = ctx.hwK * SS_C0;
    LoadData3DParamsV2<SrcT> load3d = {};
    load3d.l1H = static_cast<uint16_t>(bh.loadRows); // 实装行数（顶/底钳位后，与LoadIn严格一致）
    load3d.l1W = static_cast<uint16_t>(ctx.cfg.wi);
    load3d.padList[0] = static_cast<uint8_t>(ctx.cfg.padL);
    load3d.padList[1] = static_cast<uint8_t>(ctx.cfg.padR);
    load3d.padList[2] = static_cast<uint8_t>(bh.padUpClamp);
    load3d.padList[3] = SS_PAD_BOTTOM_COMPAT;
    load3d.channelSize = CeilDivU64(ctx.nLen, hkwk16) * SS_C0;
    load3d.kExtension = kExt; // N轴结构范围（3510约束）
    load3d.kStartPt = 0;
    load3d.mStartPt = static_cast<uint16_t>((bStart % ctx.cfg.wo) + j * ctx.cfg.baseK); // 批首漂移+子块偏移
    load3d.mExtension = mExt;                                                           // 16填充（3510约束）
    load3d.strideW = static_cast<uint8_t>(ctx.cfg.strideW);                             // W向硬件strided walk
    load3d.strideH = static_cast<uint8_t>(ctx.cfg.strideH);                             // H向硬件strided walk
    load3d.filterW = static_cast<uint8_t>(ctx.cfg.wk);
    load3d.filterH = static_cast<uint8_t>(ctx.cfg.hk);
    load3d.dilationFilterW = 1;
    load3d.dilationFilterH = 1;
    load3d.filterSizeW = false;
    load3d.filterSizeH = false;
    load3d.enTranspose = false;
    load3d.fMatrixCtrl = false;
    LoadDataRepeatParamWithStride repeatParam = {0, 1, 0, static_cast<uint16_t>(CeilDivU64(kExt, SS_C0))};
    SetLoadDataRepeatWithStride(repeatParam);
    LoadDataWithStride(ctx.l0b, ctx.l1b, load3d);

    // 批末释放L1集（MTE1队列语义：位于批内全部load之后，整批读毕可供后续MTE2覆写）
    if (j + 1 == nChunk) {
        SetFlag<HardEvent::MTE1_MTE2>(l1Set);
    }

    SetFlag<HardEvent::MTE1_M>(l0pp);
    WaitFlag<HardEvent::MTE1_M>(l0pp);

    MmadParams mmad = {};
    mmad.m = mmadM;
    mmad.n = nExt; // 结构范围全量累加，pad通道列由StoreOut按nSize=ciSlice截断
    mmad.k = kLen;
    mmad.unitFlag = 0;
    mmad.kDirectionAlign = 0;
    mmad.cmatrixSource = 0;
    mmad.cmatrixInitVal = isFirstMmad;
    Mmad(ctx.l0c, ctx.l0a, ctx.l0b, mmad);
    isFirstMmad = false;
    if (mmadM * nExt < SS_MMAD_BARRIER_THRESHOLD) {
        PipeBarrier<PIPE_M>();
    }

    SetFlag<HardEvent::M_MTE1>(l0pp);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_COMPUTE_H
