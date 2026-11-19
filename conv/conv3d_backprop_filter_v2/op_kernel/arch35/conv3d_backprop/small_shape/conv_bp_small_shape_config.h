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
 * \file conv_bp_small_shape_config.h
 * \brief 小shape模板配置与上下文。准入（host侧保证）：group=1/stride_h/w∈{1,2}/
 *        pad_u/d/l/r∈{0,1}/stride_d=1/pad_f=pad_b=0/dilation=1、
 *        batch*dout*ho*wo<=65536、fp16/bf16、x/dedy/y均为NCDHW、每核单基本块(totalCnt<=coreNum)、
 *        baseN为hk*wk*16整倍（保证singleCoreN==baseN，核内无n/m子块迭代）。
 *        stride/pad语义（对照通用路径）：B侧(fmap)按im2col窗提取，load3d strideH/W=stride、
 *        padList[0/1]=padLeft/padRight、padList[2]=批首上方越界行数（top pad）、padList[3]=255
 *        （bottom pad兼容值）；GM仅搬窗覆盖的有效行（pad行不搬，由fmatrix填0）。
 *        D方向（2D场景）：stride_d=1/pad=0下din=oIdx+dkIdx∈[0,di)恒成立，无pad平面跳过。
 */

#ifndef CONV_BP_SMALL_SHAPE_CONFIG_H
#define CONV_BP_SMALL_SHAPE_CONFIG_H

#include "basic_api/kernel_basic_intf.h"

namespace BpSmallShape {

constexpr uint32_t SS_C0 = 16; // fp16/bf16通道对齐
// 核间切K策略（与host侧DoStreamKTiling产出的streamkType一致，经tilingData下发）
constexpr uint32_t SS_STREAMK_BATCHDOUT = 1; // 切batch*dout轴：核j算bd段[j*singleCoreBatchDout,+len)，K全量
constexpr uint32_t SS_STREAMK_HWOUT = 2;     // 切H轴：核j算K段[j*singleCoreK,+len)（wo对齐），bd全量
// 小块mmad需补PIPE_M同步的阈值（M*N < 2560），与通用路径MMAD_THRESHOLD一致
constexpr uint32_t SS_MMAD_BARRIER_THRESHOLD = 2560;
// load3d pad_bottom兼容值（与通用路径一致；本模板pad全0，窗口不越界）
constexpr uint8_t SS_PAD_BOTTOM_COMPAT = 255;
// 缓冲深度上限（tiling pbuffer取值DB_OFF=1/DB_ON=2）
constexpr uint32_t SS_MAX_DB = 2;
// 驻留批K长上界（uint16防御：nValue/dstNzC0Stride为uint16，Ceil(x,16)*16须≤65535）
constexpr uint32_t SS_BATCH_K_MAX = 65520;

struct SmallShapeConfig {
    // NCDHW shape
    uint32_t batch;
    uint32_t cout;
    uint32_t cin;
    uint32_t dout;
    uint32_t ho;
    uint32_t wo;
    uint32_t di;
    uint32_t hi;
    uint32_t wi;
    uint32_t dk;
    uint32_t hk;
    uint32_t wk;
    // stride/pad（host准入：stride_h/w∈{1,2}、pad_u/d/l/r∈{0,1}、D向stride_d=1/pad_f=pad_b=0
    // （D向din=oIdx+dkIdx恒在界内，无pad平面跳过）、dilation恒1）
    uint32_t strideH;
    uint32_t strideW;
    uint32_t padUp;
    uint32_t padDown;
    uint32_t padLeft;
    uint32_t padRight;
    // 基本块：singleCoreM==baseM、singleCoreN==baseN（host准入保证），K按baseK分块
    uint32_t baseM;
    uint32_t baseK;
    uint32_t baseN;
    uint32_t coreNum; // = totalCnt = blockDim，每核恰好一个基本块
    // 驻留深度（直传dwTiling）：L1集一次装载min(stepKa,stepKb)个baseK分块（多块驻留批装载）
    uint32_t stepKa;
    uint32_t stepKb;
    // 核间切K分核参数（kSplit2Core=true时消费；host由DoStreamKTiling产出并经tilingData下发）：
    //   streamkType=BATCHDOUT：本核bd段长基数singleCoreBatchDout=Ceil(bd/2)，K(howo)全量
    //   streamkType=HWOUT：本核K段长基数singleCoreK=Ceil(ho/2)*wo（wo对齐），bd全量
    uint32_t streamkType;
    uint32_t singleCoreBatchDout;
    uint32_t singleCoreK;
    // 缓冲开关（直传dwTiling，取值DB_OFF=1/DB_ON=2）：
    //   al1Pbuffer/bl1Pbuffer驱动L1缓冲集乒乓、al0Pbuffer/bl0Pbuffer驱动L0A/L0B半区乒乓、
    //   cl0Pbuffer驱动L0C视图分半（本模板单子块全量累加+块尾单次搬出，无乒乓对象）
    uint32_t al1Pbuffer;
    uint32_t bl1Pbuffer;
    uint32_t cl0Pbuffer;
    uint32_t al0Pbuffer;
    uint32_t bl0Pbuffer;
};

// 三模块（LoadIn/MmadCompute/StoreOut）共享的精简上下文，由串联类一次派生
template <typename SrcT>
struct SmallShapeCtx {
    // 量纲（Init派生）
    uint32_t hwK;  // hk*wk
    uint32_t dhwK; // dk*hwK
    uint32_t howo; // ho*wo（单轮K全长）
    uint32_t dhwO; // dout*ho*wo（dedy相邻cout步长）
    uint32_t dhwI; // di*hi*wi（fmap相邻cin步长）
    uint32_t hwI;  // hi*wi（fmap相邻din步长）
    uint32_t kIter;
    uint32_t residencyK; // 驻留批K长上界 = min(stepKa,stepKb)*baseK，clamp至[baseK, min(SS_BATCH_K_MAX,howo)]
    // 核间切K（kSplit2Core）：本核K区间[kOffset, kOffset+kLenTotal)、bd区间[bdStart, bdStart+bdLenTotal)；
    // 不切时kOffset=0/kLenTotal=howo/bdStart=0/bdLenTotal=batch*dout
    uint32_t kOffset;
    uint32_t kLenTotal;
    uint32_t bdStart;
    uint32_t bdLenTotal;
    // 本核基本块
    uint32_t mLen;    // cout段长（尾核取尾值）
    uint32_t nLen;    // cin*hwK段长
    uint32_t ciSlice; // nLen/hwK
    uint64_t yBase;   // y NCDHW块基址
    // GM与L1/L0视图（l1a/l1b指向当前缓冲集、l0a/l0b指向当前半区，由串联类按乒乓切换）
    GlobalTensor<SrcT> dyGm;
    GlobalTensor<SrcT> fmapGm;
    GlobalTensor<float> yGm;
    LocalTensor<SrcT> l1a;
    LocalTensor<SrcT> l1b;
    LocalTensor<SrcT> l0a;
    LocalTensor<SrcT> l0b;
    LocalTensor<float> l0c;
    SmallShapeConfig cfg;
};

__aicore__ inline uint32_t CeilDivU64(uint64_t a, uint32_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

// 批B(fmap)侧H方向窗口（对照通用路径CalB1HiCopyParams，dilation=1）：
// 批覆盖ho行[srcHo, srcHo+hoRows)，窗口在fmap上跨hiSpan行（含上下pad）；
// GM仅搬有效行[srcHi, srcHi+hiCopyLen)，上方padUpLocal行与下方越界行由load3d fmatrix填0
// （padList[2]=padUpLocal、padList[3]=255），LoadIn与MmadCompute按同参调用保证l1H一致
struct B1HiWindow {
    uint32_t srcHi;      // GM起始行（>=0，上方pad行已扣除）
    uint32_t hiCopyLen;  // 实搬行数（<=0时整批窗口全pad，贡献为0可整批跳过）
    uint32_t padUpLocal; // 窗口上方pad行数（load3d padList[2]）
};

__aicore__ inline B1HiWindow CalB1HiWindow(const SmallShapeConfig& cfg, uint32_t bStart, uint32_t bKLen)
{
    const uint32_t srcHo = bStart / cfg.wo;
    const uint32_t hoRows = (bKLen - 1) / cfg.wo + 1;
    const int32_t hiGm = static_cast<int32_t>(srcHo) * static_cast<int32_t>(cfg.strideH) -
                         static_cast<int32_t>(cfg.padUp);
    B1HiWindow w;
    w.padUpLocal = (hiGm < 0) ? static_cast<uint32_t>(-hiGm) : 0;
    w.srcHi = (hiGm > 0) ? static_cast<uint32_t>(hiGm) : 0;
    const uint32_t hiSpan = (hoRows - 1) * cfg.strideH + cfg.hk; // 含上pad的窗口总行数
    uint32_t copyLen = hiSpan - w.padUpLocal;
    const int32_t hiRemain = static_cast<int32_t>(cfg.hi) - static_cast<int32_t>(w.srcHi);
    if (hiRemain < static_cast<int32_t>(copyLen)) {
        copyLen = (hiRemain > 0) ? static_cast<uint32_t>(hiRemain) : 0; // 下方越界行为bottom pad
    }
    w.hiCopyLen = copyLen;
    return w;
}

// 当前K分块长度
__aicore__ inline uint32_t ChunkKLen(const SmallShapeConfig& cfg, uint32_t k)
{
    const uint32_t kStart = k * cfg.baseK;
    const uint32_t howo = cfg.ho * cfg.wo;
    return (kStart + cfg.baseK <= howo) ? cfg.baseK : (howo - kStart);
}

// 驻留批长度（bStart为批首K起点，residencyK为批长上界，kEnd为本核K区间终点=kOffset+kLenTotal）
__aicore__ inline uint32_t BatchKLen(uint32_t residencyK, uint32_t bStart, uint32_t kEnd)
{
    return (bStart + residencyK <= kEnd) ? residencyK : (kEnd - bStart);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_CONFIG_H
