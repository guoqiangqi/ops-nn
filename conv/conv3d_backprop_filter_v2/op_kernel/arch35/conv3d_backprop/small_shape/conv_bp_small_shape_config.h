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
 * \brief 小shape模板配置与上下文。准入（host侧保证）：group=1、H/W向pad∈{0,1}/stride∈{1,2}
 *        （D向pad=0/stride=1）、dilation=1、batch*dout*ho*wo<=65536、fp16/bf16、x/dedy/y均为NCDHW、
 *        每核单基本块(totalCnt<=coreNum)、baseN为hk*wk*16整倍（核内无n/m子块迭代）。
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
// 确定性归约跨核同步flag（与主模板streamk确定性路径同号：4=全AIC栅栏、8=AIC→AIV定向通知；
// 不与入口InitOutput的VEC_FALG_ID(9)冲突，本模板独占使用）
constexpr uint16_t SS_DET_AIC_BARRIER_FLAG = 4;
constexpr uint16_t SS_DET_AIC_NOTIFY_FLAG = 8;
constexpr uint8_t SS_DET_SYNC_MODE0 = 0;
constexpr uint8_t SS_DET_SYNC_MODE2 = 2;
// 确定性workspace每核slot步长（fp32元素），与主模板CUBE_WORKSPACE口径一致（=L0C/4字节）；
// 小shape准入mLen*nLen<=L0C/4/dbL0C<=该步长，slot内紧凑布局恒不越界
constexpr uint64_t SS_CUBE_WORKSPACE = static_cast<uint64_t>(TOTAL_L0C_SIZE) >> 2;
// AIV归约UB分片上界（fp32元素，单acc+单tmp双缓冲预算<=UB/2）
constexpr uint32_t SS_REDUCE_CHUNK = 16384;
// 确定性归约的最小切核数：N>=SS_DET_WS_CORE_MIN走workspace+AIV归约；
// N==2维持atomic直出（两加数对零基相加可交换，天然逐位确定），host/entry/kernel三方按同一阈值分支
constexpr uint32_t SS_DET_WS_CORE_MIN = 3;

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
    // H/W向卷积步长与pad（host准入：H/W向stride∈{1,2}、pad∈{0,1}；D向pad=0/stride=1、dilation恒1
    // ——dinIdx=oIdx+dkIdx∈[0,di)恒有效，D向无须跳过/偏移逻辑）；padB/padD不直传（经di/hi隐式体现）
    uint32_t strideH;
    uint32_t strideW;
    uint32_t padU;
    uint32_t padL;
    uint32_t padR;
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

// B侧H向窗口装载参数（stride/pad感知，与通用路径CalB1HiCopyParams钳位逻辑一致）：
// 批首输出行srcHo覆盖hoRows个输出行，输入行跨度=(hoRows-1)*strideH+hk
// （与host GetHiCal预算公式一致，L1足迹受tiling stride感知校验约束）；
// 顶部越界钳位为padList[2]虚拟零行，底部越界截断到hi（padList[3]=255虚拟零行补齐）
struct BHWindowParams {
    uint32_t loadRows;   // 实际装载输入行数（顶/底钳位后，≥1由准入保证）
    uint32_t padUpClamp; // padList[2]：顶部虚拟零行数（窗口起始行为负时的钳位量，≤padU）
    uint32_t srcRow;     // GM起始输入行 = max(0, srcHo*strideH - padU)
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
    // 核间切K有效分核数N（kSplit2Core时>=2；不切K时=0）。N=2维持块尾atomic直出（两加数对
    // 零基可交换，逐位确定）；N>=3各核部分和落盘workspace、AIV按固定slot顺序归约（逐位确定）
    uint32_t kSplitCoreNum;
    // GM与L1/L0视图（l1a/l1b指向当前缓冲集、l0a/l0b指向当前半区，由串联类按乒乓切换）
    GlobalTensor<SrcT> dyGm;
    GlobalTensor<SrcT> fmapGm;
    GlobalTensor<float> yGm;
    GlobalTensor<float> wsGm; // 确定性workspace（N>=3时有效；slot=block_idx*SS_CUBE_WORKSPACE）
    LocalTensor<SrcT> l1a;
    LocalTensor<SrcT> l1b;
    LocalTensor<SrcT> l0a;
    LocalTensor<SrcT> l0b;
    LocalTensor<float> l0c;
    // 批级派生（串联类按批计算一次，Load/Mmad共享，替代模块内重复派生）：bStartW为批首列偏移
    // （批首%wo，漂移项）、srcHo/hoRows为批首输出行/批覆盖输出行数、bh为B侧窗口装载参数
    uint32_t bStartW;
    uint32_t srcHo;
    uint32_t hoRows;
    BHWindowParams bh;
    // shape级标量缓存（串联类DeriveBlock一次初始化，模块内仅patch逐批/逐子块变化字段，
    // 消除逐子块重复的除法/结构体重建标量）：
    uint32_t mLen16;  // Ceil(mLen,16)*16（load2d kStep、fixpipe srcNzC0Stride共用口径）
    uint32_t ciSlice16; // Ceil(ciSlice,16)*16（B1装载NZ布局的16填充通道组宽）
    uint32_t nExt;    // load3d N轴结构范围=mmad.n=Ceil(ciSlice,16)*16*hwK
    uint32_t mmadM;   // mLen==1按m0补16后的mmad m
    uint32_t smallMmad; // mmadM*nExt<SS_MMAD_BARRIER_THRESHOLD（小块补PIPE_M同步判据）
    LoadData2DParamsV2 load2d;         // 静态：kStartPosition/mStartPosition/kStep/dstStride/ifTranspose；
                                       // 逐批patch srcStride、逐子块patch mStep
    LoadData3DParamsV2<SrcT> load3d;   // 静态：l1W/padList[0,1,3]/channelSize/kExtension/kStartPt/
                                       // stride/filter等；逐批patch l1H/padList[2]、逐子块patch
                                       // mStartPt/mExtension
    MmadParams mmad;                   // 静态：m/n/unitFlag/kDirectionAlign/cmatrixSource；逐子块patch
                                       // k/cmatrixInitVal
    Dn2NzParams aNz;                   // A侧装载：静态 dnNum/dValue/srcDValue/dstNzNStride/
                                       // dstNzMatrixStride；逐批patch nValue/dstNzC0Stride
    Dn2NzParams bNz;                   // B侧装载：静态 dnNum/dValue/srcDValue/srcDnMatrixStride/
                                       // dstNzNStride；逐批patch nValue/dstNzC0Stride/dstNzMatrixStride
    LoadDataRepeatParamWithStride load3dRepeat; // 全静态：N轴16组数
    SmallShapeConfig cfg;
};

__aicore__ inline uint32_t CeilDivU64(uint64_t a, uint32_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

// 核间切K有效分核数N（host侧DoStreamkByBatchDout/DoStreamkByHWout已将coreStreamK收敛为该值，
// blockDim=usedCoreNum=N*totalCnt，block_idx=N*blockIdx+kCoreIdx——kernel/入口侧与host三方一致）：
//   BATCHDOUT: N = Ceil(batch*dout / singleCoreBatchDout)（bd段恒非空：kIdx<N时kIdx*sCBD<bd）
//   HWOUT:    N = Ceil(ho*wo / singleCoreK)（singleCoreK=Ceil(ho/coreStreamK)*wo为wo对齐段长，
//             K段恒非空）；N=2维持atomic直出，N>=3走workspace确定性归约
__aicore__ inline uint32_t CalStreamkCoreNum(uint32_t streamkType, uint64_t batch, uint64_t dout, uint64_t ho,
                                             uint64_t wo, uint64_t singleCoreBatchDout, uint64_t singleCoreK)
{
    if (streamkType == SS_STREAMK_HWOUT) {
        if (singleCoreK == 0) {
            return 1;
        }
        return static_cast<uint32_t>(CeilDivU64(ho * wo, static_cast<uint32_t>(singleCoreK)));
    }
    if (singleCoreBatchDout == 0) {
        return 1;
    }
    return static_cast<uint32_t>(CeilDivU64(batch * dout, static_cast<uint32_t>(singleCoreBatchDout)));
}

// 驻留批长度（bStart为批首K起点，residencyK为批长上界，kEnd为本核K区间终点=kOffset+kLenTotal）
__aicore__ inline uint32_t BatchKLen(uint32_t residencyK, uint32_t bStart, uint32_t kEnd)
{
    return (bStart + residencyK <= kEnd) ? residencyK : (kEnd - bStart);
}

__aicore__ inline BHWindowParams CalBHWindow(const SmallShapeConfig& cfg, uint32_t srcHo, uint32_t hoRows)
{
    BHWindowParams w = {1, 0, 0};
    const int64_t rowSpan = static_cast<int64_t>((hoRows - 1) * cfg.strideH) + cfg.hk;
    const int64_t rowNeed = static_cast<int64_t>(srcHo) * cfg.strideH - cfg.padU;
    const int64_t rowEndNeed = rowNeed + rowSpan;
    if (rowNeed < 0) {
        w.padUpClamp = static_cast<uint32_t>(-rowNeed);
        w.srcRow = 0;
    } else {
        w.srcRow = static_cast<uint32_t>(rowNeed);
    }
    int64_t rows = rowSpan - w.padUpClamp;
    if (rowEndNeed > static_cast<int64_t>(cfg.hi)) {
        rows -= (rowEndNeed - static_cast<int64_t>(cfg.hi));
    }
    w.loadRows = static_cast<uint32_t>(rows);
    return w;
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_CONFIG_H
