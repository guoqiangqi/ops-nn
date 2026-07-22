/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 类结构:DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE>。CONV_CFG 承载 TilingKey
//   编译期取值(l1PingPong 等),DTYPE 为 fmap/weight/output/bias 统一 dtype(fp16/bf16/fp32)。
// 数据流:AIV 段(权重 NCHW→NZ→BL1)+ AIC 段(fmap GM→AL1→AL0 + Mmad→L0C→Fixpipe→GM)。
//   AIC↔AIV 靠 CrossCoreFlag 同步(AIV 写 BL1 通知 AIC,AIC 用完通知 AIV)。
// 为何不继承 Conv2dBase:depthwise 每组 1 通道,K 维无跨组累加,通用模板的 N 分块/迭代分发/queue 管理都用不到;
// 独立类手写 L1/UB 字节偏移,短路径绕过基类分发层。
// 关键常量:K0_VAL=32/sizeof(DTYPE)(fp16/bf16=16,fp32=8);GN0=GM0=16(M/N 对齐粒度)。
// 生命周期:Init(blockIdx 拆维+L1/UB 布局)→ Process(AIV 权重转换 + AIC 计算输出)。
// ============================================================================

/* !
 * \file conv2d_v2_depthwise_simplify.h
 * \brief
 */

#ifndef CONV2D_V2_DEPTHWISE_SIMPLIFY_H
#define CONV2D_V2_DEPTHWISE_SIMPLIFY_H

#include "kernel_operator.h"
#include "../../common/arch35/conv_config.h"

using namespace AscendC;

constexpr uint32_t GK0_FP16 = 16;
constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint8_t G_CV_ENHANCE_MODE = 4;
constexpr uint8_t G_CV_SYNC_STRIDE = 16;
constexpr uint8_t G_CV_SYNC_ID_MTE3_MTE1 = 0;
constexpr uint8_t G_CV_SYNC_ID_MTE1_MTE3 = 1;
constexpr uint8_t G_NDDMA_LOOP0_INDEX = 0;
constexpr uint8_t G_NDDMA_LOOP1_INDEX = 1;
constexpr uint8_t G_NDDMA_LOOP2_INDEX = 2;
constexpr uint8_t G_NDDMA_DIMS = 3;
constexpr uint16_t G_REG_SIZE = 256;
constexpr uint16_t G_CO0_LOOP_TIMES = 2;
constexpr uint8_t G_NUM_AIV = 2;
constexpr uint8_t G_LOAD3D_PAD_DIMS = 4;
constexpr uint8_t G_LOAD3D_NO_BOTTOM_PAD = 255;
constexpr uint32_t FP32_ONE_BITS = 1065353216UL;

constexpr uint8_t G_MSTEP_OFFSET = 16;
constexpr uint8_t G_POSM_OFFSET = 48;
constexpr uint8_t G_POSK_OFFSET = 32;
constexpr uint8_t G_STRIDEH_OFFSET = 6;
constexpr uint8_t G_KERNELW_OFFSET = 12;
constexpr uint8_t G_KERNELH_OFFSET = 20;
constexpr uint8_t G_KERNELW_HIGHEST_BIT_OFFSET = 36;
constexpr uint8_t G_KERNELH_HIGHEST_BIT_OFFSET = 37;
constexpr uint8_t G_DILATIONW_OFFSET = 28;
constexpr uint8_t G_DILATIONH_OFFSET = 36;
constexpr uint8_t G_CIN_OFFSET = 48;
constexpr uint64_t G_MASK_16 = 0xffff;
constexpr uint64_t G_MASK_8 = 0xff;
constexpr uint64_t G_MASK_6 = 0x3f;
constexpr uint64_t G_NINTH_BIT_MASK = 0x100;

__aicore__ inline uint32_t GCeilDiv(uint32_t a, uint32_t b) { return (b == 0) ? 0 : (a + b - 1) / b; }
__aicore__ inline uint32_t GAlignUp(uint32_t a, uint32_t b) { return GCeilDiv(a, b) * b; }

// 集成路径传 Conv2DV1Param(来自 TilingKey),DefaultConvCfg 仅 standalone 直调用。
// 字段名须与 Conv2DV1Param 一致(l1PingPong 等),否则 CONV_CFG::l1PingPong 编译失败。
// Default CONV_CFG for standalone direct-invoke builds (OPT_GROUP + M_MODE)
struct DefaultConvCfg {
    static constexpr int8_t groupType = 3;   // OPT_GROUP_CONV
    static constexpr int8_t outputOrder = 1; // M_MODE
    static constexpr int8_t fmapTiling = 0;  // FULLLOAD_AL1
    static constexpr int8_t weightTiling = 0; // FULLLOAD_BL1
    static constexpr int8_t l1PingPong = 3;  // ALL_OPEN
    static constexpr int8_t l0PingPong = 3;  // ALL_OPEN
    static constexpr int8_t iterOrder = 0;
    static constexpr int8_t enableSmallChannel = 0;
    static constexpr int8_t weightUbTrans = 0;
    static constexpr int8_t fmapCopyMode = 0;
    static constexpr int8_t innerBatch = 0;
    static constexpr int8_t disContinuous = 0;
};

// 模板:CONV_CFG(配置,l1PingPong 等)+ DTYPE(统一 dtype)。
//   K0_VAL=32/sizeof(DTYPE):K 维对齐粒度(fp16/bf16=16,fp32=8)。
//   AL1_PINGPONG/BL1_PINGPONG:由 l1PingPong 解出,决定缓冲数与 vec 协作方式。
//   L0cT=float:L0C 累加器恒 FP32,Fixpipe 再转回 DTYPE。
//   IndexT:gather 索引位宽(fp16/bf16 用 uint16,fp32 用 uint32)。
template <class CONV_CFG = DefaultConvCfg, typename DTYPE = half, ConvFormat FmapFormat = ConvFormat::NCHW>
class DepthwiseConv2dSimplifiedKernel {
    static constexpr uint32_t K0_VAL = 32 / sizeof(DTYPE);
    static constexpr bool AL1_PINGPONG = (CONV_CFG::l1PingPong == 1 || CONV_CFG::l1PingPong == 3);
    static constexpr bool BL1_PINGPONG = (CONV_CFG::l1PingPong == 2 || CONV_CFG::l1PingPong == 3);
    static constexpr ConvFormat aFormat = FmapFormat;

    using L0cT = float;
    using IndexT = typename std::conditional<sizeof(DTYPE) == 2, uint16_t, uint32_t>::type;

public:
    __aicore__ inline DepthwiseConv2dSimplifiedKernel() : tiling_(nullptr) {}
    __aicore__ inline ~DepthwiseConv2dSimplifiedKernel() {}
    // Init with global kTiling (direct-invoke mode)
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y);
    // Init with runtime tiling pointer (ops-nn integration)
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                const Conv2DTilingData* tiling);
    __aicore__ inline const Conv2DTilingData& Tiling() const { return *tiling_; }
    __aicore__ inline void Process();

private:
    __aicore__ inline void SetupGroup(uint32_t g);
    __aicore__ inline void SetIndex();
    __aicore__ inline void TransNCHW2NZ();
    __aicore__ inline void LoadAL1(uint16_t l1BufId, uint32_t mGlobal, uint32_t curMAL1);
    __aicore__ inline void ComputeL0(LocalTensor<DTYPE>& al1, LocalTensor<DTYPE>& bl1,
                                      uint32_t mGlobal, uint32_t curMAL1,
                                      uint32_t nIter, uint32_t curN, uint32_t kTotal);
    __aicore__ inline void DoLoadAL0(LocalTensor<DTYPE>& al1, LocalTensor<DTYPE>& al0,
                                      uint32_t posM, uint32_t kOff,
                                      uint32_t mVal, uint32_t mAlign, uint32_t curK);
    __aicore__ inline void DoLoadBL0(LocalTensor<DTYPE>& bl0, LocalTensor<DTYPE>& bl1,
                                      uint32_t nOff, uint32_t kOff,
                                      uint32_t curN, uint32_t curK);
    __aicore__ inline void DoMmad(LocalTensor<L0cT>& cl0, LocalTensor<DTYPE>& al0, LocalTensor<DTYPE>& bl0,
                                    uint32_t curM, uint32_t curN, uint32_t curK, bool isFirst, bool useBias);
    __aicore__ inline void DoCopyOut(LocalTensor<L0cT>& cl0, uint32_t mGlobal, uint32_t nStart,
                                      uint32_t curM, uint32_t curN, uint32_t mAligned);

    const Conv2DTilingData* tiling_;  // points to &kTiling (default) or runtime ptr
    bool coreActive_ = false;
    bool isVec0_ = false;
    uint32_t batchIdx_, groupIdx_, mIdxStart_, actualM_, enlargeActual_;
    uint32_t cinAligned_, orgWin_, orgWo_;
    uint64_t fmBatchStride_, outBatchStride_, fmGroupOff_, filterGroupOff_, outGroupOff_, biasGroupOff_;
    uint32_t hiLoadStart_, curHiLoadL1_, padTopL1_, padBottomL1_;
    uint32_t nzBufElems_, kTotal_, kUbSize_;
    uint32_t groupOptIter_;      // current groupOpt iteration index
    uint32_t vecId_;             // 0 for vec0, 1 for vec1 (even for AIC)
    uint16_t l0cPP = 0;

    uint32_t al1HalfSize_;
    uint32_t bl1BaseBytes_;
    uint32_t bl1HalfBytes_;

    uint32_t ubNdOffBytes_;
    uint32_t ubNzOffBytes_;
    uint32_t ubIndexOffBytes_;

    uint32_t biasL1OffBytes_;
    bool enableBias_;

    uint64_t load3dXt_;
    uint64_t load3dXmTmp_;

    GlobalTensor<DTYPE> fmapGm_;
    GlobalTensor<DTYPE> filterGm_;
    GlobalTensor<DTYPE> biasGm_;
    GlobalTensor<DTYPE> outputGm_;

    GM_ADDR rawX_;
    GM_ADDR rawFilter_;
    GM_ADDR rawBias_;
    GM_ADDR rawY_;
};

template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::Init(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
    const Conv2DTilingData* tiling)
{
    tiling_ = tiling;
    Init(x, filter, bias, y);
}

// 流程:
// ① 区分 AIC/AIV 算 blockIdx+vecId;
// ② blockIdx 拆 batch/group/mDim;
// ③ M 切分算 mIdxStart_/actualM_;
// ④ 算 L1(AL1/BL1/bias 三段)与 UB(ND/NZ/index 三段)字节布局;
// ⑤ HF32 寄存器设置;⑥ AIV 额外算 UB 偏移。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::Init(
    GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y)
{
    const auto& t = Tiling();
    uint32_t blockIdx;
    if ASCEND_IS_AIV {
        int64_t taskRation = GetTaskRation();
        int64_t rawIdx = GetBlockIdx();
        blockIdx = static_cast<uint32_t>(rawIdx / taskRation);
        isVec0_ = (rawIdx % taskRation == 0);
        vecId_ = static_cast<uint32_t>(rawIdx % taskRation);
    } else {
        blockIdx = GetBlockIdx();
        vecId_ = 0;
    }
    if (blockIdx >= (t.batchDim * t.groupDim * t.nDim * t.hoDim * t.woDim)) {
        coreActive_ = false;
        return;
    }

    uint32_t groupTimesHo = t.groupDim * t.hoDim;
    batchIdx_ = blockIdx / groupTimesHo;
    uint32_t rem = blockIdx % groupTimesHo;
    uint32_t groupBlockIdx = rem / t.hoDim;
    groupIdx_ = groupBlockIdx * t.singleCoreGroupOpt;
    uint32_t mDimIdx = rem % t.hoDim;

    if (batchIdx_ >= t.batchDim || groupIdx_ >= t.groupOpt) {
        coreActive_ = false;
        return;
    }

    uint32_t totalM = static_cast<uint32_t>(t.hout * t.wout);
    uint32_t maxMPerCore = GAlignUp(GCeilDiv(totalM, t.hoDim), GM0);
    mIdxStart_ = mDimIdx * maxMPerCore;
    if (mIdxStart_ >= totalM) {
        coreActive_ = false;
        return;
    }
    actualM_ = maxMPerCore;
    if (mIdxStart_ + actualM_ > totalM) actualM_ = totalM - mIdxStart_;

    coreActive_ = true;
    cinAligned_ = GAlignUp(t.cinOpt, K0_VAL);
    orgWin_ = static_cast<uint32_t>(t.win);
    orgWo_ = static_cast<uint32_t>(t.wout);
    rawX_ = x;
    rawFilter_ = filter;
    rawBias_ = bias;
    rawY_ = y;
    groupOptIter_ = 0;


    //
    uint64_t hwIn = static_cast<uint64_t>(t.hin) * t.win;
    uint64_t hwOut = static_cast<uint64_t>(t.hout) * t.wout;
    fmBatchStride_ = t.cin * hwIn;
    outBatchStride_ = t.cout * hwOut;

    uint32_t khkw = t.kh * t.kw;
    kUbSize_ = cinAligned_ * khkw;
    kTotal_ = kUbSize_;
    uint32_t K1 = GCeilDiv(kTotal_, K0_VAL); // 优化分组的输入通道Ci方向有K1个C0 = 16 分型
    uint32_t N1 = GCeilDiv(t.coutOpt, GN0); // 优化分组的N0对齐
    nzBufElems_ = K1 * N1 * GN0 * K0_VAL;

    // L1 buffers: both AIC and AIV allocate in same order/size for address agreement
    uint32_t hiAL1 = t.aL1SpaceSize / (orgWin_ * cinAligned_ * sizeof(DTYPE));
    if (hiAL1 == 0) hiAL1 = 1;
    uint32_t al1Size = hiAL1 * orgWin_ * cinAligned_;
    al1HalfSize_ = al1Size;
    uint32_t al1BufCount = AL1_PINGPONG ? 2 : 1;
    bl1BaseBytes_ = al1BufCount * al1Size * sizeof(DTYPE);
    bl1HalfBytes_ = nzBufElems_ * sizeof(DTYPE);

    // Bias buffer in L1 (placed after BL1 ping-pong area, A1 position)
    uint32_t bl1BufCount = BL1_PINGPONG ? 2 : 1;
    uint32_t afterBl1 = bl1BaseBytes_ + bl1BufCount * bl1HalfBytes_;
    biasL1OffBytes_ = GAlignUp(afterBl1, BLOCK_BYTES);
    enableBias_ = (t.hasBias != 0);

    // HF32 mode: set before any compute
    if (t.hf32Enable) {
        SetHF32Mode(t.hf32Enable);
        SetHF32TransMode(t.hf32TransMode);
    } else {
        SetHF32Mode(0);
        SetHF32TransMode(0);
    }

    // UB buffers: AIV only (vector resources for weight conversion)
    if ASCEND_IS_AIV {
        ubNdOffBytes_ = 0;
        ubNzOffBytes_ = nzBufElems_ * sizeof(DTYPE);
        ubIndexOffBytes_ = ubNzOffBytes_ + nzBufElems_ * sizeof(DTYPE);
    }
}

// enlargeActual_:groups 不能被 enlarge 整除时,最后一组用余数,避免越界读权重。
// depthwise 下 cin/groups==1、cout/groups==1,actualCin=enlargeActual_*1。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::SetupGroup(uint32_t g)
{
    const auto& t = Tiling();
    uint32_t enlargeTail = t.groups % t.enlarge;
    enlargeActual_ = (g == t.groupOpt - 1 && enlargeTail != 0) ? enlargeTail : t.enlarge;

    uint64_t hwIn = static_cast<uint64_t>(t.hin) * t.win;
    uint64_t hwOut = static_cast<uint64_t>(t.hout) * t.wout;
    uint32_t khkw = t.kh * t.kw;

    if constexpr (aFormat == ConvFormat::NHWC) {
        fmGroupOff_ = static_cast<uint64_t>(g) * t.cinOpt;     // NHWC: 重排后的组在通道轴上的偏移(每像素内的通道起点)
        outGroupOff_ = static_cast<uint64_t>(g) * t.coutOpt;   // NHWC: 通道偏移
    } else {
        fmGroupOff_ = static_cast<uint64_t>(g) * t.cinOpt * hwIn;   // NCHW: 块偏移(组通道块连续)
        outGroupOff_ = static_cast<uint64_t>(g) * t.coutOpt * hwOut;
    }
    filterGroupOff_ = static_cast<uint64_t>(g) * t.enlarge * (t.cout / t.groups) * (t.cin / t.groups) * khkw;
    biasGroupOff_ = static_cast<uint64_t>(g) * t.coutOpt;

    uint32_t compactChunkSize = enlargeActual_ * (t.cout / t.groups) * (t.cin / t.groups) * khkw;
    filterGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(rawFilter_) + filterGroupOff_, compactChunkSize);
    biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(rawBias_) + biasGroupOff_, t.coutOpt);

    uint32_t actualCin = enlargeActual_ * (t.cin / t.groups);
    cinAligned_ = GAlignUp(actualCin, K0_VAL);
    kTotal_ = cinAligned_ * khkw;
    kUbSize_ = kTotal_;
}

// 两个独立 if 块(非 if/else):AIC/AIV 变体各取一段,编译期裁剪。
// AIV:BL1 ping-pong 关时 vec1 提前返回、vec0 串行;ping-pong 开时 vec0/vec1 交替认领组。
// AIC:预置 flag → 组循环(batch→M 循环)→ CrossCoreWait BL1 → LoadAL1→ComputeL0 → 组尾通知。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::Process()
{
    const auto& t = Tiling();
    if (!coreActive_) return;

    uint32_t singleGroupOpt = t.singleCoreGroupOpt;

    if ASCEND_IS_AIV {
        // BL1 single buffer: vec1 does not work, only vec0 processes all groups serially
        if constexpr (!BL1_PINGPONG) {
            if (vecId_ != 0) return;
        }

        uint8_t syncBase = 0;
        uint8_t syncMte3Mte1 = syncBase + 0;  // AIV MTE3→AIC MTE1(BL1 就绪)
        uint8_t syncMte1Mte3 = syncBase + 1;  // AIC MTE1→AIV MTE3(BL1 可覆盖)

        for (uint32_t g = 0; g < singleGroupOpt; g++) {
            if constexpr (BL1_PINGPONG) {
                if (vecId_ != (g % G_NUM_AIV)) continue;
            }

            // 本核第g个opt组的全局索引，groupIdx_是由groupBlockIdx * t.singleCoreGroup得到的；
            uint32_t curGroup = groupIdx_ + g;
            if (curGroup >= t.groupOpt) break;
            SetupGroup(curGroup);

            uint32_t bl1Off = BL1_PINGPONG ? vecId_ * bl1HalfBytes_ : 0;
            LocalTensor<DTYPE> bl1(TPosition::B1, bl1BaseBytes_ + bl1Off, nzBufElems_);

            LocalTensor<DTYPE> ubNd(TPosition::VECIN, ubNdOffBytes_, nzBufElems_);
            LocalTensor<DTYPE> ubNz(TPosition::VECIN, ubNzOffBytes_, nzBufElems_);
            uint32_t khkw = t.kh * t.kw;

            Duplicate<DTYPE>(ubNd, static_cast<DTYPE>(0), nzBufElems_);  // V 流水线清零 ND 区

            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);  // V→MTE2:清零完才能搬入
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            uint32_t co1OptP4 = GCeilDiv(t.coutOpt, GN0);           // N 方向小块数
            uint32_t coOptAlignP4 = co1OptP4 * GN0;                  // N 对齐到 GN0
            uint32_t coOptP4 = enlargeActual_ * (t.cout / t.groups); // opt 组输出通道数
            MultiCopyParams<DTYPE, G_NDDMA_DIMS> copyParams;
            if constexpr (aFormat == ConvFormat::NHWC) {
                copyParams.loopInfo.loopSize[G_NDDMA_LOOP0_INDEX] = coOptP4;        // Co+enlarge(内连续)
                copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP0_INDEX] = 1;         // GM 里 Co 连续
                copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP0_INDEX] = 1;         // UB 里也连续放
                // loop1(中): 换 Ci(depthwise Ci=1,循环1次)
                copyParams.loopInfo.loopSize[G_NDDMA_LOOP1_INDEX] = (t.cin / t.groups);  // Ci(=1)
                copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP1_INDEX] = coOptP4;   // GM 换 Ci 跳 coOptP4
                copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP1_INDEX] = coOptAlignP4; // UB 换 Ci 跳 coOptAlign(对齐GN0)
                // loop2(外): 换 khkw
                copyParams.loopInfo.loopSize[G_NDDMA_LOOP2_INDEX] = khkw;           // khkw(外)
                copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP2_INDEX] = coOptP4 * (t.cin / t.groups);  // GM 换 khkw 跳
                copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP2_INDEX] = coOptAlignP4 * cinAligned_;  // UB 换 khkw 跳
            } else {
                uint64_t srcKSize = (t.cin / t.groups) * khkw;      // 每组权重元素数(depthwise: 1*khkw)
                copyParams.loopInfo.loopSize[G_NDDMA_LOOP0_INDEX] = static_cast<uint32_t>(srcKSize);  // 连续搬 srcKSize 个
                copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP0_INDEX] = 1;         // GM 里连续
                copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP0_INDEX] = 1;         // UB 里也连续放
                // loop1(中): 换 Co
                copyParams.loopInfo.loopSize[G_NDDMA_LOOP1_INDEX] = (t.cout / t.groups);  // Co 数(depthwise:1)
                copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP1_INDEX] = srcKSize;  // GM 换 Co 跳 srcKSize
                copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP1_INDEX] = kUbSize_;  // UB 换 Co 跳 kUbSize(留K块空间)
                // loop2(外): 换 enlarge 组
                copyParams.loopInfo.loopSize[G_NDDMA_LOOP2_INDEX] = enlargeActual_; // enlarge 组数
                copyParams.loopInfo.loopSrcStride[G_NDDMA_LOOP2_INDEX] = (t.cout / t.groups) * srcKSize;  // GM 换组跳
                copyParams.loopInfo.loopDstStride[G_NDDMA_LOOP2_INDEX] =
                    (t.cout / t.groups) * kUbSize_ + static_cast<uint32_t>(srcKSize);  // UB 换组跳
            }
            DataCopy<DTYPE, G_NDDMA_DIMS, kDefaultMultiCopyConfig>(ubNd, filterGm_[0], copyParams);

            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);  // MTE3→V:等上轮 MTE3 搬完(ubNz 可重写)
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

            Duplicate<DTYPE>(ubNz, static_cast<DTYPE>(0), nzBufElems_);  // 清零 NZ 区
            SetIndex();                   // 生成 gather 索引表
            TransNCHW2NZ();               // ND→NZ gather 转换(三重循环)

            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);  // V→MTE3:V 写完 ubNz 后 MTE3 才能搬出
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

            bool isFirstForThisVec = (g == vecId_);  // 本 vec 首组(vec0首组g=0, vec1首组g=1)
            if (!isFirstForThisVec) {
                CrossCoreWaitFlag<G_CV_ENHANCE_MODE, PIPE_MTE3>(syncMte1Mte3);  // 等 AIC 用完 BL1
            }

            // MTE3:ubNz → BL1(连续整块搬,因 ubNz 已是目标 NZ 布局)
            uint32_t co1Opt = GCeilDiv(t.coutOpt, GN0);
            DataCopyParams nzCp;
            nzCp.blockCount = static_cast<uint16_t>(kTotal_ / K0_VAL);  // K 方向块数
            nzCp.blockLen = static_cast<uint16_t>(co1Opt * GN0 * K0_VAL * sizeof(DTYPE) / BLOCK_BYTES);  // 每块字节数
            nzCp.srcStride = 0;
            nzCp.dstStride = 0;
            DataCopy(bl1, ubNz, nzCp);    // 执行 UB→BL1
            CrossCoreSetFlag<G_CV_ENHANCE_MODE, PIPE_MTE3>(syncMte3Mte1);  // 通知 AIC:BL1 就绪
        }
    }

    if ASCEND_IS_AIC {
        const uint64_t hwIn  = static_cast<uint64_t>(t.hin) * t.win;
        const uint64_t hwOut = static_cast<uint64_t>(t.hout) * t.wout;
        const uint32_t batchCount = static_cast<uint32_t>(GCeilDiv(t.batch, t.batchDim));
        const uint32_t mAL1   = t.hoL1;
        const uint32_t coutOpt = t.coutOpt;
        const uint32_t cinOpt  = t.cinOpt;
        const uint32_t nL0    = t.nL0;
        const uint32_t groupOpt = t.groupOpt;

        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID6);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID7);
        SetFlag<HardEvent::FIX_M>(EVENT_ID0);
        SetFlag<HardEvent::FIX_M>(EVENT_ID1);
        if (enableBias_) {
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID3);
        }

        uint16_t al1PP = 0;
        for (uint32_t g = 0; g < singleGroupOpt; g++) {
            uint32_t curGroup = groupIdx_ + g;
            if (curGroup >= groupOpt) break;
            SetupGroup(curGroup);

            uint8_t aicSyncBase = BL1_PINGPONG ? (g % G_NUM_AIV) * G_CV_SYNC_STRIDE : 0;

            uint32_t bl1Off = BL1_PINGPONG ? (g % G_NUM_AIV) * bl1HalfBytes_ : 0;
            LocalTensor<DTYPE> bl1(TPosition::B1, bl1BaseBytes_ + bl1Off, nzBufElems_);

            CrossCoreWaitFlag<G_CV_ENHANCE_MODE, PIPE_MTE1>(aicSyncBase);

            for (uint32_t bIter = 0; bIter < batchCount; bIter++) {
                uint32_t realBatch = batchIdx_ * batchCount + bIter;
                if (realBatch >= t.batch) break;
                uint64_t fmBase = static_cast<uint64_t>(realBatch) * fmBatchStride_ + fmGroupOff_;
                uint64_t outBase = static_cast<uint64_t>(realBatch) * outBatchStride_ + outGroupOff_;
                fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(rawX_) + fmBase, cinOpt * hwIn);
                outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DTYPE*>(rawY_) + outBase, coutOpt * hwOut);

                for (uint32_t mAL1Iter = 0; mAL1Iter < actualM_; mAL1Iter += mAL1) {
                    uint32_t curMAL1 = mAL1;
                    if (mAL1Iter + curMAL1 > actualM_) curMAL1 = actualM_ - mAL1Iter;
                    uint32_t mGlobal = mIdxStart_ + mAL1Iter;
                    uint16_t l1BufId = al1PP & 1;

                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1BufId));
                    LoadAL1(l1BufId, mGlobal, curMAL1);
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1BufId));

                    LocalTensor<DTYPE> al1(TPosition::A1, l1BufId * al1HalfSize_ * sizeof(DTYPE), al1HalfSize_);
                    uint32_t curNVal = (enlargeActual_ == t.enlarge) ? coutOpt : enlargeActual_;
                    ComputeL0(al1, bl1, mGlobal, curMAL1, 0, curNVal, kTotal_);
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(l1BufId));
                    if constexpr (AL1_PINGPONG) {
                        al1PP++;
                    }
                }
            }

            uint32_t isLastGroupOff = BL1_PINGPONG ? 2 : 1;
            bool isLastGroup = (g >= singleGroupOpt - isLastGroupOff) || (groupIdx_ + g + 1 >= groupOpt);
            if (!isLastGroup) {
                CrossCoreSetFlag<G_CV_ENHANCE_MODE, PIPE_MTE1>(aicSyncBase + 1);
            }
        }

        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID6);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID7);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID0);
        WaitFlag<HardEvent::FIX_M>(EVENT_ID1);
        if (enableBias_) {
            WaitFlag<HardEvent::M_MTE1>(EVENT_ID3); // bias
        }
    }
}

// 前 K0_VAL 个索引=[0, khkw, 2*khkw, ...](ND 里一个 NZ 小块的 gather 下标);
// 后续组用 Adds +nStride(kUbSize_) 递推。IndexT 位宽随 DTYPE。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::SetIndex()
{
    const auto& t = Tiling();
    LocalTensor<IndexT> indexTensor(TPosition::VECIN, ubIndexOffBytes_, G_REG_SIZE / sizeof(IndexT));
    uint32_t khkw = t.kh * t.kw;
    uint32_t co1Opt = GCeilDiv(t.coutOpt, GN0);
    uint32_t coOptAlign = co1Opt * GN0;
    IndexT curValue = 0;
    uint32_t gatherStep = (aFormat == ConvFormat::NHWC) ? coOptAlign : khkw;
    for (uint8_t idx = 0; idx < K0_VAL; ++idx) {
        indexTensor.SetValue(idx, curValue);
        curValue += static_cast<IndexT>(gatherStep);
    }

    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    __local_mem__ IndexT *indexAddr = (__local_mem__ IndexT *)indexTensor.GetPhyAddr();
    uint16_t repeatTimes = static_cast<uint16_t>(G_REG_SIZE / sizeof(IndexT) / K0_VAL - 1);
    uint8_t dstOffset = K0_VAL;
    uint8_t elesPerRepeat = K0_VAL;
    uint32_t maskL = K0_VAL;
    uint16_t nStride = static_cast<uint16_t>((aFormat == ConvFormat::NHWC) ? 1 : kUbSize_);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<IndexT> indexReg;
        MicroAPI::MaskReg maskReg = MicroAPI::UpdateMask<IndexT>(maskL);
        MicroAPI::DataCopy<IndexT>(indexReg, indexAddr);

        for (uint16_t repeat = 0; repeat < repeatTimes; ++repeat) {
            MicroAPI::Adds<IndexT, IndexT>(indexReg, indexReg, nStride, maskReg);
            MicroAPI::DataCopy<IndexT>(indexAddr + dstOffset, indexReg, maskReg);
            dstOffset += elesPerRepeat;
        }
    }
}

// 对每个 (ci 块, khkw 位置, co 块),用 DataCopyGather 按索引从 ND 取 K0_VAL 个元素到
// 寄存器,再 DataCopy 散写到 NZ 目标位置。src 是 ND 紧凑,dst 是 NZ(K 内层)。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::TransNCHW2NZ()
{
    const auto& t = Tiling();
    LocalTensor<DTYPE> ndTensor(TPosition::VECIN, ubNdOffBytes_, nzBufElems_);
    LocalTensor<IndexT> indexTensor(TPosition::VECIN, ubIndexOffBytes_, G_REG_SIZE / sizeof(IndexT));

    uint32_t khkw = t.kh * t.kw;
    uint32_t co1Opt = GCeilDiv(t.coutOpt, GN0);
    uint32_t coOptAlign = co1Opt * GN0;
    uint16_t coPerReg = GN0 / G_CO0_LOOP_TIMES;
    uint16_t ciLoopTimes = GCeilDiv(cinAligned_, K0_VAL);
    uint16_t coLoopTimes = co1Opt * G_CO0_LOOP_TIMES;
    uint16_t khkwLoopTimes = khkw;
    uint32_t srcCiStride;
    uint32_t srcKhKwStride;
    uint32_t srcCoStride;
    if constexpr (aFormat == ConvFormat::NHWC) {
        srcCiStride = coOptAlign * K0_VAL;
        srcKhKwStride = coOptAlign * cinAligned_;
        srcCoStride = coPerReg;
    } else {
        srcCiStride = khkw * K0_VAL;
        srcKhKwStride = 1;  // khkw 最内连续,stride=1
        srcCoStride = coPerReg * kUbSize_;
    }
    uint32_t dstCiStride = khkw * K0_VAL * coOptAlign;    // dst: 两路径相同
    uint32_t dstKhKwStride = K0_VAL * coOptAlign;
    uint32_t dstCoStride = coPerReg * K0_VAL;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<DTYPE> gatherReg;
        MicroAPI::RegTensor<IndexT> indexReg;
        MicroAPI::MaskReg gatherMaskReg = MicroAPI::CreateMask<DTYPE, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg vstsMaskReg = MicroAPI::CreateMask<DTYPE, MicroAPI::MaskPattern::ALL>();

        __local_mem__ DTYPE *srcAddr = (__local_mem__ DTYPE *)ndTensor.GetPhyAddr();
        LocalTensor<DTYPE> nzTmp(TPosition::VECIN, ubNzOffBytes_, nzBufElems_);
        __local_mem__ DTYPE *dstAddr = (__local_mem__ DTYPE *)nzTmp.GetPhyAddr();
        __local_mem__ IndexT *indexAddr = (__local_mem__ IndexT *)indexTensor.GetPhyAddr();

        MicroAPI::DataCopy<IndexT>(indexReg, indexAddr);

        for (uint16_t ci1OptIndex = 0; ci1OptIndex < ciLoopTimes; ++ci1OptIndex) {
            for (uint16_t khkwIndex = 0; khkwIndex < khkwLoopTimes; ++khkwIndex) {
                for (uint16_t coOptIndex = 0; coOptIndex < coLoopTimes; ++coOptIndex) {
                    uint32_t srcOffset = ci1OptIndex * srcCiStride + khkwIndex * srcKhKwStride + coOptIndex * srcCoStride;  // ND 源偏移
                    uint32_t dstOffset = ci1OptIndex * dstCiStride + khkwIndex * dstKhKwStride +
                                         coOptIndex * dstCoStride;

                    MicroAPI::DataCopyGather<DTYPE, DTYPE, IndexT>(
                        gatherReg, srcAddr + srcOffset, indexReg, gatherMaskReg);

                    MicroAPI::DataCopy<DTYPE>(
                        dstAddr + dstOffset, (MicroAPI::RegTensor<DTYPE> &)gatherReg, vstsMaskReg);
                }
            }
        }
    }
}

// 由 M(=ho*wo)反推 hi 加载区间(只搬有效行),上下 pad 截断;Dn2Nz 做 ND→NZ;
// 末尾设 Load3D FMatrix/Padding + 缓存 load3dXt_(张量描述,常量部分)。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::LoadAL1(
    uint16_t l1BufId, uint32_t mGlobal, uint32_t curMAL1)
{
    const auto& t = Tiling();
    uint32_t hoStart = mGlobal / orgWo_;
    uint32_t hoEnd = (mGlobal + curMAL1 - 1) / orgWo_;
    uint32_t hiStart = hoStart * t.strideH;
    uint32_t hiEnd = hoEnd * t.strideH + t.dilationH * (t.kh - 1);
    uint32_t hiTotal = hiEnd - hiStart + 1;
    padTopL1_ = 0;
    padBottomL1_ = 0;
    curHiLoadL1_ = hiTotal;
    if (hiStart < t.padTop) {
        padTopL1_ = t.padTop - hiStart;
        curHiLoadL1_ -= padTopL1_;
        hiLoadStart_ = 0;
    } else {
        hiLoadStart_ = hiStart - t.padTop;
    }
    uint32_t hinVal = static_cast<uint32_t>(t.hin);
    if (hiEnd >= hinVal + t.padTop) {
        padBottomL1_ = hiEnd - (hinVal + t.padTop) + 1;
        curHiLoadL1_ -= padBottomL1_;
    }

    LocalTensor<DTYPE> al1Dst(TPosition::A1, l1BufId * al1HalfSize_ * sizeof(DTYPE), al1HalfSize_);
    if constexpr (aFormat == ConvFormat::NHWC) {
        Nd2NzParams p;
        p.ndNum = 1;
        p.nValue = curHiLoadL1_ * orgWin_;           // N = 空间位置数(同 NCHW)
        p.dValue = enlargeActual_ * (t.cin / t.groups);  // D = 通道数(同 NCHW)
        p.srcNdMatrixStride = 0;
        p.srcDValue = static_cast<uint32_t>(t.cin);  // ★ NHWC: 空间位置间 stride = cin
        p.dstNzC0Stride = curHiLoadL1_ * orgWin_;    // dst: 与 NCHW 相同(L1 归一化)
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        uint64_t gmOff = static_cast<uint64_t>(hiLoadStart_) * t.win * t.cin;  // ★ 乘 cin
        DataCopy(al1Dst, fmapGm_[gmOff], p);
    } else {
        Dn2NzParams p;
        p.dnNum = 1;
        p.nValue = curHiLoadL1_ * orgWin_;           // N = 加载行数 * win
        p.dValue = enlargeActual_ * (t.cin / t.groups);  // D = 通道数(depthwise: enlargeActual_)
        p.srcDnMatrixStride = 0;
        p.srcDValue = static_cast<uint32_t>(t.hin * t.win);  // NCHW: GM 每通道 stride
        p.dstNzC0Stride = curHiLoadL1_ * orgWin_;
        p.dstNzNStride = 1;
        p.dstNzMatrixStride = 0;
        uint64_t gmOff = static_cast<uint64_t>(hiLoadStart_) * t.win;  // NCHW: 行偏移(不乘 cin)
        DataCopy(al1Dst, fmapGm_[gmOff], p);
    }
    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(l1BufId));

    // Set FMatrix and Padding for Load3D (once per AL1 load)
    uint8_t padList[G_LOAD3D_PAD_DIMS] = {
        (uint8_t)t.padLeft, (uint8_t)t.padRight,
        (uint8_t)padTopL1_, G_LOAD3D_NO_BOTTOM_PAD};
    Load3DSetFMatrixCal(curHiLoadL1_, orgWin_, padList);
    Load3DSetPaddingCal(0);

    // Cache xt_ (constant part of Load3D config1)
    load3dXt_ = ((static_cast<uint64_t>(t.strideW) & G_MASK_6) << 0) |
                ((static_cast<uint64_t>(t.kw) & G_MASK_8) << G_KERNELW_OFFSET) |
                ((static_cast<uint64_t>(t.kh) & G_MASK_8) << G_KERNELH_OFFSET) |
                ((static_cast<uint64_t>(t.strideH) & G_MASK_6) << G_STRIDEH_OFFSET) |
                ((static_cast<uint64_t>(t.kw) & G_NINTH_BIT_MASK) << G_KERNELW_HIGHEST_BIT_OFFSET) |
                ((static_cast<uint64_t>(t.kh) & G_NINTH_BIT_MASK) << G_KERNELH_HIGHEST_BIT_OFFSET) |
                ((static_cast<uint64_t>(t.dilationW) & G_MASK_8) << G_DILATIONW_OFFSET) |
                ((static_cast<uint64_t>(t.dilationH) & G_MASK_8) << G_DILATIONH_OFFSET) |
                ((static_cast<uint64_t>(cinAligned_) & G_MASK_16) << G_CIN_OFFSET);
}

// bias(可选):GM→L1(InitConstValue 清零+DataCopyPad 带 pad)→C2 biasTable,PipeBarrier 顺序敏感。
// M 循环:按 mL0 分块,算 safeMAlign/loadMValue,设 Load3D repeat + 缓存 load3dXmTmp_。
// N 循环:按 nL0 分块,L0C ping-pong。K 循环:按 kL0 累加,首 K 注 bias。
// 末尾 DoCopyOut(Fixpipe)输出。flag:AL0/BL0 用 id 6/7,L0C 用 0/1,bias 用 2/3。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::ComputeL0(
    LocalTensor<DTYPE>& al1, LocalTensor<DTYPE>& bl1, uint32_t mGlobal, uint32_t curMAL1,
    uint32_t nIter, uint32_t curN, uint32_t kTotal)
{
    const auto& t = Tiling();
    const uint32_t mL0   = t.hoL0;
    const uint32_t kL0   = t.kL0;
    const uint32_t nL0   = t.nL0;
    const uint32_t dilH  = t.dilationH;
    const uint32_t dilW  = t.dilationW;
    const uint32_t strH  = t.strideH;
    const uint32_t strW  = t.strideW;

    const uint32_t dilatedKH = (t.kh - 1) * dilH + 1;
    const uint32_t dilatedKW = (t.kw - 1) * dilW + 1;
    const uint32_t virtualH = padTopL1_ + curHiLoadL1_ + padBottomL1_;
    const uint32_t virtualW = t.padLeft + orgWin_ + t.padRight;
    const uint32_t hoLocal = (virtualH >= dilatedKH) ? (virtualH - dilatedKH) / strH + 1 : 0;
    const uint32_t woLocal = (virtualW >= dilatedKW) ? (virtualW - dilatedKW) / strW + 1 : 0;
    const uint32_t maxLocalM = hoLocal * woLocal;


    uint16_t pingPongFlag = 0;
    constexpr uint32_t L0C_HALF = 131072;

    // Load bias: GM→L1 (MTE2) + L1→C2 (MTE1), with sync
    if (enableBias_) {
        constexpr uint32_t BT_SIZE = 64;
        uint32_t btElemNum = GAlignUp(curN * sizeof(float), BT_SIZE) / sizeof(float);

        // GM→L1: MTE2 writes bias to L1
        uint64_t biasByteNum = curN * sizeof(DTYPE);
        LocalTensor<DTYPE> biasL1(TPosition::A1, biasL1OffBytes_, t.coutOpt);
        InitConstValueParams<DTYPE> initParams(
            1, static_cast<uint16_t>(AlignB(curN, GN0) * sizeof(DTYPE) / C0_SIZE), 0, 0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        InitConstValue<DTYPE>(biasL1, initParams);
        PipeBarrier<PIPE_MTE2>();
        DataCopyParams biasCp(1, biasByteNum, 0, 0);
        uint8_t rightPadding = (uint8_t)(AlignB(biasByteNum, C0_SIZE) / sizeof(DTYPE) - curN);
        DataCopyPadParams padParams(true, 0, rightPadding, 0);
        DataCopyPad<DTYPE>(biasL1, biasGm_[0], biasCp, padParams);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID2);

        // L1→C2: MTE1 reads L1, writes biasTable
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
        LocalTensor<L0cT> biasBT(TPosition::C2, 0, btElemNum);
        uint32_t blkCnt = GAlignUp(curN, GN0) * sizeof(DTYPE) / BLOCK_BYTES;
        DataCopyParams cp(1, blkCnt, 0, 0);
        DataCopy(biasBT, biasL1[nIter], cp);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID3);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID3);
    }

    for (uint32_t mL0It = 0; mL0It < curMAL1; mL0It += mL0) {
        uint32_t curML0 = mL0;
        if (mL0It + curML0 > curMAL1) curML0 = curMAL1 - mL0It;
        uint32_t curML0Align = GAlignUp(curML0, GM0);
        uint32_t mL0Pos = mL0It + (mGlobal % orgWo_);
        uint32_t safeMAlign = curML0Align;
        if (mL0Pos + safeMAlign > maxLocalM && maxLocalM > mL0Pos) {
            safeMAlign = GAlignUp(maxLocalM - mL0Pos, GM0);
            if (safeMAlign < GM0) safeMAlign = GM0;
        }
        uint32_t loadMValue = safeMAlign;
        if (mL0Pos + safeMAlign > maxLocalM && maxLocalM > mL0Pos) {
            loadMValue = maxLocalM - mL0Pos;
        }

        // Set Load3D repeat register (once per mL0 block)
        LoadDataRepeatParamWithStride repeatParams = {0, 1, 0, static_cast<uint16_t>(safeMAlign / GM0)};
        SetLoadDataRepeatWithStride(repeatParams);
        // Cache xmTmp (mStep + posM)
        load3dXmTmp_ = ((static_cast<uint64_t>(loadMValue) & G_MASK_16) << G_MSTEP_OFFSET) |
                        ((static_cast<uint64_t>(mL0Pos) & G_MASK_16) << G_POSM_OFFSET);

        for (uint32_t nL0It = 0; nL0It < curN; nL0It += nL0) {
            uint32_t curNL0 = nL0;
            if (nL0It + curNL0 > curN) curNL0 = curN - nL0It;

            uint16_t cl0BufId = l0cPP & 1;
            WaitFlag<HardEvent::FIX_M>(static_cast<event_t>(cl0BufId));
            LocalTensor<L0cT> cl0(TPosition::CO1, cl0BufId * L0C_HALF, L0C_HALF / sizeof(float));

            for (uint32_t kIt = 0; kIt < kTotal; kIt += kL0) {
                uint32_t curK = kL0;
                if (kIt + curK > kTotal) curK = kTotal - kIt;

                constexpr uint32_t L0A_HALF = 32768;
                constexpr uint32_t L0B_HALF = 32768;
                LocalTensor<DTYPE> al0(TPosition::A2, pingPongFlag * L0A_HALF, L0A_HALF / sizeof(DTYPE));
                LocalTensor<DTYPE> bl0(TPosition::B2, pingPongFlag * L0B_HALF, L0B_HALF / sizeof(DTYPE));

                uint16_t mte1Flag = pingPongFlag + 6;
                WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(mte1Flag));

                DoLoadAL0(al1, al0, mL0Pos, kIt, loadMValue, safeMAlign, curK);
                DoLoadBL0(bl0, bl1, nL0It, kIt, curNL0, curK);

                SetFlag<HardEvent::MTE1_M>(static_cast<event_t>(mte1Flag));
                WaitFlag<HardEvent::MTE1_M>(static_cast<event_t>(mte1Flag));

                bool isFirstK = (kIt == 0);
                bool useBias = isFirstK && enableBias_;
                DoMmad(cl0, al0, bl0, safeMAlign, curNL0, curK, isFirstK, useBias);

                SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(mte1Flag));
                pingPongFlag ^= 1;
            }

            SetFlag<HardEvent::M_FIX>(static_cast<event_t>(cl0BufId));
            WaitFlag<HardEvent::M_FIX>(static_cast<event_t>(cl0BufId));
            DoCopyOut(cl0, mGlobal + mL0It, nIter + nL0It, curML0, curNL0, safeMAlign);
            SetFlag<HardEvent::FIX_M>(static_cast<event_t>(cl0BufId));
            l0cPP++;
        }
    }
    if (enableBias_) {
        SetFlag<HardEvent::M_MTE1>(EVENT_ID3); // bias
    }
}

template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::DoLoadAL0(
    LocalTensor<DTYPE>& al1, LocalTensor<DTYPE>& al0, uint32_t posM, uint32_t kOff,
    uint32_t mVal, uint32_t mAlign, uint32_t curK)
{
    const auto& t = Tiling();
    uint64_t posK = kOff;
    uint64_t xm = static_cast<uint64_t>(curK) | (posK << G_POSK_OFFSET) | load3dXmTmp_;
    Load3DBitModeParam param;
    param.SetConfig0(xm);
    param.SetConfig1(load3dXt_);
    LoadData<TPosition::A2, TPosition::A1, DTYPE>(al0, al1, param);
}

template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::DoLoadBL0(
    LocalTensor<DTYPE>& bl0, LocalTensor<DTYPE>& bl1,
    uint32_t nOff, uint32_t kOff, uint32_t curN, uint32_t curK)
{
    const auto& t = Tiling();
    uint32_t kStep = GCeilDiv(curK, K0_VAL);
    uint32_t mStep = GCeilDiv(curN, GN0);
    Load2DBitModeParam param;
    param.SetMStartPosition(nOff / GN0);
    param.SetKStartPosition(kOff / K0_VAL);
    param.SetMStep(static_cast<uint16_t>(mStep));
    param.SetKStep(static_cast<uint16_t>(kStep));
    param.SetSrcStride(static_cast<int32_t>(GCeilDiv(t.coutOpt, GN0)));
    param.SetDstStride(static_cast<uint16_t>(mStep));
    param.SetIfTranspose(false);
    LoadData<TPosition::B2, TPosition::B1, DTYPE>(bl0, bl1, param);
}

template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::DoMmad(
    LocalTensor<L0cT>& cl0, LocalTensor<DTYPE>& al0, LocalTensor<DTYPE>& bl0,
    uint32_t curM, uint32_t curN, uint32_t curK, bool isFirst, bool useBias)
{
    const auto& t = Tiling();
    MmadParams mp;
    mp.m = curM;
    mp.n = curN;
    mp.k = curK;
    mp.cmatrixInitVal = isFirst && !useBias;
    mp.cmatrixSource  = isFirst && useBias;
    mp.unitFlag = false;
    Mmad(cl0, al0, bl0, mp);
}

// quantPre 按 dtype:F322F16(fp16)/F322BF16(bf16)/NoQuant(fp32)。deqScalar=1.0f 位模式(不缩放)。
// srcNzMatrixStride=ceil(curN/16)*ceil(curM/16)(NZ 单矩阵 stride)。输出 COLUMN_MAJOR。
template <class CONV_CFG, typename DTYPE, ConvFormat FmapFormat>
__aicore__ inline void DepthwiseConv2dSimplifiedKernel<CONV_CFG, DTYPE, FmapFormat>::DoCopyOut(
    LocalTensor<L0cT>& cl0, uint32_t mGlobal, uint32_t nStart,
    uint32_t curM, uint32_t curN, uint32_t mAligned)
{
    const auto& t = Tiling();
    uint64_t hwOut = static_cast<uint64_t>(t.hout) * t.wout;
    QuantMode_t quantPre;
    if constexpr (AscendC::IsSameType<DTYPE, bfloat16_t>::value) {
        quantPre = QuantMode_t::F322BF16;
    } else if constexpr (AscendC::IsSameType<DTYPE, half>::value) {
        quantPre = QuantMode_t::F322F16;
    } else {
        quantPre = QuantMode_t::NoQuant;
    }

    if constexpr (aFormat == ConvFormat::NHWC) {
        uint64_t outOff = static_cast<uint64_t>(mGlobal) * t.cout + nStart;  // M 外 N 内
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp;
        fp.nSize = curN;
        fp.mSize = curM;
        fp.srcStride = mAligned;
        fp.dstStride = static_cast<uint32_t>(t.cout);              // NHWC: 行 stride=Cout
        fp.quantPre = quantPre;
        fp.deqScalar = FP32_ONE_BITS;
        fp.reluEn = false;
        fp.params.ndNum = 1;                                        // ndNum(非 dnNum)
        fp.params.srcNdStride = mAligned * curN / GN0;             // srcNdStride(NZ→DN src stride)
        fp.params.dstNdStride = mAligned * t.cout;                 // dstNdStride(DN dst stride)
        // 无 srcNzC0Stride(ROW_MAJOR 不设)
        Fixpipe<DTYPE, L0cT, CFG_ROW_MAJOR>(outputGm_[outOff], cl0, fp);
    } else {
        uint64_t outOff = static_cast<uint64_t>(nStart) * hwOut + mGlobal;  // N 外 M 内
        FixpipeParamsC310<CO2Layout::COLUMN_MAJOR> fp;
        fp.nSize = curN;
        fp.mSize = curM;
        fp.srcStride = mAligned;             // L0C M 方向 stride
        fp.dstStride = static_cast<uint32_t>(hwOut);  // GM N 方向 stride(每行 ho*wo)
        fp.quantPre = quantPre;
        fp.deqScalar = FP32_ONE_BITS;
        fp.reluEn = false;
        fp.params.dnNum = 1;
        fp.params.srcNzMatrixStride = (curN + GN0 - 1) / GN0 * (GAlignUp(curM, GN0) / GN0);  // NZ 单矩阵 stride
        fp.params.dstDnMatrixStride = hwOut;
        fp.params.srcNzC0Stride = 1;
        Fixpipe<DTYPE, L0cT, CFG_COLUMN_MAJOR>(outputGm_[outOff], cl0, fp);
    }
}

#endif
