/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms of conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool2d_w_vector.h
 * \brief WVector template: vectorize along W (NO transpose). Targets small-C + large-W
 *        downsampling with small H-kernel (H-upsampling), e.g. 000257:
 *        fp16 C=5 hIn=5 wIn=1830 -> hOut=67 wOut=90 (kernelHMax<=2, kernelWMax~21).
 *
 *        Unlike the C-vectorized family (SmallKernel/SplitC/SplitW) which must transpose
 *        [VL,wIn]->[wIn,VL] to make C contiguous (the VNCHWCONV cost), this template keeps
 *        input laid out along W (NCHW W is innermost-contiguous) and never transposes.
 *
 *        Pipeline per block (ncIdx, hoIdx):
 *          1. CopyInputRows: GM[ncNum,hiNum,wIn] -> inputQue (along-W contiguous), NO transpose.
 *          2. for each (nc, hi) row:
 *               PoolRowOnW :沿W对每个wo窗口[wStart,wStart+kW) Load + ReduceSum -> rowSum[wo].
 *               AccumulateHo: 把 rowSum 向量Add到覆盖该hi的所有 outBuf[ho][wo] (kH<=2).
 *          3. CalAvg: outBuf[ho][wo] /= (kernelH[ho]*kernelW[wo]); cast fp32->T; CopyOut.
 *        nc (C=5) is the outer scalar loop; W is the vectorization axis. H is near-free
 *        because kernelHMax<=2 (H-upsampling).
 */

#ifndef ADAPTIVE_AVG_POOL2D_W_VECTOR_H_
#define ADAPTIVE_AVG_POOL2D_W_VECTOR_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool2d_struct.h"

namespace AdaptivePool2dWVectorNamespace {
using namespace AscendC;
using namespace ops;
using namespace AdaptiveAvgPool2dOp;

constexpr static uint32_t UB_BLOCK_SIZE = platform::GetUbBlockSize(); // 32
constexpr static uint32_t V_REG_SIZE = platform::GetVRegSize();       // 256B
constexpr static uint32_t VEC_LEN_F32 = V_REG_SIZE / sizeof(float);   // 64

constexpr AscendC::MicroAPI::CastTrait wvCastTraitI32F32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

struct WVecBlockParam {
    int64_t ncIdx;
    int64_t ncNum;
    int64_t hoIdx;
    int64_t hoNum;
    int64_t hiStart;
    int64_t hiNum;
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
class AdaptiveAvgPool2dWVector {
public:
    __aicore__ inline AdaptiveAvgPool2dWVector(const AdaptivePool2dCommonSplitTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CalBlockPara(int64_t curBlockIdx, WVecBlockParam& bp);
    __aicore__ inline void CalWKernelInfo();
    __aicore__ inline void CopyInputRows(int64_t ncBase, int64_t ncNum, int64_t hiStart, int64_t hiNum);
    __aicore__ inline void ClearOutBuf(int64_t hoNum);
    __aicore__ inline void PoolRowOnW(__ubuf__ T* rowAddr, __ubuf__ float* rowSumAddr);
    __aicore__ inline void AccumulateHo(int64_t hiAbs, int64_t hoGlobalStart, int64_t hoNum,
                                        __ubuf__ float* rowSumAddr);
    __aicore__ inline void CalAvgAndStore(int64_t hoIdx, int64_t hoNum, int64_t ncBase); // single nc

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, 1> inputQue_;   // [ncNum*hiNum, wInAlign] fp16 along-W
    TQue<QuePosition::VECOUT, 1> outQue_;    // fp16 output
    TBuf<QuePosition::VECCALC> rowSumBuf_;   // fp32[wOutAlign] scratch: one hi row's wo-sums
    TBuf<QuePosition::VECCALC> outBuf_;      // fp32[hoNum, wOutAlign] accumulator
    TBuf<QuePosition::VECCALC> hStartBuf_;   // int32[hoNum] H-window start per ho (block-local)
    TBuf<QuePosition::VECCALC> hKerBuf_;     // int32[hoNum] kernelH per ho
    TBuf<QuePosition::VECCALC> wStartBuf_;   // int32[wOut]
    TBuf<QuePosition::VECCALC> wKerSizeBuf_; // int32[wOut]

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    const AdaptivePool2dCommonSplitTilingData* tilingData_;
    int64_t inHW_ = 1;
    int64_t outHW_ = 1;
    int64_t startBlockIdx_ = 0;
    int64_t endBlockIdx_ = 0;
    uint32_t ubAlignNum_ = 0;
    uint32_t wInAlign_ = 0;
    uint32_t wOutAlign_ = 0;
    uint32_t rowWAlign_ = 0; // outBuf/rowSum/wStart/wKerSize 行宽, 按 fp32 VReg(64)对齐, 供向量分段读写
};

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }
    inHW_ = tilingData_->hIn * tilingData_->wIn;
    outHW_ = tilingData_->hOut * tilingData_->wOut;
    ubAlignNum_ = UB_BLOCK_SIZE / sizeof(T);
    wInAlign_ = ops::CeilAlign(static_cast<uint32_t>(tilingData_->wIn), ubAlignNum_);
    wOutAlign_ = ops::CeilAlign(static_cast<uint32_t>(tilingData_->wOut), ubAlignNum_);
    // outBuf/rowSum/wStart/wKerSize 行宽: 按 fp32 VReg(64)对齐, 供向量分段读写 (wOut>64 时多段).
    rowWAlign_ = ops::CeilAlign(wOutAlign_, VEC_LEN_F32);

    int64_t curHandleBlockNum = tilingData_->blockFactor;
    if (GetBlockIdx() == tilingData_->useCoreNum - 1) {
        curHandleBlockNum = tilingData_->blockTail;
    }
    startBlockIdx_ = GetBlockIdx() * tilingData_->blockFactor;
    endBlockIdx_ = startBlockIdx_ + curHandleBlockNum;

    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_->InitBuffer(inputQue_, 1, tilingData_->inputQueSize);
    pipe_->InitBuffer(outQue_, 1, tilingData_->resQue1Size);
    uint64_t rowSumSize = ops::CeilAlign(static_cast<uint64_t>(rowWAlign_) * sizeof(float),
                                         static_cast<uint64_t>(UB_BLOCK_SIZE));
    pipe_->InitBuffer(rowSumBuf_, rowSumSize);
    pipe_->InitBuffer(outBuf_, tilingData_->resQue2Size); // tiling 按 rowWAlign 核算
    uint64_t hoBufSize = ops::CeilAlign(static_cast<uint64_t>(tilingData_->hoFactor) * sizeof(int32_t),
                                        static_cast<uint64_t>(UB_BLOCK_SIZE));
    pipe_->InitBuffer(hStartBuf_, hoBufSize);
    pipe_->InitBuffer(hKerBuf_, hoBufSize);
    uint64_t wBufSize = ops::CeilAlign(static_cast<uint64_t>(rowWAlign_) * sizeof(int32_t),
                                       static_cast<uint64_t>(UB_BLOCK_SIZE));
    pipe_->InitBuffer(wStartBuf_, wBufSize);
    pipe_->InitBuffer(wKerSizeBuf_, wBufSize);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::CalBlockPara(int64_t curBlockIdx, WVecBlockParam& bp)
{
    int64_t hoOuter = tilingData_->hoOuter;
    bp.ncIdx = curBlockIdx / hoOuter;
    bp.ncNum = (bp.ncIdx == (tilingData_->ncOuter - 1)) ? tilingData_->ncTail : tilingData_->ncFactor;
    bp.hoIdx = curBlockIdx % hoOuter;
    bp.hoNum = (bp.hoIdx == (hoOuter - 1)) ? tilingData_->hoTail : tilingData_->hoFactor;

    int64_t hoGlobalStart = bp.hoIdx * tilingData_->hoFactor;
    int64_t hoGlobalEnd = hoGlobalStart + bp.hoNum;
    bp.hiStart = (hoGlobalStart * tilingData_->hIn) / tilingData_->hOut;
    bp.hiNum = ops::Ceil(hoGlobalEnd * tilingData_->hIn, tilingData_->hOut) - bp.hiStart;
    if (bp.hiNum <= 0) {
        bp.hiNum = 1;
    }
}

// wStart[wo]=floor(wo*wIn/wOut), wKerSize[wo]=ceil((wo+1)*wIn/wOut)-wStart[wo]. wo量小, 标量算.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::CalWKernelInfo()
{
    LocalTensor<int32_t> wStartLocal = wStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();
    int64_t wIn = tilingData_->wIn;
    int64_t wOut = tilingData_->wOut;
    for (int64_t wo = 0; wo < static_cast<int64_t>(rowWAlign_); wo++) {
        if (wo < wOut) {
            int64_t s = (wo * wIn) / wOut;
            int64_t e = ops::Ceil((wo + 1) * wIn, wOut);
            wStartAddr[wo] = static_cast<int32_t>(s);
            wKerSizeAddr[wo] = static_cast<int32_t>(e - s);
        } else {
            // padding 区: wKerSize=1 防 CalAvg 向量分段读到 0 divisor (padding 不输出, 仅防 div0).
            wStartAddr[wo] = 0;
            wKerSizeAddr[wo] = 1;
        }
    }
}

// CopyInputRows: GM[ncNum,hiNum,wIn] -> inputQue along-W contiguous. NO transpose.
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::CopyInputRows(int64_t ncBase, int64_t ncNum,
                                                                                  int64_t hiStart, int64_t hiNum)
{
    LocalTensor<T> xLocal = inputQue_.template AllocTensor<T>();
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    // 每个nc内部 hiNum 行连续(GM里hIn行中取hiStart起hiNum行, 行间stride=wIn, blockLen=wIn => srcStride=0).
    // nc 之间跨 inHW. ncNum 小(C方向), 逐 nc 搬.
    for (int64_t n = 0; n < ncNum; n++) {
        // blockCount=hiNum 行; blockLen=wIn(GM行宽); srcStride=0(GM连续行); dstStride 补齐到 wInAlign(UB行宽).
        // dstStride>0 保证 UB 行距=wInAlign(32B对齐), 否则 hiNum>1 时行错位且 Load 基址非对齐.
        DataCopyExtParams p = {static_cast<uint16_t>(hiNum), static_cast<uint32_t>(tilingData_->wIn * sizeof(T)),
                               static_cast<uint32_t>(0),
                               static_cast<uint32_t>((wInAlign_ - static_cast<uint32_t>(tilingData_->wIn)) * sizeof(T)),
                               static_cast<uint32_t>(0)};
        int64_t off = ncBase * inHW_ + n * inHW_ + hiStart * tilingData_->wIn;
        DataCopyPad(xLocal[n * hiNum * wInAlign_], xGm_[off], p, padParams);
    }
    inputQue_.template EnQue(xLocal);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::ClearOutBuf(int64_t hoNum)
{
    LocalTensor<float> outLocal = outBuf_.template Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    uint32_t total = static_cast<uint32_t>(hoNum) * rowWAlign_;
    uint16_t loopSize = ops::CeilDiv(total, VEC_LEN_F32);
    uint32_t remaining = total;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> zeroReg;
        MicroAPI::Duplicate(zeroReg, 0.0f);
        for (uint16_t i = 0; i < loopSize; i++) {
            uint32_t curLen = remaining > VEC_LEN_F32 ? VEC_LEN_F32 : remaining;
            MicroAPI::MaskReg mask = MicroAPI::UpdateMask<float>(curLen);
            MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<float>(i, VEC_LEN_F32);
            MicroAPI::DataCopy(outAddr, zeroReg, offset, mask);
            remaining -= curLen;
        }
    }
}

// PoolRowOnW: 对单行(沿W连续), 每个wo窗口 Load kW个 + ReduceSum -> rowSum[wo].
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::PoolRowOnW(__ubuf__ T* rowAddr,
                                                                                __ubuf__ float* rowSumAddr)
{
    LocalTensor<int32_t> wStartLocal = wStartBuf_.template Get<int32_t>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ int32_t* wStartAddr = (__ubuf__ int32_t*)wStartLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();
    int64_t wOut = tilingData_->wOut;

    uint32_t one = 1U;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> winReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg maskOne = MicroAPI::UpdateMask<float>(one); // lane0
        for (uint16_t wo = 0; wo < static_cast<uint16_t>(wOut); wo++) {
            int32_t kW = wKerSizeAddr[wo];
            uint32_t cnt = static_cast<uint32_t>(kW > static_cast<int32_t>(VEC_LEN_F32) ? VEC_LEN_F32 : kW);
            MicroAPI::MaskReg maskKW = MicroAPI::UpdateMask<float>(cnt);
            // 沿W连续Load kW个(fp16->fp32), 从 rowAddr+wStart.
            ops::LoadOneTensorForDtypeT<T>(rowAddr, winReg, maskKW, static_cast<uint32_t>(wStartAddr[wo]));
            MicroAPI::ReduceSum(sumReg, winReg, maskKW); // 标量和落 lane0
            // mem<-reg 单元素: 固定基址 rowSumAddr + AddrReg offset(wo) + mask(lane0), 避免指针算术非对齐.
            MicroAPI::AddrReg dstOff = MicroAPI::CreateAddrReg<float>(wo, 1U);
            MicroAPI::DataCopy(rowSumAddr, sumReg, dstOff, maskOne);
        }
    }
}

// AccumulateHo: 标量累加 rowSum[wo] 到所有覆盖 hiAbs 的 outBuf[ho][wo].
// ho 的 H 窗口 [hStart,hEnd); 若 hiAbs 在内, outBuf[ho][wo]+=rowSum[wo] (标量逐 wo, 覆盖 wOut>64).
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::AccumulateHo(int64_t hiAbs, int64_t hoGlobalStart,
                                                                                  int64_t hoNum,
                                                                                  __ubuf__ float* rowSumAddr)
{
    LocalTensor<float> outLocal = outBuf_.template Get<float>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    int64_t hIn = tilingData_->hIn;
    int64_t hOut = tilingData_->hOut;
    uint16_t segs = ops::CeilDiv(rowWAlign_, VEC_LEN_F32);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::RegTensor<float> accReg;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        for (uint16_t ho = 0; ho < static_cast<uint16_t>(hoNum); ho++) {
            int64_t hoGlobal = hoGlobalStart + static_cast<int64_t>(ho);
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t hEnd = ops::Ceil((hoGlobal + 1) * hIn, hOut);
            if (hiAbs >= hStart && hiAbs < hEnd) {
                // 沿 wo 分段(每段 VEC_LEN_F32), rowWAlign 已按 64 对齐 -> 指针 32B 对齐安全.
                // 全 V 域 (ClearOutBuf/PoolRowOnW/AccumulateHo/CalAvg 都在 V), 无需跨域同步.
                uint32_t baseOff = static_cast<uint32_t>(ho) * rowWAlign_;
                for (uint16_t s = 0; s < segs; s++) {
                    uint32_t segOff = static_cast<uint32_t>(s) * VEC_LEN_F32;
                    MicroAPI::DataCopy(accReg, outAddr + baseOff + segOff);
                    MicroAPI::DataCopy(sumReg, rowSumAddr + segOff);
                    MicroAPI::Add(accReg, accReg, sumReg, maskAll);
                    MicroAPI::DataCopy(outAddr + baseOff + segOff, accReg, maskAll);
                }
            }
        }
    }
}

// CalAvgAndStore: outBuf[ho][wo]/=(kernelH[ho]*kernelW[wo]); cast->T; EnQue outQue; CopyOut (single nc).
template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::CalAvgAndStore(int64_t hoIdx, int64_t hoNum,
                                                                                   int64_t ncBase)
{
    LocalTensor<float> outLocal = outBuf_.template Get<float>();
    LocalTensor<int32_t> wKerSizeLocal = wKerSizeBuf_.template Get<int32_t>();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();
    __ubuf__ int32_t* wKerSizeAddr = (__ubuf__ int32_t*)wKerSizeLocal.GetPhyAddr();
    int64_t hIn = tilingData_->hIn;
    int64_t hOut = tilingData_->hOut;
    int64_t wOut = tilingData_->wOut;
    int64_t hoGlobalStart = hoIdx * tilingData_->hoFactor;

    // 向量分段 Div: outBuf[ho][seg] /= (kernelH * wKerSize[seg]). 全 V 域 (AccumulateHo 也在 V), 无需跨域同步.
    uint16_t segs = ops::CeilDiv(rowWAlign_, VEC_LEN_F32);
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> outReg;
        MicroAPI::RegTensor<int32_t> kerReg;
        MicroAPI::RegTensor<float> divisorReg;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskI32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
        for (uint16_t ho = 0; ho < static_cast<uint16_t>(hoNum); ho++) {
            int64_t hoGlobal = hoGlobalStart + static_cast<int64_t>(ho);
            int64_t hStart = (hoGlobal * hIn) / hOut;
            int64_t kernelH = ops::Ceil((hoGlobal + 1) * hIn, hOut) - hStart;
            uint32_t baseOff = static_cast<uint32_t>(ho) * rowWAlign_;
            for (uint16_t s = 0; s < segs; s++) {
                uint32_t segOff = static_cast<uint32_t>(s) * VEC_LEN_F32;
                MicroAPI::DataCopy(outReg, outAddr + baseOff + segOff);
                MicroAPI::DataCopy(kerReg, wKerSizeAddr + segOff);
                MicroAPI::Cast<float, int32_t, wvCastTraitI32F32>(divisorReg, kerReg, maskI32);
                MicroAPI::Muls(divisorReg, divisorReg, static_cast<float>(kernelH), maskAll);
                MicroAPI::Div(outReg, outReg, divisorReg, maskAll);
                MicroAPI::DataCopy(outAddr + baseOff + segOff, outReg, maskAll);
            }
        }
    }

    // cast fp32 -> T, EnQue outQue
    LocalTensor<T> outT = outQue_.template AllocTensor<T>();
    if constexpr (IsSameType<T, half>::value) {
        Cast(outT, outLocal, RoundMode::CAST_NONE, hoNum * rowWAlign_);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        Cast(outT, outLocal, RoundMode::CAST_RINT, hoNum * rowWAlign_);
    } else {
        Cast(outT, outLocal, RoundMode::CAST_NONE, hoNum * rowWAlign_);
    }
    outQue_.template EnQue(outT);
    LocalTensor<T> res = outQue_.template DeQue<T>();

    // CopyOut: 逐ho写 wOut 个到 GM[ncBase, hoGlobal, :] (单nc, NCHW).
    DataCopyExtParams valueParams = {1, static_cast<uint32_t>(tilingData_->wOut * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    for (int64_t ho = 0; ho < hoNum; ho++) {
        int64_t hoGlobal = hoGlobalStart + ho;
        int64_t yOff = ncBase * outHW_ + hoGlobal * tilingData_->wOut;
        DataCopyPad(yGm_[yOff], res[ho * rowWAlign_], valueParams, padParams);
    }
    outQue_.template FreeTensor(res);
}

template <typename T, typename ID_T, const uint32_t NC_FACTOR>
__aicore__ inline void AdaptiveAvgPool2dWVector<T, ID_T, NC_FACTOR>::Process()
{
    if (GetBlockIdx() >= tilingData_->useCoreNum) {
        return;
    }
    if (startBlockIdx_ >= endBlockIdx_) {
        return;
    }

    for (int64_t curIdx = startBlockIdx_; curIdx < endBlockIdx_; curIdx++) {
        WVecBlockParam bp;
        CalBlockPara(curIdx, bp);
        CalWKernelInfo();

        int64_t ncBase = bp.ncIdx * tilingData_->ncFactor;
        CopyInputRows(ncBase, bp.ncNum, bp.hiStart, bp.hiNum);
        LocalTensor<T> xLocal = inputQue_.template DeQue<T>();
        __ubuf__ T* xBase = (__ubuf__ T*)xLocal.GetPhyAddr();

        LocalTensor<float> rowSumLocal = rowSumBuf_.template Get<float>();
        __ubuf__ float* rowSumAddr = (__ubuf__ float*)rowSumLocal.GetPhyAddr();

        int64_t hoGlobalStart = bp.hoIdx * tilingData_->hoFactor;
        // 外层 nc: 每个 nc 独立清零 outBuf 并单独 CopyOut, 避免不同 nc 互相污染.
        for (int64_t n = 0; n < bp.ncNum; n++) {
            ClearOutBuf(bp.hoNum);
            for (int64_t h = 0; h < bp.hiNum; h++) {
                __ubuf__ T* rowAddr = xBase + (n * bp.hiNum + h) * wInAlign_;
                PoolRowOnW(rowAddr, rowSumAddr);
                AccumulateHo(bp.hiStart + h, hoGlobalStart, bp.hoNum, rowSumAddr);
            }
            CalAvgAndStore(bp.hoIdx, bp.hoNum, ncBase + n);
        }
        inputQue_.template FreeTensor(xLocal);
    }
}

} // namespace AdaptivePool2dWVectorNamespace
#endif // ADAPTIVE_AVG_POOL2D_W_VECTOR_H_
