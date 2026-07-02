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
 * \file adaptive_avg_pool3d_transpose_c.h
 * \brief AdaptiveAvgPool3d C-axis transpose regbase template (TPL_MODE_3)
 *        NCDHW input, core-split on N*outD*outH*outW, UB-split on C
 *        Per output point: CopyIn -> Transpose C to last -> ReduceMean -> Transpose back -> CopyOut
 */

#ifndef ADAPTIVE_AVG_POOL3D_TRANSPOSE_C_H_
#define ADAPTIVE_AVG_POOL3D_TRANSPOSE_C_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "../inc/load_store_utils.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_pool3d_tiling_struct.h"

namespace AdaptivePool3d {
using namespace AscendC;
using namespace ops;

constexpr uint64_t TC_TRANS_ADDR_LEN = 16;
constexpr uint64_t TC_TRANS_LEN_B32 = 8;

constexpr AscendC::MicroAPI::CastTrait tcCastTraitI32Fp32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T, typename ID_T>
class AdaptiveAvgPool3dTransposeC {
public:
    __aicore__ inline AdaptiveAvgPool3dTransposeC(
        const AdaptivePool3DTiling::AdaptivePool3dTransposeCTilingData& td, TPipe& pipe)
        : tilingData_(td), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    /* PLACEHOLDER_CLASS_BODY */
    __aicore__ inline void TransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);
    template <typename U>
    __aicore__ inline void TransposeB32(
        LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void ProcessOnePoint(int64_t outputPointIdx);

    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inputQue;
    TQue<QuePosition::VECOUT, 1> avgQue;
    TQue<QuePosition::VECOUT, 1> avgTransQue;
    GlobalTensor<T> xGm, yGm;

    int64_t inDHW_;
    int64_t inHW_;
    int64_t outDHW_;
    int64_t outHW_;
    int64_t outputPointNum_;
    int64_t outputPointOffset_;
    uint32_t vlNum_;
    uint32_t ubBlockSize_;
    uint32_t ubAlignNum_;

    const AdaptivePool3DTiling::AdaptivePool3dTransposeCTilingData tilingData_;
};

// ============ Init ============
template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dTransposeC<T, ID_T>::Init(GM_ADDR x, GM_ADDR y)
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    inDHW_ = tilingData_.dIn * tilingData_.hIn * tilingData_.wIn;
    inHW_ = tilingData_.hIn * tilingData_.wIn;
    outDHW_ = tilingData_.dOut * tilingData_.hOut * tilingData_.wOut;
    outHW_ = tilingData_.hOut * tilingData_.wOut;

    vlNum_ = platform::GetVRegSize() / sizeof(T);
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);

    outputPointNum_ = GetBlockIdx() < tilingData_.formerNum ? tilingData_.formerLength : tilingData_.tailLength;
    outputPointOffset_ =
        GetBlockIdx() < tilingData_.formerNum ?
            tilingData_.formerLength * GetBlockIdx() :
            tilingData_.formerNum * tilingData_.formerLength +
                tilingData_.tailLength * (GetBlockIdx() - tilingData_.formerNum);

    xGm.SetGlobalBuffer((__gm__ T*)x);
    yGm.SetGlobalBuffer((__gm__ T*)y);

    // Buffer sizes: cTileLength * maxWindowDHW_align
    uint64_t maxWindowDHWAlign = ops::CeilAlign(static_cast<uint64_t>(tilingData_.maxWindowDHW), TC_TRANS_ADDR_LEN);
    uint64_t bufSize = tilingData_.cTileLength * maxWindowDHWAlign;

    pipe_.InitBuffer(inputQue, 1, bufSize * sizeof(T));
    pipe_.InitBuffer(avgQue, 1, bufSize * sizeof(float));
    pipe_.InitBuffer(avgTransQue, 1, bufSize * sizeof(float));
}

/* PLACEHOLDER_TRANSPOSE_IMPL */

// ============ TransposeB16 ============
template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dTransposeC<T, ID_T>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TC_TRANS_ADDR_LEN];
    uint64_t srcList[TC_TRANS_ADDR_LEN];
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;
    uint64_t transPoseAlign = ubAlignNum_;

    if (colNum == transPoseAlign) {
        params.repeatTimes = rowNum / TC_TRANS_ADDR_LEN;
        params.dstRepStride = TC_TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        params.srcRepStride = TC_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TC_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
        }
        if (params.repeatTimes == 1) {
            params.srcRepStride = 0;
            params.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, params);
    } else {
        params.repeatTimes = colNum / transPoseAlign;
        params.dstRepStride = rowNum;
        params.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TC_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TC_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * TC_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoopIdx * TC_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, params);
        }
    }
}

// ============ TransposeB32 ============
template <typename T, typename ID_T>
template <typename U>
__aicore__ inline void AdaptiveAvgPool3dTransposeC<T, ID_T>::TransposeB32(
    LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TC_TRANS_ADDR_LEN];
    uint64_t srcList[TC_TRANS_ADDR_LEN];
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;
    uint64_t transPoseAlign = ubBlockSize_ / sizeof(U);

    if (colNum == transPoseAlign) {
        params.repeatTimes = rowNum / TC_TRANS_ADDR_LEN;
        params.dstRepStride = TC_TRANS_ADDR_LEN * sizeof(int32_t) / ubBlockSize_;
        params.srcRepStride = TC_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TC_TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TC_TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (params.repeatTimes == 1) {
            params.srcRepStride = 0;
            params.dstRepStride = 0;
        }
        TransDataTo5HD<U>(dstList, srcList, params);
    } else {
        params.repeatTimes = colNum / transPoseAlign;
        params.dstRepStride = rowNum;
        params.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TC_TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TC_TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * TC_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TC_TRANS_LEN_B32; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dst[rowLoopIdx * TC_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoopIdx * TC_TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, params);
        }
    }
}

/* PLACEHOLDER_PROCESS_IMPL */

// ============ ProcessOnePoint ============
// For one output point (n, od, oh, ow):
//   1. Compute adaptive pooling window boundaries
//   2. For each C tile: CopyIn window → TransInput → ReduceMean in VEC_SCOPE → TransOut → CopyOut
template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dTransposeC<T, ID_T>::ProcessOnePoint(int64_t outputPointIdx)
{
    // Decode output point index into (n, od, oh, ow)
    int64_t nIdx = outputPointIdx / outDHW_;
    int64_t residual = outputPointIdx % outDHW_;
    int64_t odIdx = residual / outHW_;
    residual = residual % outHW_;
    int64_t ohIdx = residual / tilingData_.wOut;
    int64_t owIdx = residual % tilingData_.wOut;

    // Compute adaptive pooling window
    int32_t dIn32 = static_cast<int32_t>(tilingData_.dIn);
    int32_t hIn32 = static_cast<int32_t>(tilingData_.hIn);
    int32_t wIn32 = static_cast<int32_t>(tilingData_.wIn);
    int32_t dOut32 = static_cast<int32_t>(tilingData_.dOut);
    int32_t hOut32 = static_cast<int32_t>(tilingData_.hOut);
    int32_t wOut32 = static_cast<int32_t>(tilingData_.wOut);

    int32_t dStart = static_cast<int32_t>(odIdx) * dIn32 / dOut32;
    int32_t dEnd = (static_cast<int32_t>(odIdx) + 1) * dIn32 / dOut32;
    if (((static_cast<int32_t>(odIdx) + 1) * dIn32) % dOut32 != 0) dEnd++;
    int32_t hStart = static_cast<int32_t>(ohIdx) * hIn32 / hOut32;
    int32_t hEnd = (static_cast<int32_t>(ohIdx) + 1) * hIn32 / hOut32;
    if (((static_cast<int32_t>(ohIdx) + 1) * hIn32) % hOut32 != 0) hEnd++;
    int32_t wStart = static_cast<int32_t>(owIdx) * wIn32 / wOut32;
    int32_t wEnd = (static_cast<int32_t>(owIdx) + 1) * wIn32 / wOut32;
    if (((static_cast<int32_t>(owIdx) + 1) * wIn32) % wOut32 != 0) wEnd++;

    int32_t kernelSize = (dEnd - dStart) * (hEnd - hStart) * (wEnd - wStart);
    int32_t windowDHW = kernelSize;
    uint32_t windowDHWAlign = ops::CeilAlign(static_cast<uint32_t>(windowDHW), static_cast<uint32_t>(TC_TRANS_ADDR_LEN));

    int64_t dimC = tilingData_.dimC;
    int64_t cTileLength = tilingData_.cTileLength;
    int64_t cLoop = (dimC + cTileLength - 1) / cTileLength;
    uint16_t vfLenFp32 = platform::GetVRegSize() / sizeof(float);

    for (int64_t cIdx = 0; cIdx < cLoop; cIdx++) {
        int64_t cOffset = cIdx * cTileLength;
        int64_t curCLen = (cIdx < cLoop - 1) ? cTileLength : (dimC - cOffset);
        uint32_t curCLenAlign = ops::CeilAlign(static_cast<uint32_t>(curCLen), ubAlignNum_);

        // --- CopyIn: load [curCLenAlign, windowDHW] from GM ---
        LocalTensor<T> xLocal = inputQue.AllocTensor<T>();
        uint32_t dstIdx = 0;
        for (int32_t id = dStart; id < dEnd; id++) {
            for (int32_t ih = hStart; ih < hEnd; ih++) {
                for (int32_t iw = wStart; iw < wEnd; iw++) {
                    int64_t gmOffset = nIdx * dimC * inDHW_ + cOffset * inDHW_ +
                                       id * inHW_ + ih * tilingData_.wIn + iw;
                    // Copy curCLen elements with stride inDHW between C elements
                    // NCDHW: x[n, c, d, h, w] = x[n * C*D*H*W + c * D*H*W + d*H*W + h*W + w]
                    // For a given (d,h,w), consecutive C values are at stride D*H*W
                    DataCopyExtParams copyParams = {
                        1, static_cast<uint32_t>(curCLen * sizeof(T)),
                        static_cast<uint32_t>((inDHW_ - 1) * sizeof(T)), 0, 0};
                    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
                    // Actually for NCDHW, x[n,c,d,h,w] layout is contiguous in W, then H, then D, then C, then N
                    // So x[n, :, d, h, w] (all C for a point) = base + c*inDHW for c in [cOffset, cOffset+curCLen)
                    // These are NOT contiguous - stride = inDHW between C elements
                    // Use LoopMode or manual loop
                    // Simplification: copy one element at a time per C, or use blockCount=curCLen with stride
                    DataCopyExtParams params2 = {
                        static_cast<uint16_t>(curCLen),
                        static_cast<uint32_t>(sizeof(T)),
                        static_cast<uint32_t>((inDHW_ - 1) * sizeof(T)),
                        static_cast<uint32_t>(0),
                        static_cast<uint32_t>(0)};
                    DataCopyPad(xLocal[dstIdx * curCLenAlign], xGm[gmOffset], params2, padParams);
                    dstIdx++;
                }
            }
        }
        inputQue.EnQue(xLocal);

        // --- TransInput: [curCLenAlign, windowDHWAlign] -> [windowDHWAlign, curCLenAlign] ---
        xLocal = inputQue.DeQue<T>();
        LocalTensor<T> transLocal = avgQue.AllocTensor<T>();
        if constexpr (IsSameType<T, float>::value) {
            TransposeB32<T>(transLocal, xLocal, curCLenAlign, windowDHWAlign);
        } else {
            TransposeB16(transLocal, xLocal, curCLenAlign, windowDHWAlign);
        }
        inputQue.FreeTensor(xLocal);
        avgQue.EnQue(transLocal);

        // --- ReduceMean in VEC_SCOPE: sum over windowDHW dimension, divide by kernelSize ---
        // After transpose: layout [windowDHWAlign, curCLenAlign]
        // Sum along first dim (windowDHW elements), result is [curCLenAlign]
        LocalTensor<T> sumInput = avgQue.DeQue<T>();
        LocalTensor<float> avgOut = avgTransQue.AllocTensor<float>();
        __ubuf__ T* inputAddr = (__ubuf__ T*)sumInput.GetPhyAddr();
        __ubuf__ float* outAddr = (__ubuf__ float*)avgOut.GetPhyAddr();

        uint16_t repeatTimes = curCLenAlign / vlNum_;
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> sumReg;
            MicroAPI::RegTensor<float> inputReg;
            MicroAPI::RegTensor<float> cntReg;
            MicroAPI::RegTensor<int32_t> cntRegInt;
            MicroAPI::MaskReg calMask = MicroAPI::CreateMask<int32_t>();

            for (uint16_t rep = 0; rep < repeatTimes; rep++) {
                auto srcBase = inputAddr + rep * vlNum_;
                auto dstBase = outAddr + rep * vlNum_;

                // Load first window element
                ops::LoadOneTensorForDtypeT<T>(srcBase, sumReg, calMask, 0);
                // Accumulate remaining window elements
                for (uint16_t k = 1; k < static_cast<uint16_t>(windowDHW); k++) {
                    ops::LoadOneTensorForDtypeT<T>(srcBase, inputReg, calMask, k * curCLenAlign);
                    MicroAPI::Add(sumReg, sumReg, inputReg, calMask);
                }
                // Divide by kernel size
                MicroAPI::Duplicate(cntRegInt, kernelSize);
                MicroAPI::Cast<float, int32_t, tcCastTraitI32Fp32>(cntReg, cntRegInt, calMask);
                MicroAPI::Div(sumReg, sumReg, cntReg, calMask);
                MicroAPI::DataCopy(dstBase, sumReg, calMask);

                if constexpr (!IsSameType<T, float>::value) {
                    auto srcBase2 = inputAddr + rep * vlNum_ + vfLenFp32;
                    auto dstBase2 = outAddr + rep * vlNum_ + vfLenFp32;
                    ops::LoadOneTensorForDtypeT<T>(srcBase2, sumReg, calMask, 0);
                    for (uint16_t k = 1; k < static_cast<uint16_t>(windowDHW); k++) {
                        ops::LoadOneTensorForDtypeT<T>(srcBase2, inputReg, calMask, k * curCLenAlign);
                        MicroAPI::Add(sumReg, sumReg, inputReg, calMask);
                    }
                    MicroAPI::Duplicate(cntRegInt, kernelSize);
                    MicroAPI::Cast<float, int32_t, tcCastTraitI32Fp32>(cntReg, cntRegInt, calMask);
                    MicroAPI::Div(sumReg, sumReg, cntReg, calMask);
                    MicroAPI::DataCopy(dstBase2, sumReg, calMask);
                }
            }
        }
        avgQue.FreeTensor(sumInput);
        avgTransQue.EnQue(avgOut);

        // --- CopyOut: result is [curCLenAlign] floats, cast back to T and write to GM ---
        LocalTensor<float> resultLocal = avgTransQue.DeQue<float>();
        int64_t yGmOffset = nIdx * dimC * outDHW_ + cOffset * outDHW_ +
                            odIdx * outHW_ + ohIdx * tilingData_.wOut + owIdx;

        if constexpr (IsSameType<T, float>::value) {
            // Write curCLen elements with stride outDHW between C elements
            DataCopyExtParams outParams = {
                static_cast<uint16_t>(curCLen),
                static_cast<uint32_t>(sizeof(T)),
                static_cast<uint32_t>(0),
                static_cast<uint32_t>((outDHW_ - 1) * sizeof(T)),
                static_cast<uint32_t>(0)};
            DataCopyPad(yGm[yGmOffset], resultLocal, outParams);
        } else {
            // Cast float -> T then write
            LocalTensor<T> castLocal = avgQue.AllocTensor<T>();
            if constexpr (IsSameType<T, half>::value) {
                Cast(castLocal, resultLocal, RoundMode::CAST_NONE, curCLenAlign);
            } else {
                Cast(castLocal, resultLocal, RoundMode::CAST_RINT, curCLenAlign);
            }
            DataCopyExtParams outParams = {
                static_cast<uint16_t>(curCLen),
                static_cast<uint32_t>(sizeof(T)),
                static_cast<uint32_t>(0),
                static_cast<uint32_t>((outDHW_ - 1) * sizeof(T)),
                static_cast<uint32_t>(0)};
            DataCopyPad(yGm[yGmOffset], castLocal, outParams);
            avgQue.FreeTensor(castLocal);
        }
        avgTransQue.FreeTensor(resultLocal);
    }
}

// ============ Process ============
template <typename T, typename ID_T>
__aicore__ inline void AdaptiveAvgPool3dTransposeC<T, ID_T>::Process()
{
    if (GetBlockIdx() >= tilingData_.useCoreNum) {
        return;
    }
    for (int64_t i = 0; i < outputPointNum_; i++) {
        ProcessOnePoint(outputPointOffset_ + i);
    }
}

} // namespace AdaptivePool3d
#endif // ADAPTIVE_AVG_POOL3D_TRANSPOSE_C_H_
