// /**
//  * Copyright (c) 2025 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */
 
// /* !
//  * \file adaptive_avg_pool3d_grad_simt.h
//  * \brief adaptive_avg_pool3d_grad implied by simt
//  */

// #ifndef ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H
// #define ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H

// #include "kernel_operator.h"
// #include "../inc/load_store_utils.h"
// #include "../inc/platform.h"
// #include "../inc/kernel_utils.h"
// #include "adaptive_avg_pool3d_grad_struct.h"

// using namespace AscendC;

// namespace AdaptiveAvgPool3dGradOp {
// constexpr static uint32_t THREAD_DIM = 1024;
// constexpr static uint32_t TILING_DATA_NUM = 8;
// constexpr static uint32_t SIMT_PARAMS_NUM = 32;
// constexpr static uint32_t MAGIC_C_IDX = 0;
// constexpr static uint32_t MAGIC_IN_D_IDX = 2;
// constexpr static uint32_t MAGIC_IN_H_IDX = 4;
// constexpr static uint32_t MAGIC_IN_W_IDX = 6;
// constexpr static uint32_t MAGIC_ISIZE_D_IDX = 8;
// constexpr static uint32_t MAGIC_ISIZE_H_IDX = 10;
// constexpr static uint32_t MAGIC_ISIZE_W_IDX = 12;
// constexpr static uint32_t MAGIC_OSIZE_D_IDX = 14;
// constexpr static uint32_t MAGIC_OSIZE_H_IDX = 16;
// constexpr static uint32_t MAGIC_OSIZE_W_IDX = 18;

// template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
// class AdaptiveAvgPool3dGradSimt {
// public:
//     __aicore__ inline AdaptiveAvgPool3dGradSimt(TPipe *pipe,
//                                                   const AdaptiveAvgPool3dGradTilingDataV35 *__restrict__ tilingData)
//         : pipe_(pipe), tilingData_(tilingData)
//     {
//     }

//     __aicore__ inline void Init(GM_ADDR yGrad, GM_ADDR x, GM_ADDR xGrad);
//     __aicore__ inline void Process();

// private:
//     TPipe *pipe_;
//     AscendC::GlobalTensor<VALUE_T> yGrad_;
//     AscendC::GlobalTensor<VALUE_T> x_;
//     AscendC::GlobalTensor<VALUE_T> xGrad_;
//     const AdaptiveAvgPool3dGradTilingDataV35 *tilingData_;
//     TBuf<TPosition::VECCALC> simtTilingDataBuf_;
//     TBuf<TPosition::VECCALC> paramBuf_;
// };

// // template <typename OFFSET_T>
// // __aicore__ inline static OFFSET_T StartIndexIn2Out(int64_t inIdx, int64_t isize, int64_t osize,
// //                                          OFFSET_T magicIsize, OFFSET_T shiftIsize)
// // {
// //     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
// //     DIV_T num = static_cast<DIV_T>(inIdx) * static_cast<DIV_T>(osize);
// //     DIV_T phStart = Simt::UintDiv<DIV_T>(num, static_cast<DIV_T>(magicIsize), static_cast<DIV_T>(shiftIsize));
// //     return static_cast<OFFSET_T>(phStart);
// // }

// // template <typename OFFSET_T>
// // __aicore__ inline static OFFSET_T EndIndexIn2Out(int64_t inIdx, int64_t isize, int64_t osize, OFFSET_T magicIsize,
// //                                        OFFSET_T shiftIsize)
// // {
// //     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
// //     DIV_T num = (static_cast<DIV_T>(inIdx) + 1) * static_cast<DIV_T>(osize) + static_cast<DIV_T>(isize) - 1;
// //     DIV_T phEnd = Simt::UintDiv<DIV_T>(num, static_cast<DIV_T>(magicIsize), static_cast<DIV_T>(shiftIsize));
// //     return static_cast<OFFSET_T>(phEnd);
// // }

// // template <typename OFFSET_T>
// // __aicore__ inline static OFFSET_T StartIndexOut2In(int64_t outIdx, int64_t osize, int64_t isize,
// //                                          OFFSET_T magicOsize, OFFSET_T shiftOsize)
// // {
// //     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
// //     DIV_T num = static_cast<DIV_T>(outIdx) * static_cast<DIV_T>(isize);
// //     DIV_T phStart = Simt::UintDiv<DIV_T>(num, static_cast<DIV_T>(magicOsize), static_cast<DIV_T>(shiftOsize));
// //     return static_cast<OFFSET_T>(phStart);
// // }

// // template <typename OFFSET_T>
// // __aicore__ inline static OFFSET_T EndIndexOut2In(int64_t outIdx, int64_t osize, int64_t isize,
// //                                          OFFSET_T magicOsize, OFFSET_T shiftOsize)
// // {
// //     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
// //     DIV_T num = (static_cast<DIV_T>(outIdx) + 1) * static_cast<DIV_T>(isize) + static_cast<DIV_T>(osize) - 1;
// //     DIV_T phEnd = Simt::UintDiv<DIV_T>(num, static_cast<DIV_T>(magicOsize), static_cast<DIV_T>(shiftOsize));
// //     return static_cast<OFFSET_T>(phEnd);
// // }

// // template <typename VALUE_T, typename OFFSET_T>
// // __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNcdhw(
// //     __ubuf__ OFFSET_T* simtParams, const __gm__ VALUE_T* gradY, const int64_t nDims, const int64_t cDims,
// //     const int64_t inD, const int64_t inH, const int64_t inW,
// //     const int64_t outD, const int64_t outH, const int64_t outW,
// //     __gm__ VALUE_T* gradX)
// // {
// //     OFFSET_T magicC = simtParams[MAGIC_C_IDX];
// //     OFFSET_T shiftC = simtParams[MAGIC_C_IDX + 1];
// //     OFFSET_T magicInD = simtParams[MAGIC_IN_D_IDX];
// //     OFFSET_T shiftInD = simtParams[MAGIC_IN_D_IDX + 1];
// //     OFFSET_T magicInH = simtParams[MAGIC_IN_H_IDX];
// //     OFFSET_T shiftInH = simtParams[MAGIC_IN_H_IDX + 1];
// //     OFFSET_T magicInW = simtParams[MAGIC_IN_W_IDX];
// //     OFFSET_T shiftInW = simtParams[MAGIC_IN_W_IDX + 1];

// //     OFFSET_T magicIsizeD = simtParams[MAGIC_ISIZE_D_IDX];
// //     OFFSET_T shiftIsizeD = simtParams[MAGIC_ISIZE_D_IDX + 1];
// //     OFFSET_T magicIsizeH = simtParams[MAGIC_ISIZE_H_IDX];
// //     OFFSET_T shiftIsizeH = simtParams[MAGIC_ISIZE_H_IDX + 1];
// //     OFFSET_T magicIsizeW = simtParams[MAGIC_ISIZE_W_IDX];
// //     OFFSET_T shiftIsizeW = simtParams[MAGIC_ISIZE_W_IDX + 1];

// //     OFFSET_T magicOsizeD = simtParams[MAGIC_OSIZE_D_IDX];
// //     OFFSET_T shiftOsizeD = simtParams[MAGIC_OSIZE_D_IDX + 1];
// //     OFFSET_T magicOsizeH = simtParams[MAGIC_OSIZE_H_IDX];
// //     OFFSET_T shiftOsizeH = simtParams[MAGIC_OSIZE_H_IDX + 1];
// //     OFFSET_T magicOsizeW = simtParams[MAGIC_OSIZE_W_IDX];
// //     OFFSET_T shiftOsizeW = simtParams[MAGIC_OSIZE_W_IDX + 1];

// //     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;

// //     DIV_T count = nDims * cDims * inD * inH * inW;
// //     for (DIV_T index = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
// //          index += Simt::GetBlockNum() * Simt::GetThreadNum()) {
// //         DIV_T temp1 = Simt::UintDiv(index, static_cast<DIV_T>(magicInW), static_cast<DIV_T>(shiftInW));
// //         DIV_T w = index - temp1 * static_cast<DIV_T>(inW);
// //         DIV_T temp2 = Simt::UintDiv(temp1, static_cast<DIV_T>(magicInH), static_cast<DIV_T>(shiftInH));
// //         DIV_T h = temp1 - temp2 * static_cast<DIV_T>(inH);
// //         DIV_T temp3 = Simt::UintDiv(temp2, static_cast<DIV_T>(magicInD), static_cast<DIV_T>(shiftInD));
// //         DIV_T d = temp2 - temp3 * static_cast<DIV_T>(inD);
// //         DIV_T n = Simt::UintDiv(temp3, static_cast<DIV_T>(magicC), static_cast<DIV_T>(shiftC));
// //         DIV_T c = temp3 - n * static_cast<DIV_T>(cDims);

// //         OFFSET_T odStarts = StartIndexIn2Out<OFFSET_T>(d, inD, outD, magicIsizeD, shiftIsizeD);
// //         OFFSET_T odEnds = EndIndexIn2Out<OFFSET_T>(d, inD, outD, magicIsizeD, shiftIsizeD);
// //         OFFSET_T ohStarts = StartIndexIn2Out<OFFSET_T>(h, inH, outH, magicIsizeH, shiftIsizeH);
// //         OFFSET_T ohEnds = EndIndexIn2Out<OFFSET_T>(h, inH, outH, magicIsizeH, shiftIsizeH);
// //         OFFSET_T owStarts = StartIndexIn2Out<OFFSET_T>(w, inW, outW, magicIsizeW, shiftIsizeW);
// //         OFFSET_T owEnds = EndIndexIn2Out<OFFSET_T>(w, inW, outW, magicIsizeW, shiftIsizeW);

// //         float gradient = 0.0f;
// //         for (OFFSET_T od = odStarts; od < odEnds; ++od) {
// //             OFFSET_T id0 = StartIndexOut2In<OFFSET_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
// //             OFFSET_T id1 = EndIndexOut2In<OFFSET_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
// //             OFFSET_T kD = id1 - id0;
// //             for (OFFSET_T oh = ohStarts; oh < ohEnds; ++oh) {
// //                 OFFSET_T ih0 = StartIndexOut2In<OFFSET_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
// //                 OFFSET_T ih1 = EndIndexOut2In<OFFSET_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
// //                 OFFSET_T kH = ih1 - ih0;
// //                 for (OFFSET_T ow = owStarts; ow < owEnds; ++ow) {
// //                     OFFSET_T iw0 = StartIndexOut2In<OFFSET_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
// //                     OFFSET_T iw1 = EndIndexOut2In<OFFSET_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
// //                     OFFSET_T kW = iw1 - iw0;
// //                     OFFSET_T div = kD * kH * kW;
// //                     DIV_T outputIdx = n * cDims * outD * outH * outW + c * outD * outH * outW +
// //                                       od * outH * outW + oh * outW + ow;

// //                     gradient += static_cast<float>(gradY[outputIdx]) / static_cast<float>(div);
// //                 }
// //             }
// //         }
// //         gradX[index] = static_cast<VALUE_T>(gradient);
// //     }
// // }

// // template <typename VALUE_T, typename OFFSET_T>
// // __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool3dGradNdhwc(
// //     __ubuf__ OFFSET_T* simtParams, const __gm__ VALUE_T* gradY, const int64_t nDims, const int64_t cDims,
// //     const int64_t inD, const int64_t inH, const int64_t inW,
// //     const int64_t outD, const int64_t outH, const int64_t outW,
// //     __gm__ VALUE_T* gradX)
// // {
// //     OFFSET_T magicC = simtParams[MAGIC_C_IDX];
// //     OFFSET_T shiftC = simtParams[MAGIC_C_IDX + 1];
// //     OFFSET_T magicInD = simtParams[MAGIC_IN_D_IDX];
// //     OFFSET_T shiftInD = simtParams[MAGIC_IN_D_IDX + 1];
// //     OFFSET_T magicInH = simtParams[MAGIC_IN_H_IDX];
// //     OFFSET_T shiftInH = simtParams[MAGIC_IN_H_IDX + 1];
// //     OFFSET_T magicInW = simtParams[MAGIC_IN_W_IDX];
// //     OFFSET_T shiftInW = simtParams[MAGIC_IN_W_IDX + 1];

// //     OFFSET_T magicIsizeD = simtParams[MAGIC_ISIZE_D_IDX];
// //     OFFSET_T shiftIsizeD = simtParams[MAGIC_ISIZE_D_IDX + 1];
// //     OFFSET_T magicIsizeH = simtParams[MAGIC_ISIZE_H_IDX];
// //     OFFSET_T shiftIsizeH = simtParams[MAGIC_ISIZE_H_IDX + 1];
// //     OFFSET_T magicIsizeW = simtParams[MAGIC_ISIZE_W_IDX];
// //     OFFSET_T shiftIsizeW = simtParams[MAGIC_ISIZE_W_IDX + 1];

// //     OFFSET_T magicOsizeD = simtParams[MAGIC_OSIZE_D_IDX];
// //     OFFSET_T shiftOsizeD = simtParams[MAGIC_OSIZE_D_IDX + 1];
// //     OFFSET_T magicOsizeH = simtParams[MAGIC_OSIZE_H_IDX];
// //     OFFSET_T shiftOsizeH = simtParams[MAGIC_OSIZE_H_IDX + 1];
// //     OFFSET_T magicOsizeW = simtParams[MAGIC_OSIZE_W_IDX];
// //     OFFSET_T shiftOsizeW = simtParams[MAGIC_OSIZE_W_IDX + 1];

// //     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
// //     DIV_T count = nDims * inD * inH * inW * cDims;

// //     for (DIV_T index = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
// //          index += Simt::GetBlockNum() * Simt::GetThreadNum()) {
// //         DIV_T temp1 = Simt::UintDiv(index, static_cast<DIV_T>(magicC), static_cast<DIV_T>(shiftC));
// //         DIV_T c = index - temp1 * static_cast<DIV_T>(cDims);
// //         DIV_T temp2 = Simt::UintDiv(temp1, static_cast<DIV_T>(magicInW), static_cast<DIV_T>(shiftInW));
// //         DIV_T w = temp1 - temp2 * static_cast<DIV_T>(inW);
// //         DIV_T temp3 = Simt::UintDiv(temp2, static_cast<DIV_T>(magicInH), static_cast<DIV_T>(shiftInH));
// //         DIV_T h = temp2 - temp3 * static_cast<DIV_T>(inH);
// //         DIV_T n = Simt::UintDiv(temp3, static_cast<DIV_T>(magicInD), static_cast<DIV_T>(shiftInD));
// //         DIV_T d = temp3 - n * static_cast<DIV_T>(inD);

// //         OFFSET_T odStarts = StartIndexIn2Out<OFFSET_T>(d, inD, outD, magicIsizeD, shiftIsizeD);
// //         OFFSET_T odEnds = EndIndexIn2Out<OFFSET_T>(d, inD, outD, magicIsizeD, shiftIsizeD);
// //         OFFSET_T ohStarts = StartIndexIn2Out<OFFSET_T>(h, inH, outH, magicIsizeH, shiftIsizeH);
// //         OFFSET_T ohEnds = EndIndexIn2Out<OFFSET_T>(h, inH, outH, magicIsizeH, shiftIsizeH);
// //         OFFSET_T owStarts = StartIndexIn2Out<OFFSET_T>(w, inW, outW, magicIsizeW, shiftIsizeW);
// //         OFFSET_T owEnds = EndIndexIn2Out<OFFSET_T>(w, inW, outW, magicIsizeW, shiftIsizeW);

// //         float gradient = 0.0f;
// //         for (OFFSET_T od = odStarts; od < odEnds; ++od) {
// //             OFFSET_T id0 = StartIndexOut2In<OFFSET_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
// //             OFFSET_T id1 = EndIndexOut2In<OFFSET_T>(od, outD, inD, magicOsizeD, shiftOsizeD);
// //             OFFSET_T kD = id1 - id0;
// //             for (OFFSET_T oh = ohStarts; oh < ohEnds; ++oh) {
// //                 OFFSET_T ih0 = StartIndexOut2In<OFFSET_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
// //                 OFFSET_T ih1 = EndIndexOut2In<OFFSET_T>(oh, outH, inH, magicOsizeH, shiftOsizeH);
// //                 OFFSET_T kH = ih1 - ih0;
// //                 for (OFFSET_T ow = owStarts; ow < owEnds; ++ow) {
// //                     OFFSET_T iw0 = StartIndexOut2In<OFFSET_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
// //                     OFFSET_T iw1 = EndIndexOut2In<OFFSET_T>(ow, outW, inW, magicOsizeW, shiftOsizeW);
// //                     OFFSET_T kW = iw1 - iw0;
// //                     OFFSET_T div = kD * kH * kW;

// //                     DIV_T outputIdx = n * outD * outH * outW * cDims + od * outH * outW * cDims +
// //                                       oh * outW * cDims + ow * cDims + c;
// //                     gradient += static_cast<float>(gradY[outputIdx]) / static_cast<float>(div);
// //                 }
// //             }
// //         }
// //         gradX[index] = static_cast<VALUE_T>(gradient);
// //     }
// // }


// // template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
// // __aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Init(GM_ADDR yGrad, GM_ADDR x, GM_ADDR xGrad)
// // {
// //     yGrad_.SetGlobalBuffer((__gm__ VALUE_T *)(yGrad));
// //     x_.SetGlobalBuffer((__gm__ VALUE_T *)(x));
// //     xGrad_.SetGlobalBuffer((__gm__ VALUE_T *)(xGrad));
// //     pipe_->InitBuffer(simtTilingDataBuf_, TILING_DATA_NUM * sizeof(int64_t));
// //     pipe_->InitBuffer(paramBuf_, SIMT_PARAMS_NUM * sizeof(OFFSET_T));
// // }

// // template <typename VALUE_T, typename OFFSET_T, int64_t CHANNEL_LAST>
// // __aicore__ inline void AdaptiveAvgPool3dGradSimt<VALUE_T, OFFSET_T, CHANNEL_LAST>::Process()
// // {
// //     LocalTensor<int64_t> simtTilingData = simtTilingDataBuf_.Get<int64_t>();
// //     LocalTensor<OFFSET_T> simtParam = paramBuf_.Get<OFFSET_T>();
// //     const int64_t *tilingPtr = reinterpret_cast<const int64_t *>(tilingData_);
// //     for (uint32_t i = 0; i < TILING_DATA_NUM; ++i) {
// //         simtTilingData.SetValue(i, tilingPtr[i]);
// //     }

// //     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
// //     DIV_T magicC = 0, shiftC = 0;
// //     DIV_T magicInD = 0, shiftInD = 0;
// //     DIV_T magicInH = 0, shiftInH = 0;
// //     DIV_T magicInW = 0, shiftInW = 0;

// //     DIV_T magicIsizeD = 0, shiftIsizeD = 0;
// //     DIV_T magicIsizeH = 0, shiftIsizeH = 0;
// //     DIV_T magicIsizeW = 0, shiftIsizeW = 0;

// //     DIV_T magicOsizeD = 0, shiftOsizeD = 0;
// //     DIV_T magicOsizeH = 0, shiftOsizeH = 0;
// //     DIV_T magicOsizeW = 0, shiftOsizeW = 0;

// //     GetUintDivMagicAndShift<DIV_T>(magicC, shiftC, simtTilingData(1));
// //     GetUintDivMagicAndShift<DIV_T>(magicInD, shiftInD, simtTilingData(2));
// //     GetUintDivMagicAndShift<DIV_T>(magicInH, shiftInH, simtTilingData(3));
// //     GetUintDivMagicAndShift<DIV_T>(magicInW, shiftInW, simtTilingData(4));
// //     GetUintDivMagicAndShift<DIV_T>(magicIsizeD, shiftIsizeD, simtTilingData(2));
// //     GetUintDivMagicAndShift<DIV_T>(magicIsizeH, shiftIsizeH, simtTilingData(3));
// //     GetUintDivMagicAndShift<DIV_T>(magicIsizeW, shiftIsizeW, simtTilingData(4));

// //     GetUintDivMagicAndShift<DIV_T>(magicOsizeD, shiftOsizeD, simtTilingData(5));
// //     GetUintDivMagicAndShift<DIV_T>(magicOsizeH, shiftOsizeH, simtTilingData(6));
// //     GetUintDivMagicAndShift<DIV_T>(magicOsizeW, shiftOsizeW, simtTilingData(7));

// //     simtParam.SetValue(MAGIC_C_IDX, static_cast<OFFSET_T>(magicC));
// //     simtParam.SetValue(MAGIC_C_IDX + 1, static_cast<OFFSET_T>(shiftC));

// //     simtParam.SetValue(MAGIC_IN_D_IDX, static_cast<OFFSET_T>(magicInD));
// //     simtParam.SetValue(MAGIC_IN_D_IDX + 1, static_cast<OFFSET_T>(shiftInD));
// //     simtParam.SetValue(MAGIC_IN_H_IDX, static_cast<OFFSET_T>(magicInH));
// //     simtParam.SetValue(MAGIC_IN_H_IDX + 1, static_cast<OFFSET_T>(shiftInH));
// //     simtParam.SetValue(MAGIC_IN_W_IDX, static_cast<OFFSET_T>(magicInW));
// //     simtParam.SetValue(MAGIC_IN_W_IDX + 1, static_cast<OFFSET_T>(shiftInW));

// //     simtParam.SetValue(MAGIC_ISIZE_D_IDX, static_cast<OFFSET_T>(magicIsizeD));
// //     simtParam.SetValue(MAGIC_ISIZE_D_IDX + 1, static_cast<OFFSET_T>(shiftIsizeD));
// //     simtParam.SetValue(MAGIC_ISIZE_H_IDX, static_cast<OFFSET_T>(magicIsizeH));
// //     simtParam.SetValue(MAGIC_ISIZE_H_IDX + 1, static_cast<OFFSET_T>(shiftIsizeH));
// //     simtParam.SetValue(MAGIC_ISIZE_W_IDX, static_cast<OFFSET_T>(magicIsizeW));
// //     simtParam.SetValue(MAGIC_ISIZE_W_IDX + 1, static_cast<OFFSET_T>(shiftIsizeW));


// //     simtParam.SetValue(MAGIC_OSIZE_D_IDX, static_cast<OFFSET_T>(magicOsizeD));
// //     simtParam.SetValue(MAGIC_OSIZE_D_IDX + 1, static_cast<OFFSET_T>(shiftOsizeD));
// //     simtParam.SetValue(MAGIC_OSIZE_H_IDX, static_cast<OFFSET_T>(magicOsizeH));
// //     simtParam.SetValue(MAGIC_OSIZE_H_IDX + 1, static_cast<OFFSET_T>(shiftOsizeH));
// //     simtParam.SetValue(MAGIC_OSIZE_W_IDX, static_cast<OFFSET_T>(magicOsizeW));
// //     simtParam.SetValue(MAGIC_OSIZE_W_IDX + 1, static_cast<OFFSET_T>(shiftOsizeW));
// //     DataSyncBarrier<MemDsbT::UB>();
// //     auto gradData = (__gm__ VALUE_T *)yGrad_.GetPhyAddr();
// //     auto outputData = (__gm__ VALUE_T *)xGrad_.GetPhyAddr();

// //     if constexpr (CHANNEL_LAST == 1) {
// //         Simt::VF_CALL<AdaptiveAvgPool3dGradNdhwc<VALUE_T, OFFSET_T>>(
// //             Simt::Dim3(THREAD_DIM), (__ubuf__ OFFSET_T *)simtParam.GetPhyAddr(), gradData, simtTilingData(0),
// //             simtTilingData(1), simtTilingData(2), simtTilingData(3), simtTilingData(4), simtTilingData(5),
// //             simtTilingData(6), simtTilingData(7), outputData);
// //     } else {
// //         Simt::VF_CALL<AdaptiveAvgPool3dGradNcdhw<VALUE_T, OFFSET_T>>(
// //             Simt::Dim3(THREAD_DIM), (__ubuf__ OFFSET_T *)simtParam.GetPhyAddr(), gradData, simtTilingData(0),
// //             simtTilingData(1), simtTilingData(2), simtTilingData(3), simtTilingData(4), simtTilingData(5),
// //             simtTilingData(6), simtTilingData(7), outputData);
// //     }
// // }

// }

// #endif  //ADAPTIVE_AVG_POOL3D_GRAD_SIMT_H  