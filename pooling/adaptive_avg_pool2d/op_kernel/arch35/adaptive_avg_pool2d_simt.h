// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */
 
// /* !
//  * \file adaptive_avg_pool2d_simt.h
//  * \brief adaptive_avg_pool2d implied by simt
//  */

// #ifndef ADAPTIVE_AVG_POOL2D_SIMT_H
// #define ADAPTIVE_AVG_POOL2D_SIMT_H

// #include "kernel_operator.h"
// #include "../inc/load_store_utils.h"
// #include "../inc/platform.h"
// #include "../inc/kernel_utils.h"
// #include "../../adaptive_pool2d_common/arch35/adaptive_avg_pool2d_struct.h"

// using namespace AscendC;

// namespace AdaptiveAvgPool2dOp {
// constexpr static uint32_t THREAD_DIM = 512;
// constexpr static uint32_t TILING_DATA_NUM = 8;
// constexpr static uint32_t SIMT_PARAMS_NUM = 32;
// constexpr static uint32_t MAGIC_C_IDX = 0;
// constexpr static uint32_t MAGIC_ISIZE_H_IDX = 2;
// constexpr static uint32_t MAGIC_ISIZE_W_IDX = 4;
// constexpr static uint32_t MAGIC_OSIZE_H_IDX = 6;
// constexpr static uint32_t MAGIC_OSIZE_W_IDX = 8;

// template <typename VALUE_T, typename OFFSET_T>
// class AdaptiveAvgPool2dSimt {
// public:
//     __aicore__ inline AdaptiveAvgPool2dSimt(TPipe *pipe,
//                                                   const AdaptivePool2DSimtTilingData *__restrict__ tilingData)
//         : pipe_(pipe), tilingData_(tilingData)
//     {
//     }

//     __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
//     __aicore__ inline void Process();

// private:
//     TPipe *pipe_;
//     AscendC::GlobalTensor<VALUE_T> x_;
//     AscendC::GlobalTensor<VALUE_T> y_;
//     const AdaptivePool2DSimtTilingData *tilingData_;
//     TBuf<TPosition::VECCALC> simtTilingDataBuf_;
//     TBuf<TPosition::VECCALC> paramBuf_;
// };

// template <typename OFFSET_T>
// __aicore__ inline static OFFSET_T FloorDivMul(OFFSET_T numerator, OFFSET_T mulFactor, OFFSET_T divisorMagic, OFFSET_T divisorShift)
// {
//     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
//     DIV_T wideNumerator = static_cast<DIV_T>(numerator) * static_cast<DIV_T>(mulFactor); //（n*m）/div
//     DIV_T quotient = Simt::UintDiv<DIV_T>(wideNumerator, static_cast<DIV_T>(divisorMagic), static_cast<DIV_T>(divisorShift));
//     return static_cast<OFFSET_T>(quotient);
// }

// //floor((index * osize) / isize) --输入映射到覆盖到输出坐标范围的起点   
// template <typename OFFSET_T>
// __aicore__ inline static OFFSET_T StartIndexIn2Out(OFFSET_T inIdx, OFFSET_T osize, 
//                                          OFFSET_T magicIsize, OFFSET_T shiftIsize)
// {
//     return FloorDivMul<OFFSET_T>(inIdx, osize, magicIsize, shiftIsize);
// }

// template <typename OFFSET_T>
// __aicore__ inline static OFFSET_T CeilDivMul(OFFSET_T numerator, OFFSET_T mulFactor, OFFSET_T ceilAddend, OFFSET_T divisorMagic, OFFSET_T divisorShift)
// {
//     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
//     DIV_T wideNumerator = static_cast<DIV_T>(numerator) * static_cast<DIV_T>(mulFactor) + static_cast<DIV_T>(ceilAddend);  //（n*m+div-1）/div
//     DIV_T quotient = Simt::UintDiv<DIV_T>(wideNumerator, static_cast<DIV_T>(divisorMagic), static_cast<DIV_T>(divisorShift)); 
//     return static_cast<OFFSET_T>(quotient);
// }

// //(ceil(inIdx + 1) * osize / isize)
// template <typename OFFSET_T>
// __aicore__ inline static OFFSET_T EndIndexIn2Out(OFFSET_T inIdx, OFFSET_T isize, OFFSET_T osize, OFFSET_T magicIsize,
//                                        OFFSET_T shiftIsize)
// {
//     return CeilDivMul<OFFSET_T>(inIdx + 1, osize, isize - 1, magicIsize, shiftIsize);
// }

// template <typename VALUE_T, typename OFFSET_T>
// __simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void AdaptiveAvgPool2dNchw(
//     __ubuf__ OFFSET_T* simtParams, const __gm__ VALUE_T* x,  __gm__ VALUE_T* y, 
//     const OFFSET_T nDims, const OFFSET_T cDims,
//     const OFFSET_T inH, const OFFSET_T inW,
//     const OFFSET_T outH, const OFFSET_T outW
//    )
// {
//     OFFSET_T magicC = simtParams[MAGIC_C_IDX];
//     OFFSET_T shiftC = simtParams[MAGIC_C_IDX + 1];

//     OFFSET_T magicInH = simtParams[MAGIC_ISIZE_H_IDX];
//     OFFSET_T shiftInH = simtParams[MAGIC_ISIZE_H_IDX + 1];
//     OFFSET_T magicInW = simtParams[MAGIC_ISIZE_W_IDX];
//     OFFSET_T shiftInW = simtParams[MAGIC_ISIZE_W_IDX + 1];

//     OFFSET_T magicOH = simtParams[MAGIC_OSIZE_H_IDX];
//     OFFSET_T shiftOH = simtParams[MAGIC_OSIZE_H_IDX + 1];
//     OFFSET_T magicOW = simtParams[MAGIC_OSIZE_W_IDX];
//     OFFSET_T shiftOW = simtParams[MAGIC_OSIZE_W_IDX + 1];

//     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;

//     DIV_T count = nDims * cDims * inH * inW;
//     for (DIV_T index = Simt::GetBlockIdx() * Simt::GetThreadNum() + Simt::GetThreadIdx(); index < count;
//          index += Simt::GetBlockNum() * Simt::GetThreadNum()) {
//         DIV_T temp1 = Simt::UintDiv(index, static_cast<DIV_T>(magicInW), static_cast<DIV_T>(shiftInW)); 
//         DIV_T w = index - temp1 * static_cast<DIV_T>(inW);      //w= index % inW
//         DIV_T temp2 = Simt::UintDiv(temp1, static_cast<DIV_T>(magicInH), static_cast<DIV_T>(shiftInH)); 
//         DIV_T h = temp1 - temp2 * static_cast<DIV_T>(inH);      //h = (index / inw) % inH
//         DIV_T n = Simt::UintDiv(temp2, static_cast<DIV_T>(magicC), static_cast<DIV_T>(shiftC));  //n = (index/(inw * inH * cDims))
//         DIV_T c = temp2 - n * static_cast<DIV_T>(cDims); //c = (index/(inw * inH)) % cDims
        
//         OFFSET_T hStarts = StartIndexIn2Out<OFFSET_T>(h, inH, magicOH, shiftOH);
//         OFFSET_T hEnds = EndIndexIn2Out<OFFSET_T>(h, inH, outH, magicOH, shiftOH);
//         OFFSET_T wStarts = StartIndexIn2Out<OFFSET_T>(w, inW, magicOW, shiftOW);
//         OFFSET_T wEnds = EndIndexIn2Out<OFFSET_T>(w, inW, outW, magicOW, shiftOW);
//         //遍历所有可能覆盖这个input点的输出窗口
//         OFFSET_T kH = hEnds - hStarts;
//         OFFSET_T kW = wEnds - wStarts;
//         OFFSET_T div = kH * kW;
//         float gradient = 0.0f;
//         for (OFFSET_T hIndex = hStarts; hIndex < hEnds; ++hIndex) {
//             for (OFFSET_T wIndex = wStarts; wIndex < wEnds; ++wIndex) {
//                 //输出一维索引
//                 DIV_T outputIdx = n * cDims * inH * inW + c * inH * inW +
//                                   h * inW + c;
//                 gradient += static_cast<float>(x[outputIdx]) / static_cast<float>(kH) / static_cast<float>(kW);
//             }
//         }
//         y[index] = static_cast<VALUE_T>(gradient);
//     }
// } 

// template <typename VALUE_T, typename OFFSET_T>
// __aicore__ inline void AdaptiveAvgPool2dSimt<VALUE_T, OFFSET_T>::Init(GM_ADDR x, GM_ADDR y)
// {
//     x_.SetGlobalBuffer((__gm__ VALUE_T *)(x));
//     y_.SetGlobalBuffer((__gm__ VALUE_T *)(y));
//     pipe_->InitBuffer(simtTilingDataBuf_, TILING_DATA_NUM * sizeof(int64_t));
//     pipe_->InitBuffer(paramBuf_, SIMT_PARAMS_NUM * sizeof(OFFSET_T));
// }

// template <typename VALUE_T, typename OFFSET_T>
// __aicore__ inline void AdaptiveAvgPool2dSimt<VALUE_T, OFFSET_T>::Process()
// {
//     LocalTensor<int64_t> simtTilingData = simtTilingDataBuf_.Get<int64_t>();
//     LocalTensor<OFFSET_T> simtParam = paramBuf_.Get<OFFSET_T>();
//     const int64_t *tilingPtr = reinterpret_cast<const int64_t *>(tilingData_);
//     for (uint32_t i = 0; i < TILING_DATA_NUM; ++i) {
//         simtTilingData.SetValue(i, tilingPtr[i]);
//     }

//     using DIV_T = typename std::conditional<std::is_same<OFFSET_T, int32_t>::value, uint32_t, uint64_t>::type;
//     DIV_T magicC = 0, shiftC = 0;

//     DIV_T magicIsizeH = 0, shiftIsizeH = 0;
//     DIV_T magicIsizeW = 0, shiftIsizeW = 0;

//     DIV_T magicOsizeH = 0, shiftOsizeH = 0;
//     DIV_T magicOsizeW = 0, shiftOsizeW = 0;

//     GetUintDivMagicAndShift<DIV_T>(magicC, shiftC, simtTilingData(1));
   
//     GetUintDivMagicAndShift<DIV_T>(magicIsizeH, shiftIsizeH, simtTilingData(2));
//     GetUintDivMagicAndShift<DIV_T>(magicIsizeW, shiftIsizeW, simtTilingData(3));

//     GetUintDivMagicAndShift<DIV_T>(magicOsizeH, shiftOsizeH, simtTilingData(4));
//     GetUintDivMagicAndShift<DIV_T>(magicOsizeW, shiftOsizeW, simtTilingData(5));

//     simtParam.SetValue(MAGIC_C_IDX, static_cast<OFFSET_T>(magicC));
//     simtParam.SetValue(MAGIC_C_IDX + 1, static_cast<OFFSET_T>(shiftC));

//     simtParam.SetValue(MAGIC_ISIZE_H_IDX, static_cast<OFFSET_T>(magicIsizeH));
//     simtParam.SetValue(MAGIC_ISIZE_H_IDX + 1, static_cast<OFFSET_T>(shiftIsizeH));
//     simtParam.SetValue(MAGIC_ISIZE_W_IDX, static_cast<OFFSET_T>(magicIsizeW));
//     simtParam.SetValue(MAGIC_ISIZE_W_IDX + 1, static_cast<OFFSET_T>(shiftIsizeW));

//     simtParam.SetValue(MAGIC_OSIZE_H_IDX, static_cast<OFFSET_T>(magicOsizeH));
//     simtParam.SetValue(MAGIC_OSIZE_H_IDX + 1, static_cast<OFFSET_T>(shiftOsizeH));
//     simtParam.SetValue(MAGIC_OSIZE_W_IDX, static_cast<OFFSET_T>(magicOsizeW));
//     simtParam.SetValue(MAGIC_OSIZE_W_IDX + 1, static_cast<OFFSET_T>(shiftOsizeW));
//     DataSyncBarrier<MemDsbT::UB>();
//     auto xData = (__gm__ VALUE_T *)x_.GetPhyAddr();
//     auto yData = (__gm__ VALUE_T *)y_.GetPhyAddr();

//     Simt::VF_CALL<AdaptiveAvgPool2dNchw<VALUE_T, OFFSET_T>>(
//         Simt::Dim3(THREAD_DIM), (__ubuf__ OFFSET_T *)simtParam.GetPhyAddr(), 
//         xData, yData, 
//         simtTilingData(0), simtTilingData(1), 
//         simtTilingData(2), simtTilingData(3), 
//         simtTilingData(4), simtTilingData(5));
    
// }

// }

// #endif  //ADAPTIVE_AVG_POOL2D_SIMT_H   