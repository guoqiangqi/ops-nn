/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 #ifndef EXPERIMENTAL_ACTIVATION_RELU_GRAD_V2_H_
 #define EXPERIMENTAL_ACTIVATION_RELU_GRAD_V2_H_
 
 #include <type_traits>
 
 #include "kernel_operator.h"
 #include "kernel_tiling/kernel_tiling.h"
 #include "relu_grad_v2_tiling_data.h"
 #include "relu_grad_v2_tiling_key.h"
 #include "kernel_operator.h"
 
 namespace NsReluGradV2 {
 
 using namespace AscendC;
 
 constexpr int32_t BUFFER_NUM = 2;
 constexpr int64_t DATA_COPY_ALIGN_BYTES = 32;
 constexpr int16_t p1 = 0xF0;
 constexpr int16_t p2 = 0x0F;
 constexpr int16_t p3 = 0xCC;
 constexpr int16_t p4 = 0x33;
 constexpr int16_t p5 = 0xAA;
 constexpr int16_t p6 = 0x55;
 
 template <typename TYPE_GRADIENTS, typename TYPE_MASK>
 class KernelReluGradV2 {
 public:
     __aicore__ inline KernelReluGradV2(){};
 
     __aicore__ inline void Init(GM_ADDR gradients, GM_ADDR mask, GM_ADDR backprops, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
         uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum, uint64_t tailBlockNum);
     __aicore__ inline void Process();
 
 private:
     __aicore__ inline void CopyIn(int32_t progress);
     __aicore__ inline void CopyOut(int32_t progress);
     __aicore__ inline void Compute(int32_t progress);
     __aicore__ inline void ReverseBits(AscendC::LocalTensor<uint8_t>& maskLocal, uint32_t length);
 
 private:
     AscendC::TPipe pipe;
     AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX, inQueueY;
     AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueOut;
     AscendC::TBuf<AscendC::TPosition::VECCALC> tmpQueue1, tmpQueue2, tmpQueue3, tmpQueue4;
     AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf1, tmpBuf2, tmpBuf3;
 
     AscendC::GlobalTensor<TYPE_GRADIENTS> xGm, outGm;
     AscendC::GlobalTensor<TYPE_MASK> yGm;
 
     AscendC::LocalTensor<int16_t> p1Local, p2Local, p3Local, p4Local, p5Local, p6Local;
 
     uint64_t coreDataNum;
     uint64_t tileNum;
     uint64_t tileDataNum;
     uint64_t tailDataNum;
     uint64_t processDataNum;
     uint64_t maskDataNum;
 };
 
 template <typename TYPE_GRADIENTS, typename TYPE_MASK>
 __aicore__ inline void KernelReluGradV2<TYPE_GRADIENTS, TYPE_MASK>::Init(GM_ADDR gradients, GM_ADDR mask, GM_ADDR backprops, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
     uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum, uint64_t tailBlockNum)
 {
     ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
     uint64_t coreId = AscendC::GetBlockIdx();
     uint64_t globalBufferIndex = bigCoreDataNum * coreId;
     this->tileDataNum = tileDataNum;
     if (coreId < tailBlockNum) {
         this->coreDataNum = bigCoreDataNum;
         this->tileNum = finalBigTileNum;
         this->tailDataNum = bigTailDataNum;
     } else {
         this->coreDataNum = smallCoreDataNum;
         this->tileNum = finalSmallTileNum;
         this->tailDataNum = smallTailDataNum;
         globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
     }
     xGm.SetGlobalBuffer((__gm__ TYPE_GRADIENTS *)gradients + globalBufferIndex, this->coreDataNum);
     yGm.SetGlobalBuffer((__gm__ TYPE_MASK *)mask + (globalBufferIndex / 8), this->coreDataNum);
     outGm.SetGlobalBuffer((__gm__ TYPE_GRADIENTS *)backprops + globalBufferIndex, this->coreDataNum);
     if constexpr (std::is_same_v<TYPE_GRADIENTS, float32_t> || std::is_same_v<TYPE_GRADIENTS, int32_t>) {
         pipe.InitBuffer(tmpQueue1, this->tileDataNum * sizeof(half));
         // pipe.InitBuffer(tmpQueue2, this->tileDataNum * sizeof(half));
         // pipe.InitBuffer(tmpQueue3, this->tileDataNum * sizeof(half));
         pipe.InitBuffer(tmpQueue4, this->tileDataNum * sizeof(float));
     } else if constexpr (std::is_same_v<TYPE_GRADIENTS, bfloat16_t>) {
         pipe.InitBuffer(tmpQueue1, this->tileDataNum * sizeof(float));
         pipe.InitBuffer(tmpQueue2, this->tileDataNum * sizeof(float));
     } else if constexpr (std::is_same_v<TYPE_GRADIENTS, uint8_t> || std::is_same_v<TYPE_GRADIENTS, int8_t>) {
         pipe.InitBuffer(tmpQueue1, this->tileDataNum * sizeof(half));
         pipe.InitBuffer(tmpQueue2, this->tileDataNum * sizeof(half));
     } else {
         pipe.InitBuffer(tmpQueue1, this->tileDataNum * sizeof(TYPE_GRADIENTS));
     }
 
     this->maskDataNum = this->tileDataNum / 8;
     this->maskDataNum = (this->maskDataNum + 31) / 32 * 32;
     pipe.InitBuffer(tmpBuf1, this->maskDataNum * sizeof(int16_t) * 6);
     pipe.InitBuffer(tmpBuf2, this->maskDataNum * sizeof(int16_t));
     pipe.InitBuffer(tmpBuf3, this->maskDataNum * sizeof(int16_t));
     p1Local = tmpBuf1.AllocTensor<int16_t>();
     p2Local = p1Local[this->maskDataNum * 1];
     p3Local = p1Local[this->maskDataNum * 2];
     p4Local = p1Local[this->maskDataNum * 3];
     p5Local = p1Local[this->maskDataNum * 4];
     p6Local = p1Local[this->maskDataNum * 5];
 
     AscendC::Duplicate(p1Local, p1, this->maskDataNum);
     AscendC::Duplicate(p2Local, p2, this->maskDataNum);
     AscendC::Duplicate(p3Local, p3, this->maskDataNum);
     AscendC::Duplicate(p4Local, p4, this->maskDataNum);
     AscendC::Duplicate(p5Local, p5, this->maskDataNum);
     AscendC::Duplicate(p6Local, p6, this->maskDataNum);
 
     pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_GRADIENTS));
     pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_MASK));
     pipe.InitBuffer(outQueueOut, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_GRADIENTS));
 }
 
 template <typename TYPE_GRADIENTS, typename TYPE_MASK>
 __aicore__ inline void KernelReluGradV2<TYPE_GRADIENTS, TYPE_MASK>::CopyIn(int32_t progress)
 {
     AscendC::LocalTensor<TYPE_GRADIENTS> xLocal = inQueueX.AllocTensor<TYPE_GRADIENTS>();
     AscendC::LocalTensor<TYPE_MASK> yLocal = inQueueY.AllocTensor<TYPE_MASK>();
     AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
     AscendC::DataCopy(yLocal, yGm[progress * this->tileDataNum / 8], this->processDataNum);
     inQueueX.EnQue(xLocal);
     inQueueY.EnQue(yLocal);
 }
 
 template <typename TYPE_GRADIENTS, typename TYPE_MASK>
 __aicore__ inline void KernelReluGradV2<TYPE_GRADIENTS, TYPE_MASK>::CopyOut(int32_t progress)
 {
     AscendC::LocalTensor<TYPE_GRADIENTS> outLocal = outQueueOut.DeQue<TYPE_GRADIENTS>();
     AscendC::DataCopy(outGm[progress * this->tileDataNum], outLocal, this->processDataNum);
     outQueueOut.FreeTensor(outLocal);
 }
 
 template <typename TYPE_GRADIENTS, typename TYPE_MASK>
 __aicore__ inline void KernelReluGradV2<TYPE_GRADIENTS, TYPE_MASK>::Compute(int32_t progress)
 {
     if constexpr (std::is_same_v<TYPE_GRADIENTS, float>) {
         AscendC::LocalTensor<TYPE_GRADIENTS> xLocal = inQueueX.DeQue<TYPE_GRADIENTS>();
         AscendC::LocalTensor<TYPE_MASK> yLocal = inQueueY.DeQue<TYPE_MASK>();
         AscendC::LocalTensor<TYPE_GRADIENTS> outLocal = outQueueOut.AllocTensor<TYPE_GRADIENTS>();
 
         AscendC::LocalTensor<half> tmp1Local = tmpQueue1.AllocTensor<half>();
         // AscendC::LocalTensor<half> tmp2Local = tmpQueue2.AllocTensor<half>();
         // AscendC::LocalTensor<half> tmp3Local = tmpQueue3.AllocTensor<half>();
         AscendC::LocalTensor<TYPE_GRADIENTS> tmp4Local = tmpQueue4.AllocTensor<TYPE_GRADIENTS>();
         ReverseBits(yLocal, this->processDataNum / 8);  
         AscendC::Duplicate(tmp1Local, half(1), this->processDataNum);
         // AscendC::Duplicate(tmp2Local, half(0), this->processDataNum);
         // AscendC::Select(tmp3Local, yLocal, tmp1Local, tmp2Local, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
         Select(tmp1Local, yLocal, tmp1Local, static_cast<half>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
         AscendC::Cast(tmp4Local, tmp1Local, AscendC::RoundMode::CAST_NONE, this->processDataNum);
         AscendC::Mul(outLocal, xLocal, tmp4Local, this->processDataNum);
         // AscendC::printf("test float32");
         // Muls(outLocal, xLocal, float(1), this->processDataNum);
 
         outQueueOut.EnQue<TYPE_GRADIENTS>(outLocal);
         inQueueX.FreeTensor(xLocal);
         inQueueY.FreeTensor(yLocal);
 
     } else if constexpr (std::is_same_v<TYPE_GRADIENTS, int32_t>) {
         AscendC::LocalTensor<TYPE_GRADIENTS> xLocal = inQueueX.DeQue<TYPE_GRADIENTS>();
         AscendC::LocalTensor<TYPE_MASK> yLocal = inQueueY.DeQue<TYPE_MASK>();
         AscendC::LocalTensor<TYPE_GRADIENTS> outLocal = outQueueOut.AllocTensor<TYPE_GRADIENTS>();
 
         AscendC::LocalTensor<half> tmp1Local = tmpQueue1.AllocTensor<half>();
         AscendC::LocalTensor<TYPE_GRADIENTS> tmp4Local = tmpQueue4.AllocTensor<TYPE_GRADIENTS>();
         ReverseBits(yLocal, this->processDataNum / 8);  
         AscendC::Duplicate(tmp1Local, half(1), this->processDataNum);
 
         Select(tmp1Local, yLocal, tmp1Local, static_cast<half>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
         AscendC::Cast(tmp4Local, tmp1Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);
         AscendC::Mul(outLocal, xLocal, tmp4Local, this->processDataNum);
 
         outQueueOut.EnQue<TYPE_GRADIENTS>(outLocal);
         inQueueX.FreeTensor(xLocal);
         inQueueY.FreeTensor(yLocal);
     } else if constexpr (std::is_same_v<TYPE_GRADIENTS, __bf16>) {
         AscendC::LocalTensor<TYPE_GRADIENTS> xLocal = inQueueX.DeQue<TYPE_GRADIENTS>();
         AscendC::LocalTensor<TYPE_MASK> yLocal = inQueueY.DeQue<TYPE_MASK>();
         AscendC::LocalTensor<TYPE_GRADIENTS> outLocal = outQueueOut.AllocTensor<TYPE_GRADIENTS>();
 
         AscendC::LocalTensor<float> tmp1Local = tmpQueue1.AllocTensor<float>();
         AscendC::LocalTensor<float> tmp2Local = tmpQueue2.AllocTensor<float>();
         ReverseBits(yLocal, this->processDataNum / 8);  
         AscendC::Cast(tmp1Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
         AscendC::Duplicate(tmp2Local, float(0), this->processDataNum);
         AscendC::Select(tmp1Local, yLocal, tmp1Local, tmp2Local, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
         AscendC::Cast(outLocal, tmp1Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);
 
         outQueueOut.EnQue<TYPE_GRADIENTS>(outLocal);
         inQueueX.FreeTensor(xLocal);
         inQueueY.FreeTensor(yLocal);
     } else if constexpr (std::is_same_v<TYPE_GRADIENTS, uint8_t> || std::is_same_v<TYPE_GRADIENTS, int8_t>) {
         AscendC::LocalTensor<TYPE_GRADIENTS> xLocal = inQueueX.DeQue<TYPE_GRADIENTS>();
         AscendC::LocalTensor<TYPE_MASK> yLocal = inQueueY.DeQue<TYPE_MASK>();
         AscendC::LocalTensor<TYPE_GRADIENTS> outLocal = outQueueOut.AllocTensor<TYPE_GRADIENTS>();
 
         AscendC::LocalTensor<half> tmp1Local = tmpQueue1.AllocTensor<half>();
         AscendC::LocalTensor<half> tmp2Local = tmpQueue2.AllocTensor<half>();
         ReverseBits(yLocal, this->processDataNum / 8);  
         AscendC::Cast(tmp1Local, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
         AscendC::Duplicate(tmp2Local, half(0), this->processDataNum);
         AscendC::Select(tmp1Local, yLocal, tmp1Local, tmp2Local, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
         AscendC::Cast(outLocal, tmp1Local, AscendC::RoundMode::CAST_RINT, this->processDataNum);
 
         outQueueOut.EnQue<TYPE_GRADIENTS>(outLocal);
         inQueueX.FreeTensor(xLocal);
         inQueueY.FreeTensor(yLocal);
     } else {
         AscendC::LocalTensor<TYPE_GRADIENTS> xLocal = inQueueX.DeQue<TYPE_GRADIENTS>();
         AscendC::LocalTensor<uint8_t> yLocal = inQueueY.DeQue<uint8_t>();
         AscendC::LocalTensor<TYPE_GRADIENTS> outLocal = outQueueOut.AllocTensor<TYPE_GRADIENTS>();
 
         // AscendC::LocalTensor<half> tmp1Local = tmpQueue1.AllocTensor<half>();
 
         // uint8_t mask0 = yLocal.GetValue(0);
         // uint8_t mask7 = yLocal.GetValue(7);
         // AscendC::printf("mask0:%u, mask7:%u, processDataNum:%u  ", mask0, mask7, this->processDataNum);
         // AscendC::Duplicate(tmp1Local, TYPE_GRADIENTS(0), this->processDataNum);
         // AscendC::Select(outLocal, yLocal, xLocal, tmp1Local, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
         // AscendC::Duplicate(xLocal, TYPE_GRADIENTS(1), this->processDataNum);        
         ReverseBits(yLocal, this->processDataNum / 8);    
         AscendC::Select(outLocal, yLocal, xLocal, static_cast<half>(0), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, this->processDataNum);
 
         outQueueOut.EnQue<TYPE_GRADIENTS>(outLocal);
         inQueueX.FreeTensor(xLocal);
         inQueueY.FreeTensor(yLocal);
     }   
         
 }
 
 template <typename TYPE_GRADIENTS, typename TYPE_MASK>
 __aicore__ inline void KernelReluGradV2<TYPE_GRADIENTS, TYPE_MASK>::ReverseBits(AscendC::LocalTensor<uint8_t>& maskLocal, uint32_t length)
 {
     uint32_t lengthalign = (length + 31) / 32 * 32;
     AscendC::LocalTensor<int16_t> tmp1Local = tmpBuf2.AllocTensor<int16_t>();
     AscendC::LocalTensor<int16_t> tmp2Local = tmpBuf3.AllocTensor<int16_t>();
     AscendC::Cast(tmp2Local.ReinterpretCast<half>(), maskLocal, AscendC::RoundMode::CAST_NONE, lengthalign);
     AscendC::Cast(tmp1Local, tmp2Local.ReinterpretCast<half>(), AscendC::RoundMode::CAST_RINT, lengthalign);
 
     AscendC::And(tmp2Local, tmp1Local, p1Local, length);
     AscendC::ShiftRight(tmp2Local, tmp2Local, int16_t(4), length);
     AscendC::And(tmp1Local, tmp1Local, p2Local, length);
     AscendC::ShiftLeft(tmp1Local, tmp1Local, int16_t(4), length);
     AscendC::Or(tmp1Local, tmp1Local, tmp2Local, length);
 
     AscendC::And(tmp2Local, tmp1Local, p3Local, length);
     AscendC::ShiftRight(tmp2Local, tmp2Local, int16_t(2), length);
     AscendC::And(tmp1Local, tmp1Local, p4Local, length);
     AscendC::ShiftLeft(tmp1Local, tmp1Local, int16_t(2), length);
     AscendC::Or(tmp1Local, tmp1Local, tmp2Local, length);
 
     AscendC::And(tmp2Local, tmp1Local, p5Local, length);
     AscendC::ShiftRight(tmp2Local, tmp2Local, int16_t(1), length);
     AscendC::And(tmp1Local, tmp1Local, p6Local, length);
     AscendC::ShiftLeft(tmp1Local, tmp1Local, int16_t(1), length);
     AscendC::Or(tmp1Local, tmp1Local, tmp2Local, length);
 
     AscendC::Cast(tmp2Local.ReinterpretCast<half>(), tmp1Local, AscendC::RoundMode::CAST_RINT, lengthalign);
     AscendC::Cast(maskLocal, tmp2Local.ReinterpretCast<half>(), AscendC::RoundMode::CAST_RINT, lengthalign);
 }
 
 template <typename TYPE_GRADIENTS, typename TYPE_MASK>
 __aicore__ inline void KernelReluGradV2<TYPE_GRADIENTS, TYPE_MASK>::Process()
 {
     int32_t loopCount = this->tileNum;
     this->processDataNum = this->tileDataNum;
     for (int32_t i = 0; i < loopCount - 1; i++) {
         CopyIn(i);
         Compute(i);
         CopyOut(i);
     }
     this->processDataNum = this->tailDataNum;
     CopyIn(loopCount - 1);
     Compute(loopCount - 1);
     CopyOut(loopCount - 1);
 }
 
 } // namespace NsReluGradV2
 #endif 