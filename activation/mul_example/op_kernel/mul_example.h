/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file mul_example.h
 * \brief MulExample 算子 Kernel 实现，完成向量逐元素相乘 z = x * y
 */
#ifndef MUL_EXAMPLE_H
#define MUL_EXAMPLE_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mul_example_tiling_data.h"
#include "mul_example_tiling_key.h"

namespace NsMulExample {

using namespace AscendC;

// 双缓冲数量，配合 inputQueueX/Y、outputQueueZ 共需 6 块 UB tensor
constexpr int32_t BUFFER_NUM = 2;

template <typename T> class MulExample {
public:
  __aicore__ inline MulExample(){};

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                              const MulExampleTilingData *tilingData);
  __aicore__ inline void Process();

private:
  __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
  __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
  __aicore__ inline void Compute(int64_t currentNum);

private:
  TPipe pipe;
  TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
  TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
  TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;

  GlobalTensor<T> inputGMX;
  GlobalTensor<T> inputGMY;
  GlobalTensor<T> outputGMZ;

  int64_t blockLength_ = 0;
  int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void
MulExample<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                    const MulExampleTilingData *tilingData) {
  // 计算当前核需要处理的元素个数（最后一核可能不足 blockFactor）
  int64_t remainderLength =
      tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
  blockLength_ = (remainderLength > tilingData->blockFactor)
                     ? tilingData->blockFactor
                     : remainderLength;
  ubLength_ = tilingData->ubFactor;

  // 设置各 GM tensor 的全局缓冲区，偏移到当前核负责的起始位置
  inputGMX.SetGlobalBuffer((__gm__ T *)x +
                               tilingData->blockFactor * AscendC::GetBlockIdx(),
                           blockLength_);
  inputGMY.SetGlobalBuffer((__gm__ T *)y +
                               tilingData->blockFactor * AscendC::GetBlockIdx(),
                           blockLength_);
  outputGMZ.SetGlobalBuffer((__gm__ T *)z + tilingData->blockFactor *
                                                AscendC::GetBlockIdx(),
                            blockLength_);

  // 为各 Queue 分配 UB 缓冲区
  pipe.InitBuffer(inputQueueX, BUFFER_NUM, ubLength_ * sizeof(T));
  pipe.InitBuffer(inputQueueY, BUFFER_NUM, ubLength_ * sizeof(T));
  pipe.InitBuffer(outputQueueZ, BUFFER_NUM, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void MulExample<T>::CopyIn(int64_t progress,
                                             int64_t currentNum) {
  // 从 GM 搬运数据到 UB
  AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
  AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
  AscendC::DataCopyParams copyParams;
  copyParams.blockCount = 1;
  copyParams.blockLen = currentNum * sizeof(T);
  copyParams.srcStride = 0;
  copyParams.dstStride = 0;
  AscendC::DataCopyPad(xLocal, inputGMX[progress * ubLength_], copyParams,
                       {false, 0, 0, 0});
  AscendC::DataCopyPad(yLocal, inputGMY[progress * ubLength_], copyParams,
                       {false, 0, 0, 0});
  inputQueueX.EnQue(xLocal);
  inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void MulExample<T>::CopyOut(int64_t progress,
                                              int64_t currentNum) {
  // 将计算结果从 UB 搬运回 GM
  AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
  AscendC::DataCopyParams copyParams;
  copyParams.blockCount = 1;
  copyParams.blockLen = currentNum * sizeof(T);
  copyParams.srcStride = 0;
  copyParams.dstStride = 0;
  AscendC::DataCopyPad(outputGMZ[progress * ubLength_], zLocal, copyParams);
  outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void MulExample<T>::Compute(int64_t currentNum) {
  // 从 Queue 取出 UB 上的输入数据，完成逐元素相乘
  AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
  AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
  AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
  AscendC::Mul(zLocal, xLocal, yLocal, currentNum);
  outputQueueZ.EnQue<T>(zLocal);
  inputQueueX.FreeTensor(xLocal);
  inputQueueY.FreeTensor(yLocal);
}

template <typename T> __aicore__ inline void MulExample<T>::Process() {
  // 按 ubLength 切分 blockLength，循环执行 CopyIn -> Compute -> CopyOut
  int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
  for (int64_t i = 0; i < loopCount; i++) {
    int64_t currentNum =
        (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
    CopyIn(i, currentNum);
    Compute(currentNum);
    CopyOut(i, currentNum);
  }
}

} // namespace NsMulExample
#endif // MUL_EXAMPLE_H
