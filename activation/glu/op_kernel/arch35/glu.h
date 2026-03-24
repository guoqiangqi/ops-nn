/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License; Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file glu.h
 * \brief GLU算子Kernel类定义
 */
#ifndef GLU_KERNEL_H_
#define GLU_KERNEL_H_

#include "kernel_operator.h"
#include "arch35/glu_tiling_key.h"

namespace Glu {
using namespace AscendC;

// 迭代一：GLU Kernel类（支持FP16）
template <typename T>
class KernelGlu {
public:
    __aicore__ inline KernelGlu() {}
    __aicore__ inline ~KernelGlu() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const GluTilingData& tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t blockId, uint32_t tileLength);
    __aicore__ inline void Compute(uint32_t tileLength);
    __aicore__ inline void CopyOut(uint32_t blockId, uint32_t tileLength);

private:
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    const GluTilingData* tilingData;

    uint32_t blockId;
    uint32_t blockDim;

    // UB缓冲区
    LocalTensor<T> ubInputX;
    LocalTensor<T> ubInputA;
    LocalTensor<T> ubInputB;
    LocalTensor<T> ubSigmoidB;
    LocalTensor<T> ubOutput;

    // 临时缓冲区（用于Sigmoid计算）
    TBuf<QuePosition::VEQUE> sigmoidTempBuf;
};

} // namespace Glu
#endif // GLU_KERNEL_H_
