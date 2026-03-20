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
 * \file size_custom.h
 * \brief
 */
#ifndef __SIZE_CUSTOM_H__
#define __SIZE_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "size_custom_tiling_data.h"
#include "size_custom_tiling_key.h"

namespace NsSizeCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class SizeCustom {
public:
    __aicore__ inline SizeCustom(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, SizeCustomTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyOut();

private:
    TPipe pipe;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<int64_t> outputGm;
    
    // Tiling参数
    uint32_t inputNdim;        // 输入维度数
    int64_t inputDims[8];      // 输入tensor各维度的大小
};

__aicore__ inline void SizeCustom::Init(GM_ADDR x, GM_ADDR y, SizeCustomTilingData* tilingData)
{
    this->inputNdim = tilingData->inputNdim;
    
    // 拷贝各维度大小
    for (uint32_t i = 0; i < this->inputNdim && i < 8; ++i) {
        this->inputDims[i] = tilingData->inputDims[i];
    }

    outputGm.SetGlobalBuffer((__gm__ int64_t*)y, inputNdim);
    pipe.InitBuffer(outQueue, BUFFER_NUM, this->inputNdim * sizeof(int64_t));
}

__aicore__ inline void SizeCustom::CopyOut()
{
    LocalTensor<int64_t> outLocal = outQueue.DeQue<int64_t>();
    
    // 使用DataCopyPad处理非对齐数据传输
    uint32_t dataSize = this->inputNdim * sizeof(int64_t);
    if (dataSize % 32 == 0) {
        DataCopy(outputGm, outLocal, this->inputNdim);
    } else {
        DataCopyPad(outputGm, outLocal,
                    {1, static_cast<uint16_t>(this->inputNdim * sizeof(int64_t)), 0, 0, 0});
    }
    
    outQueue.FreeTensor(outLocal);
}

__aicore__ inline void SizeCustom::Process()
{
    LocalTensor<int64_t> outLocal = outQueue.AllocTensor<int64_t>();
    
    // 使用普通DataCopy方式将各维度大小写入输出tensor
    // 由于inputDims是编译时常量（来自tiling），我们可以直接写入
    for (uint32_t i = 0; i < this->inputNdim; ++i) {
        outLocal.SetValue(i, this->inputDims[i]);
    }

    outQueue.EnQue<int64_t>(outLocal);
    CopyOut();
}

} // namespace NsSizeCustom
#endif // SIZE_CUSTOM_H
