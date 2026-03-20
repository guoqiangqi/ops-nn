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
 * \file diagflat_custom.h
 * \brief diagflat kernel implementation with MicroAPI and non-aligned support
 */
#ifndef __DIAGFLAT_CUSTOM_H__
#define __DIAGFLAT_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "diagflat_custom_tiling_data.h"
#include "diagflat_custom_tiling_key.h"

namespace NsDiagflatCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t VEC_LEN_FP32 = 64;  // 256 bytes / 4 bytes (float32)
constexpr uint32_t ALIGN_SIZE = 32;    // 32-byte alignment

class DiagflatCustom {
private:
    // Pipe和队列
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    
    // GM Tensor
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm;
    
    // Tiling参数
    uint32_t inputSize;
    uint32_t outputSize;
    int32_t offset;
    uint32_t rowsPerCore;
    uint32_t tileLength;
    uint32_t blockIdx;

public:
    __aicore__ inline DiagflatCustom() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, DiagflatCustomTilingData* tilingData)
    {
        // 获取tiling参数
        this->inputSize = tilingData->inputSize;
        this->outputSize = tilingData->outputSize;
        this->offset = tilingData->offset;
        this->rowsPerCore = tilingData->rowsPerCore;
        this->tileLength = tilingData->tileLength;
        
        // 获取block索引
        this->blockIdx = GetBlockIdx();
        
        // 计算当前core处理的数据范围
        uint32_t rowStartIdx = this->blockIdx * this->rowsPerCore;
        uint32_t rowEndIdx = rowStartIdx + this->rowsPerCore;
        if (rowEndIdx > this->outputSize) {
            rowEndIdx = this->outputSize;
        }
        uint32_t rowsToProcess = rowEndIdx - rowStartIdx;
        
        // 设置GM buffer
        // 输入: 所有core共享同一个输入数据
        inputGm.SetGlobalBuffer((__gm__ float*)x, this->inputSize);
        
        // 输出: 每个core处理特定的行范围
        // 输出矩阵大小为 outputSize * outputSize
        uint32_t outputOffset = rowStartIdx * this->outputSize;
        uint32_t outputLen = rowsToProcess * this->outputSize;
        outputGm.SetGlobalBuffer((__gm__ float*)y + outputOffset, outputLen);
        
        // 初始化队列
        // UB buffer用于存放输入数据和输出行
        uint32_t inputUbSize = this->inputSize * sizeof(float);
        uint32_t outputRowUbSize = this->outputSize * sizeof(float);
        
        // 使用double buffering
        pipe.InitBuffer(inQueue, BUFFER_NUM, inputUbSize);
        pipe.InitBuffer(outQueue, BUFFER_NUM, outputRowUbSize);
    }

    __aicore__ inline void Process()
    {
        // 首先加载输入数据到UB (所有core都需要输入数据)
        CopyInInput();
        
        // 计算当前core处理的行范围
        uint32_t rowStartIdx = this->blockIdx * this->rowsPerCore;
        uint32_t rowEndIdx = rowStartIdx + this->rowsPerCore;
        if (rowEndIdx > this->outputSize) {
            rowEndIdx = this->outputSize;
        }
        
        // 处理每一行
        for (uint32_t rowIdx = rowStartIdx; rowIdx < rowEndIdx; ++rowIdx) {
            ComputeRow(rowIdx);
            CopyOutRow(rowIdx);
        }
    }

private:
    __aicore__ inline void CopyInInput()
    {
        LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        
        // 检查数据大小是否32字节对齐
        uint32_t dataSize = this->inputSize * sizeof(float);
        if (dataSize % ALIGN_SIZE == 0) {
            DataCopy(inputLocal, inputGm, this->inputSize);
        } else {
            // 使用DataCopyPad处理非对齐数据
            DataCopyPad(inputLocal, inputGm, 
                       {1, static_cast<uint16_t>(this->inputSize * sizeof(float)), 0, 0, 0},
                       {false, 0, 0, 0});
        }
        inQueue.EnQue(inputLocal);
    }
    
    __aicore__ inline void ComputeRow(uint32_t rowIdx)
    {
        // 从队列获取输入数据
        LocalTensor<float> inputLocal = inQueue.DeQue<float>();
        LocalTensor<float> outputRowLocal = outQueue.AllocTensor<float>();
        
        // 计算对角线列位置
        int32_t diagCol = static_cast<int32_t>(rowIdx) - this->offset;
        
        // 判断是否有效对角线位置
        bool isValidDiag = (diagCol >= 0) && (diagCol < static_cast<int32_t>(this->inputSize));
        
        // 使用MicroAPI进行计算
        __local_mem__ float* srcPtr = (__local_mem__ float*)inputLocal.GetPhyAddr();
        __local_mem__ float* dstPtr = (__local_mem__ float*)outputRowLocal.GetPhyAddr();
        
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> vregZero;
            AscendC::MicroAPI::RegTensor<float> vregInputVal;
            AscendC::MicroAPI::RegTensor<float> vregOut;
            
            // 初始化zero寄存器
            AscendC::MicroAPI::MaskReg fullMask = 
                AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::Duplicate(vregZero, 0.0f, fullMask);
            
            // 获取对角线值到寄存器 (如果有效)
            if (isValidDiag) {
                AscendC::MicroAPI::DataCopy(vregInputVal, srcPtr + diagCol);
            } else {
                AscendC::MicroAPI::Duplicate(vregInputVal, 0.0f, fullMask);
            }
            
            // 计算完整的向量循环次数和余数
            uint32_t vecLoops = this->outputSize / VEC_LEN_FP32;
            uint32_t tailCount = this->outputSize % VEC_LEN_FP32;
            
            // 处理完整向量
            for (uint16_t j = 0; j < vecLoops; ++j) {
                uint32_t base = j * VEC_LEN_FP32;
                
                // 检查这个向量中是否有对角线位置
                int32_t vecStart = static_cast<int32_t>(base);
                int32_t vecEnd = vecStart + static_cast<int32_t>(VEC_LEN_FP32);
                bool hasDiagInVec = isValidDiag && (diagCol >= vecStart) && (diagCol < vecEnd);
                
                if (hasDiagInVec) {
                    // 需要逐个元素处理，因为对角线在这个向量中
                    for (uint16_t k = 0; k < VEC_LEN_FP32; ++k) {
                        uint32_t colIdx = base + k;
                        if (isValidDiag && (static_cast<int32_t>(colIdx) == diagCol)) {
                            AscendC::MicroAPI::DataCopy(dstPtr + colIdx, vregInputVal, fullMask);
                        } else {
                            AscendC::MicroAPI::DataCopy(dstPtr + colIdx, vregZero, fullMask);
                        }
                    }
                } else {
                    // 整个向量都是0
                    for (uint16_t k = 0; k < VEC_LEN_FP32; ++k) {
                        uint32_t colIdx = base + k;
                        AscendC::MicroAPI::DataCopy(dstPtr + colIdx, vregZero, fullMask);
                    }
                }
            }
            
            // 处理尾部不足向量的部分
            if (tailCount > 0) {
                uint32_t base = vecLoops * VEC_LEN_FP32;
                uint32_t sreg = tailCount;
                AscendC::MicroAPI::MaskReg tailMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
                
                for (uint16_t k = 0; k < tailCount; ++k) {
                    uint32_t colIdx = base + k;
                    if (isValidDiag && (static_cast<int32_t>(colIdx) == diagCol)) {
                        AscendC::MicroAPI::DataCopy(dstPtr + colIdx, vregInputVal, tailMask);
                    } else {
                        AscendC::MicroAPI::DataCopy(dstPtr + colIdx, vregZero, tailMask);
                    }
                }
            }
        }
        
        outQueue.EnQue<float>(outputRowLocal);
        inQueue.EnQue(inputLocal);  // 重新放入队列供下一行使用
    }
    
    __aicore__ inline void CopyOutRow(uint32_t rowIdx)
    {
        LocalTensor<float> outputRowLocal = outQueue.DeQue<float>();
        
        // 计算在GM中的偏移
        uint32_t rowStartIdx = this->blockIdx * this->rowsPerCore;
        uint32_t localRowIdx = rowIdx - rowStartIdx;
        uint32_t gmOffset = localRowIdx * this->outputSize;
        
        // 检查数据大小是否32字节对齐
        uint32_t dataSize = this->outputSize * sizeof(float);
        if (dataSize % ALIGN_SIZE == 0) {
            DataCopy(outputGm[gmOffset], outputRowLocal, this->outputSize);
        } else {
            // 使用DataCopyPad处理非对齐数据
            DataCopyPad(outputGm[gmOffset], outputRowLocal,
                       {1, static_cast<uint16_t>(this->outputSize * sizeof(float)), 0, 0, 0});
        }
        outQueue.FreeTensor(outputRowLocal);
    }
};

} // namespace NsDiagflatCustom
#endif // __DIAGFLAT_CUSTOM_H__
