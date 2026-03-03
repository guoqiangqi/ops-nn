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
 * \file custom_leaky_relu_apt.cpp
 * \brief Leaky ReLU算子Kernel实现 - Pass 4: Non-aligned Pass
 * \details 处理非32字节对齐的数据传输，使用DataCopyPad进行尾部数据处理
 */

#include "kernel_operator.h"
#include "custom_leaky_relu_tiling_data.h"
#include "../inc/platform.h"

// 计算VL_FP32: 向量寄存器大小 / float类型大小 = 256 / 4 = 64
constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

/**
 * \class KernelLeakyRelu
 * \brief Leaky ReLU算子的Kernel类
 */
class KernelLeakyRelu {
private:
    // Pipe和队列声明
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue;
    
    // GM Tensor声明
    AscendC::GlobalTensor<float> inputGm;
    AscendC::GlobalTensor<float> outputGm;
    
    // Tiling参数
    uint32_t elementsPerCore;  // 每个核处理的元素总数
    uint32_t tileSize;         // 完整tile大小（32字节对齐）
    uint32_t innerLoops;       // 完整tile的循环次数
    uint32_t tailSize;         // 尾部剩余元素数（可能非对齐）
    float alpha;               // Leaky ReLU负斜率参数

public:
    __aicore__ inline KernelLeakyRelu() {}

    /**
     * \brief Init方法 - 初始化Kernel
     */
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, CustomLeakyReluTilingData* tiling_data)
    {
        this->elementsPerCore = tiling_data->elementsPerCore;
        this->tileSize = tiling_data->tileSize;
        this->innerLoops = tiling_data->innerLoops;
        this->tailSize = tiling_data->tailSize;
        this->alpha = tiling_data->alpha;

        uint32_t start = elementsPerCore * AscendC::GetBlockIdx();
        uint32_t totalElements = elementsPerCore;
        
        inputGm.SetGlobalBuffer((__gm__ float *)input_ptr + start, totalElements);
        outputGm.SetGlobalBuffer((__gm__ float *)output_ptr + start, totalElements);

        pipe.InitBuffer(inQueue, 1, this->tileSize * sizeof(float));
        pipe.InitBuffer(outQueue, 1, this->tileSize * sizeof(float));
    }

    /**
     * \brief Process方法 - 主处理流程
     * \details 循环处理所有完整tile，然后处理尾部非对齐数据
     */
    __aicore__ inline void Process()
    {
        // 处理所有完整tile（32字节对齐）
        for (uint32_t i = 0; i < this->innerLoops; ++i) {
            CopyIn(i, this->tileSize);      // 从GM拷贝输入数据到UB
            Compute(this->tileSize);          // 执行Leaky ReLU计算
            CopyOut(i, this->tileSize);     // 从UB拷贝结果到GM
        }
        
        // 处理尾部非对齐数据（如果有）
        if (this->tailSize > 0) {
            CopyInTail(this->innerLoops * this->tileSize, this->tailSize);
            Compute(this->tailSize);
            CopyOutTail(this->innerLoops * this->tileSize, this->tailSize);
        }
    }

private:
    /**
     * \brief VFComputeLeakyRelu - 使用MicroAPI实现Leaky ReLU计算
     * \param xLocal 输入LocalTensor（UB中）
     * \param outLocal 输出LocalTensor（UB中）
     * \param count 需要处理的元素数量
     */
    __aicore__ inline void VFComputeLeakyRelu(const AscendC::LocalTensor<float>& xLocal,
                                              const AscendC::LocalTensor<float>& outLocal,
                                              uint32_t count)
    {
        if (count <= 0) {
            return;
        }
        
        // 计算循环次数: 向上取整(count * sizeof(float) / VRegSize)
        uint16_t loopTimes =
            ops::CeilDiv(static_cast<uint32_t>(count * sizeof(float)),
                        static_cast<uint32_t>(platform::GetVRegSize()));
        
        // 获取物理地址
        __local_mem__ float* src = (__local_mem__ float*)xLocal.GetPhyAddr();
        __local_mem__ float* dst = (__local_mem__ float*)outLocal.GetPhyAddr();
        float zero = 0.0f;

        // 向量计算作用域
        __VEC_SCOPE__ 
        {
            // 声明向量寄存器
            AscendC::MicroAPI::RegTensor<float> xReg;
            AscendC::MicroAPI::RegTensor<float> posReg;
            AscendC::MicroAPI::RegTensor<float> negReg;
            AscendC::MicroAPI::RegTensor<float> outReg;
            AscendC::MicroAPI::MaskReg pMask;

            // 循环处理所有数据
            for (uint16_t i = 0; i < loopTimes; ++i) {
                // 更新掩码，处理边界情况
                pMask = AscendC::MicroAPI::UpdateMask<float>(count);

                // 1. 从UB加载数据到向量寄存器
                AscendC::MicroAPI::DataCopy(xReg, (__local_mem__ float*)src + i * VL_FP32);
                
                // 2. 计算正部: pos = max(x, 0)
                AscendC::MicroAPI::Maxs<float>(posReg, xReg, zero, pMask);
                
                // 3. 计算负部: neg = min(x, 0)
                AscendC::MicroAPI::Mins<float>(negReg, xReg, zero, pMask);
                
                // 4. 负部乘以alpha: neg = neg * alpha
                AscendC::MicroAPI::Muls<float>(negReg, negReg, this->alpha, pMask);

                // 5. 合并结果: out = pos + neg
                AscendC::MicroAPI::Add<float>(outReg, posReg, negReg, pMask);
                
                // 6. 将结果从向量寄存器存储回UB
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + i * VL_FP32, outReg, pMask);
            }
        }
    }

    /**
     * \brief CopyIn - 从Global Memory拷贝对齐数据到Unified Buffer
     * \param idx 当前tile的索引
     * \param copyLen 拷贝的元素数量
     */
    __aicore__ inline void CopyIn(uint32_t idx, uint32_t copyLen)
    {
        // 分配UB中的tensor
        AscendC::LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        
        // 从GM拷贝数据到UB（对齐数据传输）
        AscendC::DataCopy(xLocal, inputGm[idx * this->tileSize], copyLen);
        
        // 将tensor放入输入队列
        inQueue.EnQue(xLocal);
    }

    /**
     * \brief CopyInTail - 从Global Memory拷贝非对齐尾部数据到Unified Buffer
     * \param offset 偏移量（元素数）
     * \param copyLen 拷贝的元素数量
     * 
     * 使用DataCopyPad处理非32字节对齐的数据传输
     */
    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen)
    {
        // 分配UB中的tensor
        AscendC::LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        
        // 使用DataCopyPad处理非对齐数据传输
        // DataCopyPad需要DataCopyParams参数来指定传输参数
        // DataCopyPadParams构造: (isPad, leftPadding, rightPadding, paddingValue)
        AscendC::DataCopyPad(xLocal, inputGm[offset], 
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
                             AscendC::DataCopyPadParams{false, 0, 0, 0});
        
        // 将tensor放入输入队列
        inQueue.EnQue(xLocal);
    }

    /**
     * \brief Compute - 执行Leaky ReLU计算
     * \param computeLen 计算的元素数量
     */
    __aicore__ inline void Compute(uint32_t computeLen)
    {
        // 从输入队列获取tensor
        AscendC::LocalTensor<float> xLocal = inQueue.DeQue<float>();
        
        // 分配输出tensor
        AscendC::LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
        
        // 执行Leaky ReLU计算
        VFComputeLeakyRelu(xLocal, outLocal, computeLen);

        // 将结果放入输出队列
        outQueue.EnQue<float>(outLocal);
        
        // 释放输入tensor
        inQueue.FreeTensor(xLocal);
    }

    /**
     * \brief CopyOut - 从Unified Buffer拷贝对齐结果到Global Memory
     * \param idx 当前tile的索引
     * \param copyLen 拷贝的元素数量
     */
    __aicore__ inline void CopyOut(uint32_t idx, uint32_t copyLen)
    {
        // 从输出队列获取结果tensor
        AscendC::LocalTensor<float> outLocal = outQueue.DeQue<float>();
        
        // 从UB拷贝结果到GM（对齐数据传输）
        AscendC::DataCopy(outputGm[idx * this->tileSize], outLocal, copyLen);
        
        // 释放输出tensor
        outQueue.FreeTensor(outLocal);
    }

    /**
     * \brief CopyOutTail - 从Unified Buffer拷贝非对齐尾部结果到Global Memory
     * \param offset 偏移量（元素数）
     * \param copyLen 拷贝的元素数量
     * 
     * 使用DataCopyPad处理非32字节对齐的数据传输
     */
    __aicore__ inline void CopyOutTail(uint32_t offset, uint32_t copyLen)
    {
        // 从输出队列获取结果tensor
        AscendC::LocalTensor<float> outLocal = outQueue.DeQue<float>();
        
        // 使用DataCopyPad处理非对齐数据传输
        // DataCopyPad需要DataCopyParams参数来指定传输参数
        AscendC::DataCopyPad(outputGm[offset], outLocal, 
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0});
        
        // 释放输出tensor
        outQueue.FreeTensor(outLocal);
    }
};

/**
 * \brief Kernel入口函数
 */
extern "C" __global__ __aicore__ void custom_leaky_relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(CustomLeakyReluTilingData);
    GET_TILING_DATA_WITH_STRUCT(CustomLeakyReluTilingData, tilingData, tiling);
    KernelLeakyRelu op;
    op.Init(x, y, &tilingData);
    op.Process();
}
