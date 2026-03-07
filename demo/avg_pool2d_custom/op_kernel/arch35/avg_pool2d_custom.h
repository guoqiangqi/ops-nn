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
 * \file avg_pool2d_custom.h
 * \brief
 */
#ifndef __AVG_POOL2D_CUSTOM_H__
#define __AVG_POOL2D_CUSTOM_H__

#include "kernel_operator.h"
#include "avg_pool2d_custom_tiling_data.h"
#include "avg_pool2d_custom_tiling_key.h"

namespace AvgPool2dOps {

using namespace AscendC;

// Vector length for FP32: 256 / 4 = 64
constexpr uint32_t VL_FP32 = 64;

class KernelAvgPool2d {
private:
    TPipe pipe;
    TQue<TPosition::VECIN, 1> inQueueX;
    TQue<TPosition::VECIN, 1> inQueueSum;
    TQue<TPosition::VECOUT, 1> outQueue;

    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm;

    // Tiling parameters
    uint32_t batch_size;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t kernel_h;
    uint32_t kernel_w;
    uint32_t stride_h;
    uint32_t stride_w;
    uint32_t padding_h;
    uint32_t padding_w;
    uint32_t tile_w;
    uint32_t total_tasks;
    uint32_t tasks_per_core;

    // Pipe buffers
    TBuf<TPosition::VECCALC> sumBuf;
    TBuf<TPosition::VECCALC> cntBuf;

public:
    __aicore__ inline KernelAvgPool2d()
    {}
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, AvgPool2dCustomTilingData* tiling_data)
    {
        this->batch_size = tiling_data->batch_size;
        this->height = tiling_data->height;
        this->width = tiling_data->width;
        this->channels = tiling_data->channels;
        this->out_h = tiling_data->out_h;
        this->out_w = tiling_data->out_w;
        this->kernel_h = tiling_data->kernel_h;
        this->kernel_w = tiling_data->kernel_w;
        this->stride_h = tiling_data->stride_h;
        this->stride_w = tiling_data->stride_w;
        this->padding_h = tiling_data->padding_h;
        this->padding_w = tiling_data->padding_w;
        this->tile_w = tiling_data->tile_w;
        this->total_tasks = tiling_data->total_tasks;
        this->tasks_per_core = tiling_data->tasks_per_core;

        // Set global memory buffers
        uint32_t totalInputElements = batch_size * height * width * channels;
        uint32_t totalOutputElements = batch_size * out_h * out_w * channels;

        inputGm.SetGlobalBuffer((__gm__ float*)input_ptr, totalInputElements);
        outputGm.SetGlobalBuffer((__gm__ float*)output_ptr, totalOutputElements);

        // Initialize pipe buffer queues
        uint32_t windowsPerLoad = (tile_w / stride_w > 1) ? tile_w / stride_w : 1;

        pipe.InitBuffer(inQueueX, 1, tile_w * channels * sizeof(float));
        pipe.InitBuffer(outQueue, 1, windowsPerLoad * channels * sizeof(float));
        pipe.InitBuffer(sumBuf, windowsPerLoad * channels * sizeof(float));
        pipe.InitBuffer(cntBuf, windowsPerLoad * channels * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        uint32_t pid = AscendC::GetBlockIdx();
        uint32_t taskStart = pid * tasks_per_core;
        uint32_t taskEnd = taskStart + tasks_per_core;
        if (taskEnd > total_tasks) {
            taskEnd = total_tasks;
        }

        uint32_t windowsPerLoad = (tile_w / stride_w > 1) ? tile_w / stride_w : 1;
        uint32_t groupsPerRow = (out_w + windowsPerLoad - 1) / windowsPerLoad;

        for (uint32_t taskId = taskStart; taskId < taskEnd; taskId++) {
            // Decode task
            uint32_t b = taskId / (out_h * groupsPerRow);
            uint32_t tmp = taskId % (out_h * groupsPerRow);
            uint32_t oh = tmp / groupsPerRow;
            uint32_t owGroup = tmp % groupsPerRow;
            uint32_t ow0 = owGroup * windowsPerLoad;

            // Clear accumulators
            Compute1(windowsPerLoad);

            // Pooling with padding and stride
            for (uint32_t kh = 0; kh < kernel_h; kh++) {
                int32_t ih = oh * stride_h - padding_h + kh;

                if (ih < 0 || ih >= height) {
                    continue;
                }

                for (uint32_t w = 0; w < windowsPerLoad; w++) {
                    uint32_t ow = ow0 + w;
                    if (ow >= out_w) {
                        continue;
                    }

                    int32_t w0 = ow * stride_w - padding_w;

                    for (uint32_t kw = 0; kw < kernel_w; kw++) {
                        int32_t iw = w0 + kw;

                        if (iw < 0 || iw >= width) {
                            continue;
                        }

                        uint32_t base = b * height * width * channels + ih * width * channels + iw * channels;

                        CopyIn1(base);
                        Compute2(w);
                    }
                }
            }

            // Divide sum by count
            Compute3(windowsPerLoad);

            // Store
            CopyOut1(b, oh, ow0, windowsPerLoad);
        }
    }

private:
    __aicore__ inline void CopyIn1(uint32_t base)
    {
        AscendC::LocalTensor<float> inputLocal = inQueueX.AllocTensor<float>();
        AscendC::DataCopy(inputLocal, inputGm[base], channels);
        inQueueX.EnQue(inputLocal);
    }

    __aicore__ inline void Compute1(uint32_t windowsPerLoad)
    {
        AscendC::LocalTensor<float> sumLocal = sumBuf.Get<float>();
        AscendC::LocalTensor<float> cntLocal = cntBuf.Get<float>();

        AscendC::Duplicate(sumLocal, 0.0f, windowsPerLoad * channels);
        AscendC::Duplicate(cntLocal, 0.0f, windowsPerLoad * channels);
    }

    __aicore__ inline void Compute2(uint32_t w)
    {
        AscendC::LocalTensor<float> inputLocal = inQueueX.DeQue<float>();
        AscendC::LocalTensor<float> sumLocal = sumBuf.Get<float>();
        AscendC::LocalTensor<float> cntLocal = cntBuf.Get<float>();
        uint16_t loopTimes = (channels + VL_FP32 - 1) / VL_FP32;
        __local_mem__ float* input = (__local_mem__ float*)inputLocal.GetPhyAddr();
        __local_mem__ float* sum = (__local_mem__ float*)sumLocal.GetPhyAddr();
        __local_mem__ float* cnt = (__local_mem__ float*)cntLocal.GetPhyAddr();
        uint32_t offset = w * channels;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> inputReg;
            AscendC::MicroAPI::RegTensor<float> sumReg;
            AscendC::MicroAPI::RegTensor<float> cntReg;
            AscendC::MicroAPI::MaskReg pMask;
            uint32_t sreg0 = static_cast<uint32_t>(channels);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg0);
                AscendC::MicroAPI::DataCopy(inputReg, (__local_mem__ float*)input + i * VL_FP32);
                AscendC::MicroAPI::DataCopy(sumReg, (__local_mem__ float*)sum + offset + i * VL_FP32);
                AscendC::MicroAPI::DataCopy(cntReg, (__local_mem__ float*)cnt + offset + i * VL_FP32);
                AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    sumReg, sumReg, inputReg, pMask);
                AscendC::MicroAPI::Adds<float, float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    cntReg, cntReg, 1.0f, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)sum + i * VL_FP32, sumReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)cnt + i * VL_FP32, cntReg, pMask);
            }
        }
        inQueueX.FreeTensor(inputLocal);
    }

    __aicore__ inline void Compute3(uint32_t windowsPerLoad)
    {
        AscendC::LocalTensor<float> sumLocal = sumBuf.Get<float>();
        AscendC::LocalTensor<float> cntLocal = cntBuf.Get<float>();
        AscendC::LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();
        __local_mem__ float* output = (__local_mem__ float*)outputLocal.GetPhyAddr();
        __local_mem__ float* sum = (__local_mem__ float*)sumLocal.GetPhyAddr();
        __local_mem__ float* cnt = (__local_mem__ float*)cntLocal.GetPhyAddr();
        uint16_t loopTimes = (windowsPerLoad * channels + VL_FP32 - 1) / VL_FP32;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> outputReg;
            AscendC::MicroAPI::RegTensor<float> sumReg;
            AscendC::MicroAPI::RegTensor<float> cntReg;
            AscendC::MicroAPI::MaskReg pMask;
            uint32_t sreg0 = static_cast<uint32_t>(windowsPerLoad * channels);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg0);
                AscendC::MicroAPI::DataCopy(outputReg, (__local_mem__ float*)output + i * VL_FP32);
                AscendC::MicroAPI::DataCopy(sumReg, (__local_mem__ float*)sum + i * VL_FP32);
                AscendC::MicroAPI::DataCopy(cntReg, (__local_mem__ float*)cnt + i * VL_FP32);
                AscendC::MicroAPI::Div<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    outputReg, sumReg, cntReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)output + i * VL_FP32, outputReg, pMask);
            }
        }

        outQueue.EnQue(outputLocal);
    }

    __aicore__ inline void CopyOut1(uint32_t b, uint32_t oh, uint32_t ow0, uint32_t windowsPerLoad)
    {
        AscendC::LocalTensor<float> outputLocal = outQueue.DeQue<float>();

        for (uint32_t w = 0; w < windowsPerLoad; w++) {
            uint32_t ow = ow0 + w;
            if (ow < out_w) {
                uint32_t outBase = b * out_h * out_w * channels + oh * out_w * channels + ow * channels;
                AscendC::DataCopy(outputGm[outBase], outputLocal[w * channels], channels);
            }
        }

        outQueue.FreeTensor(outputLocal);
    }
};
}; // namespace AvgPool2dOps

#endif // __AVG_POOL2D_CUSTOM_H__
