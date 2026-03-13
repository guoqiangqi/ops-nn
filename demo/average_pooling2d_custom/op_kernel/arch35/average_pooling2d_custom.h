#ifndef __AVERAGE_POOLING_2D_CUSTOM_H__
#define __AVERAGE_POOLING_2D_CUSTOM_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "average_pooling2d_custom_tiling_data.h"
#include "average_pooling2d_custom_tiling_key.h"

namespace NsAveragePooling2dCustom {

using namespace AscendC;

constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

class AveragePooling2dCustom {
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> sumBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> cntBuf;

    AscendC::GlobalTensor<float> inputGm;
    AscendC::GlobalTensor<float> outputGm;

    uint32_t batchSize;
    uint32_t height;
    uint32_t width;
    uint32_t channels;
    uint32_t outH;
    uint32_t outW;
    uint32_t kernelH;
    uint32_t kernelW;
    uint32_t strideH;
    uint32_t strideW;
    uint32_t paddingH;
    uint32_t paddingW;
    uint32_t tileW;
    uint32_t totalTasks;
    uint32_t tasksPerCore;
    uint32_t windowsPerLoad;
    uint32_t groupsPerRow;

public:
    __aicore__ inline AveragePooling2dCustom() {}

    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr,
                                const AveragePooling2dCustomTilingData* tiling_data)
    {
        this->batchSize = tiling_data->batchSize;
        this->height = tiling_data->height;
        this->width = tiling_data->width;
        this->channels = tiling_data->channels;
        this->outH = tiling_data->outH;
        this->outW = tiling_data->outW;
        this->kernelH = tiling_data->kernelH;
        this->kernelW = tiling_data->kernelW;
        this->strideH = tiling_data->strideH;
        this->strideW = tiling_data->strideW;
        this->paddingH = tiling_data->paddingH;
        this->paddingW = tiling_data->paddingW;
        this->tileW = tiling_data->tileW;
        this->totalTasks = tiling_data->totalTasks;
        this->tasksPerCore = tiling_data->tasksPerCore;

        this->windowsPerLoad = (this->tileW / this->strideW > 1) ? this->tileW / this->strideW : 1;
        this->groupsPerRow = (this->outW + this->windowsPerLoad - 1) / this->windowsPerLoad;

        uint32_t totalInputElements = batchSize * height * width * channels;
        uint32_t totalOutputElements = batchSize * outH * outW * channels;

        inputGm.SetGlobalBuffer((__gm__ float*)input_ptr, totalInputElements);
        outputGm.SetGlobalBuffer((__gm__ float*)output_ptr, totalOutputElements);

        uint32_t channelsAligned = ((channels * sizeof(float) + 31) / 32) * 32 / sizeof(float);
        uint32_t wplChannelsAligned = ((windowsPerLoad * channels * sizeof(float) + 31) / 32) * 32 / sizeof(float);

        pipe.InitBuffer(inQueue, 1, channelsAligned * sizeof(float));
        pipe.InitBuffer(outQueue, 1, wplChannelsAligned * sizeof(float));
        pipe.InitBuffer(sumBuf, wplChannelsAligned * sizeof(float));
        pipe.InitBuffer(cntBuf, wplChannelsAligned * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        uint32_t pid = AscendC::GetBlockIdx();
        uint32_t taskStart = pid * tasksPerCore;
        uint32_t taskEnd = taskStart + tasksPerCore;
        if (taskEnd > totalTasks) {
            taskEnd = totalTasks;
        }

        for (uint32_t taskId = taskStart; taskId < taskEnd; taskId++) {
            uint32_t b = taskId / (outH * groupsPerRow);
            uint32_t tmp = taskId % (outH * groupsPerRow);
            uint32_t oh = tmp / groupsPerRow;
            uint32_t owGroup = tmp % groupsPerRow;
            uint32_t ow0 = owGroup * windowsPerLoad;

            ComputeClear();

            for (uint32_t kh = 0; kh < kernelH; kh++) {
                int32_t ih = static_cast<int32_t>(oh * strideH) - static_cast<int32_t>(paddingH) + static_cast<int32_t>(kh);

                if (ih < 0 || ih >= static_cast<int32_t>(height)) {
                    continue;
                }

                for (uint32_t w = 0; w < windowsPerLoad; w++) {
                    uint32_t ow = ow0 + w;
                    if (ow >= outW) {
                        continue;
                    }

                    int32_t w0 = static_cast<int32_t>(ow * strideW) - static_cast<int32_t>(paddingW);

                    for (uint32_t kw = 0; kw < kernelW; kw++) {
                        int32_t iw = w0 + static_cast<int32_t>(kw);

                        if (iw < 0 || iw >= static_cast<int32_t>(width)) {
                            continue;
                        }

                        uint32_t base = b * height * width * channels +
                                        static_cast<uint32_t>(ih) * width * channels +
                                        static_cast<uint32_t>(iw) * channels;

                        CopyIn(base);
                        ComputeAccum(w);
                    }
                }
            }

            ComputeDiv();
            CopyOut(b, oh, ow0);
        }
    }

private:
    __aicore__ inline void ComputeClear()
    {
        AscendC::LocalTensor<float> sumLocal = sumBuf.Get<float>();
        AscendC::LocalTensor<float> cntLocal = cntBuf.Get<float>();
        uint32_t count = windowsPerLoad * channels;

        __local_mem__ float* sumPtr = (__local_mem__ float*)sumLocal.GetPhyAddr();
        __local_mem__ float* cntPtr = (__local_mem__ float*)cntLocal.GetPhyAddr();
        uint32_t sreg1 = count;
        uint32_t sreg2 = count;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> zeroReg;
            AscendC::MicroAPI::MaskReg pMask;

            AscendC::MicroAPI::Duplicate(zeroReg, 0.0f);

            uint16_t loopTimes = ops::CeilDiv(static_cast<uint32_t>(count * sizeof(float)),
                                              static_cast<uint32_t>(platform::GetVRegSize()));

            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg1);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)sumPtr + i * VL_FP32, zeroReg, pMask);
            }
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg2);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)cntPtr + i * VL_FP32, zeroReg, pMask);
            }
        }
    }

    __aicore__ inline void CopyIn(uint32_t gmOffset)
    {
        AscendC::LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopyPad(inputLocal, inputGm[gmOffset],
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(channels * sizeof(float)), 0, 0},
                             AscendC::DataCopyPadParams{false, 0, 0, 0});
        inQueue.EnQue(inputLocal);
    }

    __aicore__ inline void ComputeAccum(uint32_t windowIdx)
    {
        AscendC::LocalTensor<float> inputLocal = inQueue.DeQue<float>();
        AscendC::LocalTensor<float> sumLocal = sumBuf.Get<float>();
        AscendC::LocalTensor<float> cntLocal = cntBuf.Get<float>();

        uint32_t offset = windowIdx * channels;

        __local_mem__ float* inPtr = (__local_mem__ float*)inputLocal.GetPhyAddr();
        __local_mem__ float* sumPtr = (__local_mem__ float*)sumLocal.GetPhyAddr() + offset;
        __local_mem__ float* cntPtr = (__local_mem__ float*)cntLocal.GetPhyAddr() + offset;

        uint32_t sreg1 = channels;
        uint32_t sreg2 = channels;

        uint16_t loopTimes = ops::CeilDiv(static_cast<uint32_t>(channels * sizeof(float)),
                                          static_cast<uint32_t>(platform::GetVRegSize()));

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> inReg;
            AscendC::MicroAPI::RegTensor<float> sumReg;
            AscendC::MicroAPI::RegTensor<float> cntReg;
            AscendC::MicroAPI::MaskReg pMask;

            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg1);
                AscendC::MicroAPI::DataCopy(inReg, (__local_mem__ float*)inPtr + i * VL_FP32);
                AscendC::MicroAPI::DataCopy(sumReg, (__local_mem__ float*)sumPtr + i * VL_FP32);
                AscendC::MicroAPI::Add<float>(sumReg, sumReg, inReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)sumPtr + i * VL_FP32, sumReg, pMask);
            }
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg2);
                AscendC::MicroAPI::DataCopy(cntReg, (__local_mem__ float*)cntPtr + i * VL_FP32);
                AscendC::MicroAPI::Adds<float>(cntReg, cntReg, 1.0f, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)cntPtr + i * VL_FP32, cntReg, pMask);
            }
        }

        inQueue.FreeTensor(inputLocal);
    }

    __aicore__ inline void ComputeDiv()
    {
        AscendC::LocalTensor<float> sumLocal = sumBuf.Get<float>();
        AscendC::LocalTensor<float> cntLocal = cntBuf.Get<float>();
        AscendC::LocalTensor<float> outLocal = outQueue.AllocTensor<float>();

        uint32_t count = windowsPerLoad * channels;

        __local_mem__ float* sumPtr = (__local_mem__ float*)sumLocal.GetPhyAddr();
        __local_mem__ float* cntPtr = (__local_mem__ float*)cntLocal.GetPhyAddr();
        __local_mem__ float* outPtr = (__local_mem__ float*)outLocal.GetPhyAddr();

        uint32_t sreg = count;

        uint16_t loopTimes = ops::CeilDiv(static_cast<uint32_t>(count * sizeof(float)),
                                          static_cast<uint32_t>(platform::GetVRegSize()));

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> sumReg;
            AscendC::MicroAPI::RegTensor<float> cntReg;
            AscendC::MicroAPI::RegTensor<float> outReg;
            AscendC::MicroAPI::MaskReg pMask;

            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg);
                AscendC::MicroAPI::DataCopy(sumReg, (__local_mem__ float*)sumPtr + i * VL_FP32);
                AscendC::MicroAPI::DataCopy(cntReg, (__local_mem__ float*)cntPtr + i * VL_FP32);
                AscendC::MicroAPI::Div<float>(outReg, sumReg, cntReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)outPtr + i * VL_FP32, outReg, pMask);
            }
        }

        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void CopyOut(uint32_t b, uint32_t oh, uint32_t ow0)
    {
        AscendC::LocalTensor<float> outLocal = outQueue.DeQue<float>();

        for (uint32_t w = 0; w < windowsPerLoad; w++) {
            uint32_t ow = ow0 + w;
            if (ow < outW) {
                uint32_t outBase = b * outH * outW * channels +
                                   oh * outW * channels +
                                   ow * channels;
                AscendC::DataCopyPad(outputGm[outBase], outLocal[w * channels],
                                     AscendC::DataCopyParams{1, static_cast<uint16_t>(channels * sizeof(float)), 0, 0});
            }
        }

        outQueue.FreeTensor(outLocal);
    }
};

} // namespace NsAveragePooling2dCustom
#endif // __AVERAGE_POOLING_2D_CUSTOM_H__
