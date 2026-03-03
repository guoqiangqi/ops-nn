#include "kernel_operator.h"
#include "../inc/platform.h"

constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

class KernelLeakyRelu {
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue;
    AscendC::GlobalTensor<float> inputGm;
    AscendC::GlobalTensor<float> outputGm;
    uint32_t elementsPerCore;
    uint32_t tileSize;
    uint32_t innerLoops;
    float alpha;

public:
    __aicore__ inline KernelLeakyRelu() {}
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, uint32_t elementsPerCore, uint32_t tileSize, uint32_t innerLoops, float alpha)
    {
        this->elementsPerCore = elementsPerCore;
        this->tileSize = tileSize;
        this->innerLoops = innerLoops;
        this->alpha = alpha;

        uint32_t start = elementsPerCore * AscendC::GetBlockIdx();
        uint32_t totalElements = elementsPerCore;
        inputGm.SetGlobalBuffer((__gm__ float *)input_ptr + start, totalElements);
        outputGm.SetGlobalBuffer((__gm__ float *)output_ptr + start, totalElements);

        pipe.InitBuffer(inQueue, 1, this->tileSize * sizeof(float));
        pipe.InitBuffer(outQueue, 1, this->tileSize * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->innerLoops; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void VFComputeLeakyRelu(const AscendC::LocalTensor<float>& xLocal,
                                              const AscendC::LocalTensor<float>& outLocal,
                                              uint32_t count)
    {
        if (count <= 0) {
            return;
        }
        uint16_t loopTimes =
            ops::CeilDiv(static_cast<uint32_t>(count * sizeof(float)),
                         static_cast<uint32_t>(platform::GetVRegSize()));
        __local_mem__ float* src = (__local_mem__ float*)xLocal.GetPhyAddr();
        __local_mem__ float* dst = (__local_mem__ float*)outLocal.GetPhyAddr();
        float zero = 0;

        __VEC_SCOPE__ 
        {
            AscendC::MicroAPI::RegTensor<float> xReg;
            AscendC::MicroAPI::RegTensor<float> posReg;
            AscendC::MicroAPI::RegTensor<float> negReg;
            AscendC::MicroAPI::RegTensor<float> outReg;
            AscendC::MicroAPI::MaskReg pMask;

            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(count);

                AscendC::MicroAPI::DataCopy(xReg, (__local_mem__ float*)src + i * VL_FP32);
                AscendC::MicroAPI::Maxs<float>(
                    posReg, xReg, zero, pMask);
                AscendC::MicroAPI::Mins<float>(
                    negReg, xReg, zero, pMask);
                AscendC::MicroAPI::Muls<float>(
                    negReg, negReg, this->alpha, pMask);

                AscendC::MicroAPI::Add<float>(
                    outReg, posReg, negReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + i * VL_FP32, outReg, pMask);
            }
        }
    }

    __aicore__ inline void CopyIn(uint32_t idx)
    {
        AscendC::LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopy(xLocal, inputGm[idx * this->tileSize], this->tileSize);
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t idx)
    {
        AscendC::LocalTensor<float> xLocal = inQueue.DeQue<float>();
        AscendC::LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
        VFComputeLeakyRelu(xLocal, outLocal, this->tileSize);

        outQueue.EnQue<float>(outLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t idx)
    {
        AscendC::LocalTensor<float> outLocal = outQueue.DeQue<float>();
        AscendC::DataCopy(outputGm[idx * this->tileSize], outLocal, this->tileSize);
        outQueue.FreeTensor(outLocal);
    }
};

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelLeakyRelu op;
    op.Init(x, y, tiling_data.elementsPerCore, tiling_data.tileSize, tiling_data.innerLoops, tiling_data.alpha);
    op.Process();
}