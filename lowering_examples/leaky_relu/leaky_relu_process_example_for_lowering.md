### Example input dsl
```python
import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def leaky_relu_kernel(
    input_ptr,
    output_ptr,
    elements_per_core,
    tile_size,
    inner_loops,
    negative_slope,
):
    pid = tl.program_id(0)
    core_start = pid * elements_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    x_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        with tl.copyin():
            tl.load(input_ptr + offsets, x_ub)

        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_pos = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_neg = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_x, x_ub[base])
                    tl.micro.vmax_scalar(vreg_pos, vreg_x, 0.0)
                    tl.micro.vclamp_max(vreg_neg, vreg_x, 0.0)
                    tl.micro.vmul_scalar(vreg_neg, vreg_neg, negative_slope)
                    tl.micro.vadd(vreg_out, vreg_pos, vreg_neg)
                    tl.micro.storefromreg(out_ub[base], vreg_out)

        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def leaky_relu_host(x: torch.Tensor, output: torch.Tensor, negative_slope: float):
    total_elems = x.numel()
    n_cores = 16
    elements_per_core = total_elems // n_cores
    tile_size = 2048
    inner_loops = elements_per_core // tile_size

    leaky_relu_kernel[n_cores](
        x,
        output,
        elements_per_core,
        tile_size,
        inner_loops,
        negative_slope,
    )
```

### Example input AscendC
```
#include "kernel_operator.h"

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
        // TODO implemented
    }
};

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelLeakyRelu op;
    op.Init(x, y, tiling_data.elementsPerCore, tiling_data.tileSize, tiling_data.innerLoops, tiling_data.alpha);
    op.Process();
}
```

### Example output AscendC
```
#include "kernel_operator.h"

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
                                              const int64_t count)
    {
        if (count <= 0) {
            return;
        }
        uint16_t loopTimes =
            ops::CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                         static_cast<int64_t>(GetVRegSize()));
        __local_mem__ float* src = (__local_mem__ float*)xLocal.GetPhyAddr();
        __local_mem__ float* dst = (__local_mem__ float*)outLocal.GetPhyAddr();

        __VEC_SCOPE__ 
        {
            AscendC::MicroAPI::RegTensor<float> xReg;
            AscendC::MicroAPI::RegTensor<float> posReg;
            AscendC::MicroAPI::RegTensor<float> negReg;
            AscendC::MicroAPI::RegTensor<float> outReg;
            AscendC::MicroAPI::MaskReg pMask;

            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(static_cast<uint32_t>(count));

                AscendC::MicroAPI::DataCopy(xReg, (__local_mem__ float*)src + i * VL_FP32);
                AscendC::MicroAPI::Maxs<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    posReg, xReg, 0.0f, pMask);
                AscendC::MicroAPI::Mins<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    negReg, xReg, 0.0f, pMask);
                AscendC::MicroAPI::Muls<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    negReg, negReg, this->alpha, pMask);

                AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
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
```
