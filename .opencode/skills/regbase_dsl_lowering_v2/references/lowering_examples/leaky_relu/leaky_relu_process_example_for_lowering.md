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
```python
# op_kernel/arch35/leaky_relu.h
kernel_class_src="""
#ifndef __leaky_relu_H__
#define __leaky_relu_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "leaky_relu_tiling_data.h"
#include "leaky_relu_tiling_key.h"

namespace LeakyReluOps {

using namespace AscendC;

// 计算VL_FP32: 向量寄存器大小 / float类型大小 = 256 / 4 = 64
constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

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

    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, LeakyReluTilingData* tiling_data)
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

    __aicore__ inline void Process()
    {
        // TODO: implemented
    }
};
} // namespace LeakyReluOps
#endif // leaky_relu_H
"""
```

### Example output AscendC
```python
# op_kernel/arch35/leaky_relu.h
kernel_class_src="""
#ifndef __leaky_relu_H__
#define __leaky_relu_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "leaky_relu_tiling_data.h"
#include "leaky_relu_tiling_key.h"

namespace LeakyReluOps {

using namespace AscendC;

// 计算VL_FP32: 向量寄存器大小 / float类型大小 = 256 / 4 = 64
constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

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

    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, LeakyReluTilingData* tiling_data)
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

    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->innerLoops; ++i) {
            CopyIn(i, this->tileSize);
            Compute(this->tileSize);
            CopyOut(i, this->tileSize);
        }

        if (this->tailSize > 0) {
            CopyInTail(this->innerLoops * this->tileSize, this->tailSize);
            Compute(this->tailSize);
            CopyOutTail(this->innerLoops * this->tileSize, this->tailSize);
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
        float zero = 0.0f;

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
                AscendC::MicroAPI::Maxs<float>(posReg, xReg, zero, pMask);
                AscendC::MicroAPI::Mins<float>(negReg, xReg, zero, pMask);
                AscendC::MicroAPI::Muls<float>(negReg, negReg, this->alpha, pMask);
                AscendC::MicroAPI::Add<float>(outReg, posReg, negReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + i * VL_FP32, outReg, pMask);
            }
        }
    }

    __aicore__ inline void CopyIn(uint32_t idx, uint32_t copyLen)
    {
        AscendC::LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopy(xLocal, inputGm[idx * this->tileSize], copyLen);
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void CopyInTail(uint32_t offset, uint32_t copyLen)
    {
        AscendC::LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopyPad(xLocal, inputGm[offset], 
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0},
                             AscendC::DataCopyPadParams{false, 0, 0, 0});
        inQueue.EnQue(xLocal);
    }

    __aicore__ inline void Compute(uint32_t computeLen)
    {
        AscendC::LocalTensor<float> xLocal = inQueue.DeQue<float>();
        AscendC::LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
        VFComputeLeakyRelu(xLocal, outLocal, computeLen);
        outQueue.EnQue<float>(outLocal);
        inQueue.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint32_t idx, uint32_t copyLen)
    {
        AscendC::LocalTensor<float> outLocal = outQueue.DeQue<float>();
        AscendC::DataCopy(outputGm[idx * this->tileSize], outLocal, copyLen);
        outQueue.FreeTensor(outLocal);
    }

    __aicore__ inline void CopyOutTail(uint32_t offset, uint32_t copyLen)
    {
        AscendC::LocalTensor<float> outLocal = outQueue.DeQue<float>();
        AscendC::DataCopyPad(outputGm[offset], outLocal, 
                             AscendC::DataCopyParams{1, static_cast<uint16_t>(copyLen * sizeof(float)), 0, 0});
        outQueue.FreeTensor(outLocal);
    }
};
} // namespace LeakyReluOps
#endif // leaky_relu_H
```
