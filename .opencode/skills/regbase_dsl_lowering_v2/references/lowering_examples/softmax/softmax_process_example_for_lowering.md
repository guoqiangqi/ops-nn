### Example input dsl
```python
import torch
import tile.language as tl


def GetVRegSize():
    return 256


def sizeof(dtype):
    return 4 if dtype == tl.float32 else 2


@ascend_kernel
def softmax_kernel(input_ptr, output_ptr, rows_per_core, tile_length):
    pid = tl.program_id(0)
    row_start_idx = pid * rows_per_core
    row_end_idx = row_start_idx + rows_per_core
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    row_ub = tl.alloc_ub(tile_length, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_length, dtype=tl.float32)

    for row_idx in range(row_start_idx, row_end_idx):
        offsets = row_idx * tile_length + tl.arange(0, tile_length)

        with tl.copyin():
            tl.load(input_ptr + offsets, row_ub)

        with tl.compute():
            vec_loops = tile_length // VEC_LEN
            with tl.VFCompute():
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_tmp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_max = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_max_dup = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_exp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum_dup = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                tl.micro.duplicate(vreg_max, float("-inf"))
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_x, row_ub[base])
                    tl.micro.reduce_max(vreg_tmp, vreg_x)
                    tl.micro.vmax(vreg_max, vreg_max, vreg_tmp)

                tl.micro.duplicate(vreg_max_dup, vreg_max)
                tl.micro.duplicate(vreg_sum, 0.0)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_x, row_ub[base])
                    tl.micro.vsub(vreg_exp, vreg_x, vreg_max_dup)
                    tl.micro.vexp(vreg_exp, vreg_exp)
                    tl.micro.storefromreg(out_ub[base], vreg_exp)
                    tl.micro.reduce_sum(vreg_tmp, vreg_exp)
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_tmp)

                tl.micro.duplicate(vreg_sum_dup, vreg_sum)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_exp, out_ub[base])
                    tl.micro.vdiv(vreg_out, vreg_exp, vreg_sum_dup)
                    tl.micro.storefromreg(out_ub[base], vreg_out)

        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def softmax_host(x: torch.Tensor, output: torch.Tensor):
    rows = x.shape[0]
    cols = x.shape[1]
    n_cores = 32
    rows_per_core = rows // n_cores
    tile_length = cols
    softmax_kernel[n_cores](x, output, rows_per_core, tile_length)
```

### Example input AscendC
```python
# op_kernel/arch35/softmax.h
kernel_class_src="""
#ifndef __SOFTMAX_H__
#define __SOFTMAX_H__

#include "kernel_operator.h"
#include "softmax_tiling_data.h"
namespace SoftmaxOps {

class KernelSoftmax {
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue;
    AscendC::GlobalTensor<float> inputGm;
    AscendC::GlobalTensor<float> outputGm;
    uint32_t tileLength;
    uint32_t rowsPerCore;

public:
    __aicore__ inline KernelSoftmax() {}
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, SoftmaxTilingData* tiling_data)
    {
        this->tileLength = tiling_data->tileLength;
        this->rowsPerCore = tiling_data->rowsPerCore;

        uint32_t rowStart = rowsPerCore * AscendC::GetBlockIdx();
        uint32_t totalElements = rowsPerCore * tileLength;

        inputGm.SetGlobalBuffer((__gm__ float*)input_ptr + rowStart * tileLength, totalElements);
        outputGm.SetGlobalBuffer((__gm__ float*)output_ptr + rowStart * tileLength, totalElements);

        pipe.InitBuffer(inQueue, 1, this->tileLength * sizeof(float));
        pipe.InitBuffer(outQueue, 1, this->tileLength * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        // TODO: process pass实现
    }
};
} // namespace SoftmaxOps
#endif
"""
```

### Example output AscendC
```python
# op_kernel/arch35/softmax.h
kernel_class_src="""
#ifndef __SOFTMAX_H__
#define __SOFTMAX_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "op_kernel/platform_util.h"
#include "softmax_tiling_data.h"

#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif

namespace SoftmaxOps {
using namespace AscendC;

class KernelSoftmax {
private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> outQueue;
    AscendC::GlobalTensor<float> inputGm;
    AscendC::GlobalTensor<float> outputGm;
    uint32_t tileLength;
    uint32_t rowsPerCore;
    static constexpr uint16_t VECTOR_LENGTH = platform::GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);

public:
    __aicore__ inline KernelSoftmax() {}
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, uint32_t tileLength, uint32_t rowsPerCore)
    {
        this->tileLength = tileLength;
        this->rowsPerCore = rowsPerCore;

        uint32_t rowStart = rowsPerCore * AscendC::GetBlockIdx();
        uint32_t totalElements = rowsPerCore * tileLength;
        inputGm.SetGlobalBuffer((__gm__ float*)input_ptr + rowStart * tileLength, totalElements);
        outputGm.SetGlobalBuffer((__gm__ float*)output_ptr + rowStart * tileLength, totalElements);

        pipe.InitBuffer(inQueue, 1, this->tileLength * sizeof(float));
        pipe.InitBuffer(outQueue, 1, this->tileLength * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        for (uint32_t i = 0; i < this->rowsPerCore; ++i) {
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void VFComputeSoftmax(
        const AscendC::LocalTensor<float>& xLocal,
        const AscendC::LocalTensor<float>& outLocal,
        const int64_t count)
    {
        if (count <= 0) {
            return;
        }
        uint16_t loopTimes =
            ops::CeilDiv(static_cast<int64_t>(count * sizeof(float)), static_cast<int64_t>(Ops::Base::GetVRegSize()));
        __local_mem__ float* src = (__local_mem__ float*)xLocal.GetPhyAddr();
        __local_mem__ float* dst = (__local_mem__ float*)outLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<float> xReg;
            AscendC::MicroAPI::RegTensor<float> tmpReg;
            AscendC::MicroAPI::RegTensor<float> maxReg;
            AscendC::MicroAPI::RegTensor<float> maxDupReg;
            AscendC::MicroAPI::RegTensor<float> expReg;
            AscendC::MicroAPI::RegTensor<float> sumReg;
            AscendC::MicroAPI::RegTensor<float> sumDupReg;
            AscendC::MicroAPI::RegTensor<float> outReg;
            AscendC::MicroAPI::MaskReg pMask;

            AscendC::MicroAPI::Duplicate(maxReg, -INFINITY);
            uint32_t sreg0 = static_cast<uint32_t>(count);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg0);

                AscendC::MicroAPI::DataCopy(xReg, (__local_mem__ float*)src + i * VL_FP32);
                AscendC::MicroAPI::ReduceMax(tmpReg, xReg, pMask);
                AscendC::MicroAPI::Max<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(maxReg, maxReg, tmpReg, pMask);
            }

            AscendC::MicroAPI::MaskReg pFull =
                AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::Duplicate(maxDupReg, maxReg, pFull);

            AscendC::MicroAPI::Duplicate(sumReg, 0.0f);
            sreg0 = static_cast<uint32_t>(count);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg0);

                AscendC::MicroAPI::DataCopy(xReg, (__local_mem__ float*)src + i * VL_FP32);
                AscendC::MicroAPI::Sub<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    expReg, xReg, maxDupReg, pMask);
                AscendC::MicroAPI::Exp<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(expReg, expReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + i * VL_FP32, expReg, pMask);
                AscendC::MicroAPI::ReduceSum(tmpReg, expReg, pMask);
                AscendC::MicroAPI::Add<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(sumReg, sumReg, tmpReg, pMask);
            }

            AscendC::MicroAPI::Duplicate(sumDupReg, sumReg, pFull);
            sreg0 = static_cast<uint32_t>(count);
            for (uint16_t i = 0; i < loopTimes; ++i) {
                pMask = AscendC::MicroAPI::UpdateMask<float>(sreg0);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
                AscendC::MicroAPI::DataCopy(expReg, (__local_mem__ float*)dst + i * VL_FP32);
                AscendC::MicroAPI::Div<float, AscendC::MicroAPI::MaskMergeMode::ZEROING>(
                    outReg, expReg, sumDupReg, pMask);
                AscendC::MicroAPI::DataCopy((__local_mem__ float*)dst + i * VL_FP32, outReg, pMask);
            }
        }
    }

    __aicore__ inline void CopyIn(uint32_t rowIdx)
    {
        AscendC::LocalTensor<float> inputLocal = inQueue.AllocTensor<float>();
        AscendC::DataCopy(inputLocal, inputGm[rowIdx * this->tileLength], this->tileLength);
        inQueue.EnQue(inputLocal);
    }

    __aicore__ inline void Compute(uint32_t rowIdx)
    {
        AscendC::LocalTensor<float> inputLocal = inQueue.DeQue<float>();
        AscendC::LocalTensor<float> outputLocal = outQueue.AllocTensor<float>();
        VFComputeSoftmax(inputLocal, outputLocal, this->tileLength);

        outQueue.EnQue<float>(outputLocal);
        inQueue.FreeTensor(inputLocal);
    }

    __aicore__ inline void CopyOut(uint32_t rowIdx)
    {
        AscendC::LocalTensor<float> outputLocal = outQueue.DeQue<float>();
        AscendC::DataCopy(outputGm[rowIdx * this->tileLength], outputLocal, this->tileLength);
        outQueue.FreeTensor(outputLocal);
    }
};
} // namespace SoftmaxOps

#endif
"""
```
