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
public:
    __aicore__ inline KernelSoftmax() {}
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, SoftmaxTilingData* tiling_data)
    {
        // TODO: init pass实现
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

```python
# op_kernel/softmax_apt.cpp
kernel_entry_src="""
#include "kernel_operator.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

template <uint32_t schMode>
extern "C" __global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    // TODO: init/process pass后调用kernel class
}
"""
```

### Example output AscendC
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

```python
# op_kernel/softmax_apt.cpp
kernel_entry_src="""
#include "kernel_operator.h"
#include "softmax.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tiling_data, tiling);
    if constexpr (schMode == static_cast<uint32_t>(TPL_SCH_MODE_0)) {
        SoftmaxOps::KernelSoftmax op;
        op.Init(x, y, tiling_data.tileLength, tiling_data.rowsPerCore);
        op.Process();
    }
}
```
