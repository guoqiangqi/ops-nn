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
    # VEC_LEN = static_cast<int64_t>(GetVRegSize()) / sizeof(type)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # ------------------------------------------------------------
    x_ub = tl.alloc_ub(tile_size, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_size, dtype=tl.float32)

    # ------------------------------------------------------------
    # Tile loop
    # ------------------------------------------------------------
    for i in range(inner_loops):
        tile_start = core_start + i * tile_size
        offsets = tile_start + tl.arange(0, tile_size)

        # --------------------------------------------------------
        # COPYIN
        # --------------------------------------------------------
        with tl.copyin():
            tl.load(input_ptr + offsets, x_ub)

        # --------------------------------------------------------
        # COMPUTE
        # --------------------------------------------------------
        with tl.compute():
            vec_loops = tile_size // VEC_LEN
            with tl.VFCompute():
                # Declare vector registers
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_pos = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_neg = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                for j in range(vec_loops):
                    base = j * VEC_LEN
                    # Move UB -> reg
                    tl.micro.load2reg(vreg_x, x_ub[base])
                    # pos = max(x, 0)
                    tl.micro.vmax_scalar(vreg_pos, vreg_x, 0.0)
                    # neg = min(x, 0)
                    tl.micro.vclamp_max(vreg_neg, vreg_x, 0.0)
                    # neg_scaled = neg * negative_slope
                    tl.micro.vmul_scalar(vreg_neg, vreg_neg, negative_slope)
                    # out = pos + neg_scaled
                    tl.micro.vadd(vreg_out, vreg_pos, vreg_neg)
                    # Move reg -> UB (aligned loop defaults to MASK_ALL)
                    tl.micro.storefromreg(out_ub[base], vreg_out)

        # --------------------------------------------------------
        # COPYOUT
        # --------------------------------------------------------
        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def leaky_relu_host(x: torch.Tensor, output: torch.Tensor, negative_slope: float):
    total_elems = x.numel()

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 16
    elements_per_core = total_elems // n_cores

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    tile_size = 2048
    inner_loops = elements_per_core // tile_size

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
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
# op_kernel/leaky_relu_apt.cpp
kernel_entry_src="""
#include "kernel_operator.h"
#include "./arch35/leaky_relu_tiling_data.h"
#include "./arch35/leaky_relu_tiling_key.h"
#include "./arch35/leaky_relu.h"

template <uint32_t schMode>
__global__ __aicore__ void leaky_relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LeakyReluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyReluTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(TPL_SCH_MODE_0)) {
        // TODO:
    }
}
"""
```

```python
# op_kernel/arch35/leaky_relu.h
kernel_class_src="""
#ifndef __leaky_relu_H__
#define __leaky_relu_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "leaky_relu_tiling_data.h"
#include "leaky_relu_tiling_key.h"

namespace LeakyReluOps {

using namespace AscendC;

template <typename T>
class KernelLeakyRelu {
    __aicore__ inline KernelLeakyRelu() {}
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, SoftmaxTilingData* tiling_data)
    {
        // TODO: init pass实现
    }
    __aicore__ inline void Process()
    {
        // TODO: process pass实现
    }
};
} // namespace LeakyReluOps
#endif // leaky_relu_H
"""
```

### Example output AscendC
```python
# op_kernel/leaky_relu_apt.cpp
kernel_entry_src="""
#include "kernel_operator.h"
#include "./arch35/leaky_relu_tiling_data.h"
#include "./arch35/leaky_relu_tiling_key.h"
#include "./arch35/leaky_relu.h"

template <uint32_t schMode>
__global__ __aicore__ void leaky_relu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(LeakyReluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyReluTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(TPL_SCH_MODE_0)) {
        LeakyReluOps::KernelLeakyRelu op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
"""
```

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
