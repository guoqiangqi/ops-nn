### Example input dsl
Source: `.opencode/skills/regbase_dsl_baseline_generation/references/output_example/softmax.py`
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
    # VEC_LEN = register width (bytes) / element size (bytes)
    VEC_LEN = GetVRegSize() // sizeof(tl.float32)

    # ------------------------------------------------------------
    # UB Buffers
    # row_ub: input row for this core
    # out_ub: temporary exp values, then final output
    # ------------------------------------------------------------
    row_ub = tl.alloc_ub(tile_length, dtype=tl.float32)
    out_ub = tl.alloc_ub(tile_length, dtype=tl.float32)

    # ------------------------------------------------------------
    # Row loop (each core processes its assigned rows)
    # ------------------------------------------------------------
    for row_idx in range(row_start_idx, row_end_idx):
        offsets = row_idx * tile_length + tl.arange(0, tile_length)

        # --------------------------------------------------------
        # COPYIN: global -> UB
        # --------------------------------------------------------
        with tl.copyin():
            tl.load(input_ptr + offsets, row_ub)

        # --------------------------------------------------------
        # COMPUTE: softmax per row
        # --------------------------------------------------------
        with tl.compute():
            # Assume tile_length is aligned to VEC_LEN.
            # If unaligned, add a tail path with explicit mask.
            vec_loops = tile_length // VEC_LEN

            # Single VFCompute block:
            # 1) reduce max across the row
            # 2) compute exp(x - max) and reduce sum
            # 3) normalize by sum
            with tl.VFCompute():
                # Vector registers used in VFCompute
                vreg_x = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_tmp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_max = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_max_dup = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_exp = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_sum_dup = tl.micro.create_reg(dtype=tl.micro.float32)
                vreg_out = tl.micro.create_reg(dtype=tl.micro.float32)

                # Initialize running max to -inf
                tl.micro.duplicate(vreg_max, float("-inf"))

                # Reduce max across the row (running vmax)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_x, row_ub[base])
                    tl.micro.reduce_max(vreg_tmp, vreg_x)
                    tl.micro.vmax(vreg_max, vreg_max, vreg_tmp)

                # Broadcast row max to all lanes for vector ops
                tl.micro.duplicate(vreg_max_dup, vreg_max)

                # Compute exp(x - max) and accumulate sum
                tl.micro.duplicate(vreg_sum, 0.0)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_x, row_ub[base])
                    tl.micro.vsub(vreg_exp, vreg_x, vreg_max_dup)
                    tl.micro.vexp(vreg_exp, vreg_exp)
                    # Save exp to UB for later normalization
                    tl.micro.storefromreg(out_ub[base], vreg_exp)
                    tl.micro.reduce_sum(vreg_tmp, vreg_exp)
                    tl.micro.vadd(vreg_sum, vreg_sum, vreg_tmp)

                # Broadcast sum and normalize
                tl.micro.duplicate(vreg_sum_dup, vreg_sum)
                for j in range(vec_loops):
                    base = j * VEC_LEN
                    tl.micro.load2reg(vreg_exp, out_ub[base])
                    tl.micro.vdiv(vreg_out, vreg_exp, vreg_sum_dup)
                    tl.micro.storefromreg(out_ub[base], vreg_out)

        # --------------------------------------------------------
        # COPYOUT: UB -> global
        # --------------------------------------------------------
        with tl.copyout():
            tl.store(output_ptr + offsets, out_ub)


def softmax_host(x: torch.Tensor, output: torch.Tensor):
    rows = x.shape[0]
    cols = x.shape[1]

    # ------------------------------------------------------------
    # Core Partitioning
    # ------------------------------------------------------------
    n_cores = 32
    rows_per_core = rows // n_cores

    # ------------------------------------------------------------
    # Tiling Strategy
    # ------------------------------------------------------------
    # Entire row fits into UB.
    # Set tile_length to cols and keep VEC_LEN alignment in mind.
    tile_length = cols

    # ------------------------------------------------------------
    # Launch kernel
    # ------------------------------------------------------------
    softmax_kernel[n_cores](x, output, rows_per_core, tile_length)
```

### Example input AscendC
```
host_tiling_src="""

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftmaxCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);
  TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftmaxCustom, SoftmaxCustomTilingData)
}

"""

host_operator_src="""

#include "softmax_custom_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
const uint32_t BLOCK_DIM = 32;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

    SoftmaxCustomTilingData tiling;
    const gert::StorageShape* input_shape = context->GetInputShape(0);

    // Extract shape dimensions for 2D tensor
    uint32_t nRows = input_shape->GetStorageShape().GetDim(0);
    uint32_t nCols = input_shape->GetStorageShape().GetDim(1);

    context->SetBlockDim(BLOCK_DIM);

    // Calculate rows per core
    uint32_t rowsPerCore = nRows / BLOCK_DIM;

    tiling.set_tileLength(nCols);
    tiling.set_rowsPerCore(rowsPerCore);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class SoftmaxCustom : public OpDef {
public:
    explicit SoftmaxCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(SoftmaxCustom);
}

"""

kernel_src="""
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void softmax_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
}
"""
```

### Example output AscendC
```
host_tiling_src="""

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SoftmaxCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);
  TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SoftmaxCustom, SoftmaxCustomTilingData)
}

"""

host_operator_src="""

#include "softmax_custom_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
const uint32_t BLOCK_DIM = 32;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

    SoftmaxCustomTilingData tiling;
    const gert::StorageShape* input_shape = context->GetInputShape(0);

    // Extract shape dimensions for 2D tensor
    uint32_t nRows = input_shape->GetStorageShape().GetDim(0);
    uint32_t nCols = input_shape->GetStorageShape().GetDim(1);

    context->SetBlockDim(BLOCK_DIM);

    // Calculate rows per core
    uint32_t rowsPerCore = nRows / BLOCK_DIM;

    tiling.set_tileLength(nCols);
    tiling.set_rowsPerCore(rowsPerCore);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class SoftmaxCustom : public OpDef {
public:
    explicit SoftmaxCustom(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(SoftmaxCustom);
}

"""

kernel_src="""
#include "kernel_operator.h"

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
    __aicore__ inline void Init(GM_ADDR input_ptr, GM_ADDR output_ptr, uint32_t tileLength, uint32_t rowsPerCore)
    {
        this->tileLength = tileLength;
        this->rowsPerCore = rowsPerCore;

        // Set global memory buffer. Offset is calculated based on block index
        uint32_t rowStart = rowsPerCore * AscendC::GetBlockIdx();
        uint32_t totalElements = rowsPerCore * tileLength;

        inputGm.SetGlobalBuffer((__gm__ float *)input_ptr + rowStart * tileLength, totalElements);
        outputGm.SetGlobalBuffer((__gm__ float *)output_ptr + rowStart * tileLength, totalElements);

        // Initialize pipe buffer queues with one slot, each holding tileLength floats
        pipe.InitBuffer(inQueue, 1, this->tileLength * sizeof(float));
        pipe.InitBuffer(outQueue, 1, this->tileLength * sizeof(float));
    }
    __aicore__ inline void Process()
    {
        // TODO implemented
    }
};

extern "C" __global__ __aicore__ void softmax_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    KernelSoftmax op;
    op.Init(x, y, tiling_data.tileLength, tiling_data.rowsPerCore);
    op.Process();
}
"""
```
