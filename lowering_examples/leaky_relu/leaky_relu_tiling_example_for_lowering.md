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
host_tiling_src="""
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LeakyReluCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, size);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LeakyReluCustom, LeakyReluCustomTilingData)
}
"""

host_operator_src="""

#include "leaky_relu_custom_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  LeakyReluCustomTilingData tiling;
  const gert::StorageShape* x1_shape = context->GetInputShape(0);
  int32_t data_sz = 1;
  for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++)
    data_sz *= x1_shape->GetStorageShape().GetDim(i);
  tiling.set_size(data_sz);
  context->SetBlockDim(8);
  tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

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
class LeakyReluCustom : public OpDef {
public:
    explicit LeakyReluCustom(const char* name) : OpDef(name)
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
        this->Attr("negative_slope").AttrType(OPTIONAL).Float(0.01);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(LeakyReluCustom);
}
"""

kernel_src="""
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
}
"""
```

### Example output AscendC
```python
host_tiling_src="""

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(LeakyReluCustomTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, elementsPerCore);
  TILING_DATA_FIELD_DEF(uint32_t, tileSize);
  TILING_DATA_FIELD_DEF(uint32_t, innerLoops);
  TILING_DATA_FIELD_DEF(float, alpha);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(LeakyReluCustom, LeakyReluCustomTilingData)
}

"""

host_operator_src="""

#include "leaky_relu_custom_tiling.h"
#include "register/op_def_registry.h"


namespace optiling {
const uint32_t BLOCK_DIM = 16;
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  LeakyReluCustomTilingData tiling;
  const gert::StorageShape* x1_shape = context->GetInputShape(0);
  int32_t total_elems = 1;
  for (int i = 0; i < x1_shape->GetStorageShape().GetDimNum(); i++)
    total_elems *= x1_shape->GetStorageShape().GetDim(i);
  
  context->SetBlockDim(BLOCK_DIM);
  
  // Calculate elements per core
  uint32_t elementsPerCore = total_elems / BLOCK_DIM;
  
  // Tiling strategy
  uint32_t tileSize = 2048;
  uint32_t innerLoops = elementsPerCore / tileSize;
  
  // Get alpha attribute (first attribute, index 0)
  const gert::RuntimeAttrs* attrs = context->GetAttrs();
  const float* negativeSlope  = attrs->GetAttrPointer<float>(0);
  
  tiling.set_elementsPerCore(elementsPerCore);
  tiling.set_tileSize(tileSize);
  tiling.set_innerLoops(innerLoops);
  tiling.set_alpha(*negativeSlope);
  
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
class LeakyReluCustom : public OpDef {
public:
    explicit LeakyReluCustom(const char* name) : OpDef(name)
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
        this->Attr("negative_slope").AttrType(OPTIONAL).Float(0.01);

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");

    }
};

OP_ADD(LeakyReluCustom);
}

"""

kernel_src="""
#include "kernel_operator.h"

extern "C" __global__ __aicore__ void leaky_relu_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    // TODO: user kernel impl
}
"""
