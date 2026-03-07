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
# op_host/softmax_def.cpp
host_def_src="""
#include "register/op_def_registry.h"

namespace ops {
class Softmax : public OpDef {
public:
    explicit Softmax(const char* name) : OpDef(name)
    {
        // 输入参数说明
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        /* ...此处补充其他输入输出参数说明 */

        // 输出参数说明
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true).ExtendCfgInfo("opFile.value", "softmax_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(Softmax);
} // namespace ops
"""
```

```python
# op_host/softmax_infershape.cpp
host_infershape_src="""
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeSoftmax(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSoftmax");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    auto xShapeSize = xShape->GetDimNum();
    yShape->SetDimNum(xShapeSize);
    for (size_t i = 0; i < xShapeSize; i++) {
        int64_t dim = xShape->GetDim(i);
        yShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeSoftmax");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Softmax).InferShape(InferShapeSoftmax);
} // namespace ops
"""
```

```python
# op_host/arch35/softmax_tiling.cpp
host_tiling_src="""
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "softmax/op_kernel/softmax_tiling_data.h"
#include "softmax/op_kernel/softmax_tiling_key.h"

namespace optiling {

struct SoftmaxCompileInfo {};

// tiling 分发入口
static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
}

// tiling注册入口.
IMPL_OP_OPTILING(Softmax).Tiling(SoftmaxTilingFunc).TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);
} // namespace optiling
"""
```

```python
# op_kernel/arch35/softmax_tiling_data.h
tiling_data_src="""
#ifndef __SOFTMAX_TILING_DATA_H__
#define __SOFTMAX_TILING_DATA_H__

struct SoftmaxTilingData {
    int64_t totalLength;
    int64_t tileNum;
    // 扩展其他tiling参数
};
#endif
"""
```

```python
# op_kernel/arch35/softmax_tiling_key.h
tiling_key_src="""
#ifndef __SOFTMAX_TILING_KEY_H__
#define __SOFTMAX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SOFTMAX_TPL_SCH_MODE_0 0
#define SOFTMAX_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    Softmax,
    ASCENDC_TPL_UINT_DECL(
        schMode,
        1,
        ASCENDC_TPL_UI_LIST,
        SOFTMAX_TPL_SCH_MODE_0,
        SOFTMAX_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode,
        ASCENDC_TPL_UI_LIST,
        SOFTMAX_TPL_SCH_MODE_0,
        SOFTMAX_TPL_SCH_MODE_1)));

#endif
"""
```


```python
# op_kernel/softmax_apt.cpp
kernel_entry_src="""
#include "kernel_operator.h"
#include "softmax_tiling_data.h"

extern "C" __global__ __aicore__ void softmax(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SoftmaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(SoftmaxTilingData, tilingData, tiling);
    // TODO: init/process pass后调用kernel class
}
"""
```

```python
# op_kernel/arch35/softmax.h
kernel_class_src="""
#ifndef __SOFTMAX_H__
#define __SOFTMAX_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "softmax_tiling_data.h"
#include "softmax_tiling_key.h"

namespace NsSoftmax {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Softmax {
public:
    __aicore__ inline Softmax(){};

    __aicore__ inline void Init(/*参数列表*/);
    __aicore__ inline void Process(/*参数列表*/);

private:
    __aicore__ inline void CopyIn(/*参数列表*/);
    __aicore__ inline void CopyOut(/*参数列表*/);
    __aicore__ inline void Compute(/*参数列表*/);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> XXX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> YYY;
};

template <typename T>
__aicore__ inline void Softmax<T>::Init(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyIn(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void Softmax<T>::CopyOut(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void Softmax<T>::Compute(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void Softmax<T>::Process()
{
    for (int32_t i = 0; i < /*循环次数*/; i++) {
        CopyIn(/*参数列表*/);
        Compute(/*参数列表*/);
        CopyOut(/*参数列表*/);
    }
}

} // namespace NsSoftmax
#endif // SOFTMAX_H
"""
```

**The generated code is designed for the Ascend 950 platform. To ensure successful compilation, modifications are required to both the `{op}_def.cpp` file (e.g., operator registration and metadata definitions) and the corresponding kernel implementation.**

### Example output AscendC
```python
# op_host/softmax_def.cpp
host_def_src="""
#include "register/op_def_registry.h"

namespace ops {
class Softmax : public OpDef {
public:
    explicit Softmax(const char* name) : OpDef(name)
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

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true).ExtendCfgInfo("opFile.value", "softmax_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};

OP_ADD(Softmax);
} // namespace ops
"""
```

```python
# op_host/softmax_infershape.cpp
host_infershape_src="""
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeSoftmax(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeSoftmax(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Softmax).InferShape(InferShapeSoftmax).InferDataType(InferDataTypeSoftmax);
} // namespace ops
"""
```

```python
# op_host/arch35/softmax_tiling.cpp
host_tiling_src="""
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "softmax/op_kernel/softmax_tiling_data.h"
#include "softmax/op_kernel/softmax_tiling_key.h"

namespace optiling {

struct SoftmaxCompileInfo {};
const uint32_t BLOCK_DIM = 32;

static ge::graphStatus SoftmaxTilingFunc(gert::TilingContext* context)
{
    SoftmaxTilingData tiling;
    const gert::StorageShape* inputShape = context->GetInputShape(0);

    uint32_t nRows = inputShape->GetStorageShape().GetDim(0);
    uint32_t nCols = inputShape->GetStorageShape().GetDim(1);

    context->SetBlockDim(BLOCK_DIM);

    uint32_t rowsPerCore = nRows / BLOCK_DIM;

    tiling.tileLength = nCols;
    tiling.rowsPerCore = rowsPerCore;

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_IF(
        sizeof(tiling) > rawTilingData->GetCapacity(),
        OP_LOGE(
            context->GetNodeName(),
            "actual tiling data size %zu > context tiling data size %zu",
            sizeof(tiling),
            rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);

    auto capSize = rawTilingData->GetCapacity();
    void* ptrData = rawTilingData->GetData();
    OP_CHECK_IF(
        memcpy_s(ptrData, capSize, static_cast<void*>(&tiling), sizeof(tiling)) != 0,
        OP_LOGE(context->GetNodeName(), "Set tiling data is failed!"),
        return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tiling));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSoftmax([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Softmax)
    .Tiling(SoftmaxTilingFunc)
    .TilingParse<SoftmaxCompileInfo>(TilingParseForSoftmax);
} // namespace optiling
"""
```

```python
# op_kernel/arch35/softmax_tiling_data.h
tiling_data_src="""
#ifndef __SOFTMAX_TILING_DATA_H__
#define __SOFTMAX_TILING_DATA_H__

struct SoftmaxTilingData {
    uint32_t tileLength;
    uint32_t rowsPerCore;
};
#endif
"""
```

```python
# op_kernel/arch35/softmax_tiling_key.h
tiling_key_src="""
#ifndef __SOFTMAX_TILING_KEY_H__
#define __SOFTMAX_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define SOFTMAX_TPL_SCH_MODE_0 0
#define SOFTMAX_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    Softmax,
    ASCENDC_TPL_UINT_DECL(
        schMode,
        1,
        ASCENDC_TPL_UI_LIST,
        SOFTMAX_TPL_SCH_MODE_0,
        SOFTMAX_TPL_SCH_MODE_1));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(
        schMode,
        ASCENDC_TPL_UI_LIST,
        SOFTMAX_TPL_SCH_MODE_0,
        SOFTMAX_TPL_SCH_MODE_1)));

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
