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
```python
# op_host/leaky_relu_def.cpp
host_def_src="""
#include "register/op_def_registry.h"

namespace ops {
class LeakyRelu : public OpDef {
public:
    explicit LeakyRelu(const char* name) : OpDef(name)
    {
        // 输入参数说明
        this->Input("x1")                                       // 输入x1定义
            .ParamType(REQUIRED)                                // 必选输入
            .DataType({ge::DT_FLOAT, ge::DT_INT32})             // 支持数据类型
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})             // 支持format格式
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND}) // 未确定大小shape对应format格式
            .AutoContiguous();                                  // 内存自动连续化
        
        /* ...此处补充其他输入输出参数说明 */

        // 输出参数说明
        this->Output("y") // 输出y定义
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "leaky_relu_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(LeakyRelu); // 添加算子信息库
} // namespace ops
"""
```

```python
# op_host/leaky_relu_infershape.cpp
host_infershape_src="""
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeLeakyRelu(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLeakyRelu");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // 填充输出shape大小
    auto xShapeSize = xShape->GetDimNum();
    yShape->SetDimNum(xShapeSize);
    for (size_t i = 0; i < xShapeSize; i++) {
        int64_t dim = xShape->GetDim(i);
        yShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeLeakyRelu");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LeakyRelu).InferShape(InferShapeLeakyRelu);
} // namespace ops
"""
```

```python
# op_host/arch35/leaky_relu_tiling.cpp
host_tiling_src="""
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "leaky_relu/op_kernel/leaky_relu_tiling_data.h"
#include "leaky_relu/op_kernel/leaky_relu_tiling_key.h"

namespace optiling {

struct LeakyReluCompileInfo {};

// tiling 分发入口
static ge::graphStatus LeakyReluTilingFunc(gert::TilingContext* context)
{
}

static ge::graphStatus TilingParseForLeakyRelu([[maybe_unused]] gert::TilingParseContext* context)
{   
}

// tiling注册入口.
IMPL_OP_OPTILING(LeakyRelu).Tiling(LeakyReluTilingFunc).TilingParse<LeakyReluCompileInfo>(TilingParseForLeakyRelu);
} // namespace optiling
"""
```

```python
# op_kernel/arch35/leaky_relu_tiling_data.h
kernel_tiling_src="""
#ifndef __leaky_relu_TILLING_DATA_H__
#define __leaky_relu_TILLING_DATA_H__

struct LeakyReluTilingData {
    int64_t totalLength;
    int64_t tileNum;
    // 扩展其他tilling参数
};
#endif
"""
```

```python
# op_kernel/leaky_relu_apt.cpp
kernel_entry_src="""
#include "leaky_relu.h"

enum class LeakyReluTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_INT32 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void leaky_relu(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LeakyReluTilingData);
    GET_TILING_DATA_WITH_STRUCT(LeakyReluTilingData, tilingData, tiling);

    // 场景1
    if constexpr (schMode == static_cast<uint32_t>(LeakyReluTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        NsLeakyRelu::LeakyRelu<float> op; // 算子kernel实例获取
        op.Init(x, y, z, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }

    // 场景2
    if constexpr (schMode == static_cast<uint32_t>(LeakyReluTilingKey::TILING_KEY_EXAMPLE_INT32)) {
        NsLeakyRelu::LeakyRelu<int32_t> op; // 算子kernel实例获取
        op.Init(x, y, z, &tilingData);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
}
"""
```

```python
# op_kernel/arch35/leaky_relu_tiling_key.h
kernel_tiling_key_template="""
#ifndef __leaky_relu_TILING_KEY_H__
#define __leaky_relu_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

/* Mode场景定义 */
#define ELEMENTWISE_TPL_SCH_MODE_0 0
#define ELEMENTWISE_TPL_SCH_MODE_1 1
/* 继续定义其他Mode场景... */

/* 模板参数 */
ASCENDC_TPL_ARGS_DECL(
    Tets1,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0, ELEMENTWISE_TPL_SCH_MODE_1));

/* 模板参数组合 */
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0, ELEMENTWISE_TPL_SCH_MODE_1)));

#endif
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

namespace NsLeakyRelu {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class LeakyRelu {
public:
    __aicore__ inline LeakyRelu(){};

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
__aicore__ inline void LeakyRelu<T>::Init(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void LeakyRelu<T>::CopyIn(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void LeakyRelu<T>::CopyOut(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void LeakyRelu<T>::Compute(/*参数列表*/)
{
}

template <typename T>
__aicore__ inline void LeakyRelu<T>::Process()
{
    for (int32_t i = 0; i < /*循环次数*/; i++) {
        CopyIn(/*参数列表*/);
        Compute(/*参数列表*/);
        CopyOut(/*参数列表*/);
    }
}

} // namespace NsLeakyRelu
#endif // leaky_relu_H
"""
```

**The generated code is designed for the Ascend 950 platform. To ensure successful compilation, modifications are required to both the `{op}_def.cpp` file (e.g., operator registration and metadata definitions) and the corresponding kernel implementation.**

### Example output AscendC
```python
# op_host/leaky_relu_def.cpp
host_def_src="""
#include "register/op_def_registry.h"

namespace ops {
class LeakyRelu : public OpDef {
public:
    explicit LeakyRelu(const char* name) : OpDef(name)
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

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "leaky_relu_apt");
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(LeakyRelu); // 添加算子信息库
} // namespace ops
"""
```

```python
# op_host/leaky_relu_infershape.cpp
host_infershape_src="""
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static ge::graphStatus InferShapeLeakyRelu(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeLeakyRelu(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LeakyRelu).InferShape(InferShapeLeakyRelu).InferDataType(InferDataTypeLeakyRelu);
} // namespace ops
"""
```

```python
# op_host/arch35/leaky_relu_tiling.cpp
host_tiling_src="""
#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/leaky_relu_tiling_data.h"
#include "../../op_kernel/arch35/leaky_relu_tiling_key.h"

namespace optiling {

struct LeakyReluCompileInfo {};
const uint32_t BLOCK_DIM = 16;

static ge::graphStatus LeakyReluTilingFunc(gert::TilingContext *context)
{
    LeakyReluTilingData tiling;
    const gert::StorageShape *x_shape = context->GetInputShape(0);
    int32_t total_elems = 1;
    for (size_t i = 0; i < x_shape->GetStorageShape().GetDimNum(); i++) {
        total_elems *= x_shape->GetStorageShape().GetDim(i);
    }

    context->SetBlockDim(BLOCK_DIM);
    uint32_t elementsPerCore = total_elems / BLOCK_DIM;
    uint32_t tileSize = 2048;
    uint32_t innerLoops = elementsPerCore / tileSize;
    uint32_t tailSize = elementsPerCore % tileSize;
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const float *negativeSlope = attrs->GetAttrPointer<float>(0);

    tiling.elementsPerCore = elementsPerCore;
    tiling.tileSize = tileSize;
    tiling.innerLoops = innerLoops;
    tiling.tailSize = tailSize;
    tiling.alpha = *negativeSlope;

    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_IF(
        sizeof(tiling) > rawTilingData->GetCapacity(),
        OP_LOGE(
            context->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu",
            sizeof(tiling), rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);
    
    // 将tiling数据复制到上下文
    auto capSize = rawTilingData->GetCapacity();
    void* ptrData = rawTilingData->GetData();
    OP_CHECK_IF(
        memcpy_s(ptrData, capSize, static_cast<void*>(&tiling), sizeof(tiling)) != 0,
        OP_LOGE(context->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(tiling));

    // 设置 TilingKey
    const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLeakyRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// Tiling注册入口
IMPL_OP_OPTILING(LeakyRelu).Tiling(LeakyReluTilingFunc).TilingParse<LeakyReluCompileInfo>(TilingParseForLeakyRelu);
} // namespace optiling
"""
```

```python
# op_kernel/arch35/leaky_relu_tiling_data.h
kernel_tiling_src="""
#ifndef __leaky_relu_TILLING_DATA_H__
#define __leaky_relu_TILLING_DATA_H__

struct LeakyReluTilingData {
    uint32_t elementsPerCore;  // 每个核处理的元素数量
    uint32_t tileSize;         // Tile大小（建议2048，32字节对齐）
    uint32_t innerLoops;       // 完整tile的循环次数
    uint32_t tailSize;         // 最后一个tile的元素数（可能非对齐）
    float alpha;               // Leaky ReLU负斜率参数
};
#endif

"""
```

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
# op_kernel/arch35/leaky_relu_tiling_key.h
kernel_tiling_key_template="""
#ifndef __leaky_relu_TILING_KEY_H__
#define __leaky_relu_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

/* Mode场景定义 */
#define TPL_SCH_MODE_0 0
#define TPL_SCH_MODE_1 1
/* 继续定义其他Mode场景... */

/* 模板参数 */
ASCENDC_TPL_ARGS_DECL(
    LeakyRelu,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, TPL_SCH_MODE_0, TPL_SCH_MODE_1));

/* 模板参数组合 */
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, TPL_SCH_MODE_0, TPL_SCH_MODE_1)));

#endif"""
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
