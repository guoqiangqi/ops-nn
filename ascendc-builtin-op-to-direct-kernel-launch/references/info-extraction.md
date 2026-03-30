# 算子信息提取指南

本档介绍如何从原始 Host/Device 分离算子目录中提取迁移所需的信息。

## 1. 扫描原始目录结构

```
ops-nn/category/op_name/
├── op_host/                    # Host 侧代码
│   ├── op_name_def.cpp         # 算子定义（核心）
│   ├── op_name_tiling.cpp      # Tiling 实现
│   └── op_name_infershape.cpp  # Shape 推导（可选)
├── op_kernel/                  # Kernel 侧代码
│   └── op_name.cpp                 # Kernel 实现
└── op_graph/                   # 算子原型（可选)
```

## 2. 从 `_def.cpp` 提取信息

### 2.1 核心提取内容

| 信息类型 | 来源 | 提取方法 |
|---------|------|---------|
| 算子名称 | 文件名 / `REGISTER_OP` 宏 | 解析宏参数 |
| 输入 Tensor | `Input()` / `OptionalInput()` | 解析宏参数 |
| 输出 Tensor | `Output()` | 解析宏参数 |
| 属性 | `Attr()` | 解析宏参数 |

### 2.2 典型 `_def.cpp` 内容

```cpp
// op_host/op_name_def.cpp

#include "register/op_impl_registry.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    // Tiling 实现代码
}

// 算子定义（方式1：使用 REGISTER_OP 宏）
REGISTER_OP(OpName)
    .Input(x)                              // 必选输入
    .OptionalInput(weight_scale)           // 可选输入
    .OptionalInput(bias)               // 可选输入
    .Output(y)                             // 输出
    .Output(scale)                         // 输出
    .Attr(activate_left, ge::DataType::DT_BOOL)           // 布尔属性
    .Attr(quant_mode, ge::DataType::DT_STRING)            // 字符串属性
    .Attr(dst_type, ge::DataType::DT_INT64, 2)            // 整数属性（带默认值）
    .Tiling(TilingFunc)                    // Tiling 函数绑定
    .InferShape(InferShapeFunc);           // Shape 推导函数
}
```

### 2.3 提取结果示例

```yaml
op_name: dequant_swiglu_quant
inputs:
  - name: x
    type: Tensor
    required: true
  - name: weight_scale
    type: Tensor
    required: false
  - name: activation_scale
    type: Tensor
    required: false
  - name: bias
    type: Tensor
    required: false
  - name: quant_scale
    type: Tensor
    required: false
  - name: quant_offset
    type: Tensor
    required: false
  - name: group_index
    type: Tensor
    required: false
outputs:
  - name: y
    type: Tensor
  - name: scale
    type: Tensor
attrs:
  - name: activate_left
    type: bool
    default: false
  - name: quant_mode
    type: string
    default: "static"
  - name: dst_type
    type: int
    default: 2
  - name: round_mode
    type: string
    default: "rint"
```

## 3. Tiling 文件选择

### 3.1 识别 Tiling 文件

扫描 `op_host/` 目录，识别所有 tiling 相关文件：

```bash
# 典型命名模式
op_host/
├── op_name_tiling.cpp           # 通用 tiling
├── op_name_tiling_910b.cpp      # 910B 专用
├── op_name_tiling_310p.cpp      # 310P 专用
├── op_name_tiling_bf16.cpp      # BF16 专用
└── op_name_tiling_dynamic.cpp   # 动态量化专用
```

### 3.2 选择策略

```
┌─────────────────────────────────────────────────────────────┐
│                    Tiling 文件选择流程                        │
├─────────────────────────────────────────────────────────────┤
│  1. 扫描 op_host/ 目录，识别所有 tiling 相关文件               │
│                    ↓                                        │
│  2. 如果只有 1 个 tiling 文件 → 直接使用                      │
│                    ↓                                        │
│  3. 如果有多个 tiling 文件：                                  │
│     a. 根据用户指定的芯片类型（默认 910B）筛选                  │
│     b. 根据用户指定的数据类型筛选                              │
│     c. 根据用户指定的量化模式筛选                              │
│                    ↓                                        │
│  4. 如果筛选后仍不确定：                                      │
│     → 列出所有候选文件，让用户明确指定                          │
└─────────────────────────────────────────────────────────────┘
```

### 3.3 用户交互示例

```
[检测到多个 tiling 文件]
  1. op_name_tiling.cpp (通用)
  2. op_name_tiling_910b.cpp (910B 专用)
  3. op_name_tiling_310p.cpp (310P 专用)

根据目标芯片 (910B) 推荐: op_name_tiling_910b.cpp
是否使用推荐的 tiling 文件？[Y/n/手动指定]
> Y

或手动指定:
> 2
```

## 4. 从 `_infershape.cpp` 提取 Shape 推导

### 4.1 典型 InferShape 代码
```cpp
// op_host/op_name_infershape.cpp

namespace optiling {
static ge::graphStatus InferShapeFunc(gert::InferShapeContext* context) {
    auto xShape = context->GetInputShape(0)->GetStorageShape();
    auto yShape = context->GetOutputShape(0);
    
    // Shape 推导逻辑
    std::vector<int64_t> yShapeVec;
    for (size_t i = 0; i < xShape.GetDimNum(); i++) {
        yShapeVec.push_back(xShape.GetDim(i));
    }
    yShapeVec.back() = xShape.GetDim(xShape.GetDimNum() - 1) / 2;
    
    yShape->SetStorageShape(gert::Shape(yShapeVec));
    return ge::GRAPH_SUCCESS;
}
}
```

### 4.2 转换为 Meta 函数
```cpp
// 迁移后的 Meta 函数
std::tuple<torch::Tensor, torch::Tensor> op_name_meta(
    const torch::Tensor x, ...) {
    
    std::vector<int64_t> xShape = x.sizes().vec();
    std::vector<int64_t> yShape(xShape);
    yShape.back() = xShape.back() / 2;
    
    torch::Tensor yOutTensor = torch::empty(yShape,
        torch::dtype(c10::ScalarType::Char)
        .device(x.device())
        .layout(x.layout()));
    
    return std::make_tuple(yOutTensor, ...);
}
```

## 5. 从 Kernel 提取 TilingKey 分支
### 5.1 扫描 Kernel 文件
```cpp
// op_kernel/op_name.cpp

extern "C" __global__ __aicore__ void op_name(
    GM_ADDR xGM, ..., GM_ADDR tiling)
{
    if (TILING_KEY_IS(10000)) {
        GET_TILING_DATA_WITH_STRUCT(TilingData, tilingDataIn, tiling);
        OpImpl<float, half, int8_t, 1, 1> op;
        op.Init(xGM, ..., &tilingDataIn);
        op.Process();
    } else if (TILING_KEY_IS(10001)) {
        // ...
    } else if (TILING_KEY_IS(10002)) {
        // ...
    }
    // ... 可能有几十个分支
}
```

### 5.2 提取 TilingKey 列表
```yaml
tiling_keys:
  - key: 10000
    name: STATIC_FLOAT16_X
    description: FP16 输入，静态量化，per-tensor scale
  - key: 10001
    name: STATIC_BFLOAT16_X
    description: BF16 输入，静态量化，per-tensor scale
  - key: 10002
    name: STATIC_FLOAT16_XD
    description: FP16 输入，静态量化，per-channel scale
  # ...
```

### 5.3 用户确认保留分支
```
[检测到 24 个 TilingKey 分支]
  1. STATIC_FLOAT16_X (10000) - FP16 输入，静态量化，per-tensor
  2. STATIC_BFLOAT16_X (10001) - BF16 输入，静态量化，per-tensor
  3. STATIC_FLOAT16_XD (10002) - FP16 输入，静态量化，per-channel
  ...

请指定需要保留的分支（输入编号或 key，用逗号分隔）:
> 10000, 10002

将保留 2 个分支，是否继续？[Y/n]
> Y
```

## 6. 完整信息提取报告
提取完成后，生成信息报告：
```yaml
operator:
  name: dequant_swiglu_quant
  source_dir: ops-nn/quant/dequant_swiglu_quant/
  target_dir: csrc/dequant_swiglu_quant/ascend910b/
  
inputs:
  - {name: x, type: Tensor, required: true}
  - {name: weight_scale, type: Tensor, required: false}
  # ...

outputs:
  - {name: y, type: Tensor}
  - {name: scale, type: Tensor}
  
attrs:
  - {name: activate_left, type: bool, default: false}
  - {name: quant_mode, type: string, default: "static"}
  # ...

tiling:
  source_file: op_host/dequant_swiglu_quant_tiling_910b.cpp
  has_ge_context: true
  tiling_data_macro: true

kernel:
  source_file: op_kernel/dequant_swiglu_quant.cpp
  tiling_keys:
    - 10000  # STATIC_FLOAT16_X
    - 10002  # STATIC_FLOAT16_XD
  
migration_plan:
  - keep_tiling_keys: [10000, 10002]
  - target_soc: ascend910b
  - output_dir: user_specified_path
```
