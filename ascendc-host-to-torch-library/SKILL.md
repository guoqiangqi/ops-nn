---
name: ascendc-host-to-torch-library
description: |
  将 Ascend C 算子从 Host/Device 分离模式迁移到 torch.library 直调模式（<<<>>>语法）。
  
  触发场景：用户提到"迁移算子"、"Host/Device分离改直调"、"aclnn转torch.library"、"<<<>>>直调"、"GE-free改造"、"算子迁移到csrc"等。
  
  当用户需要将 ops-nn 仓库中的 Host/Device 分离算子迁移到统一的 torch.library 框架时使用此 skill。
---

# Ascend C 算子从 Host/Device 分离迁移到 torch.library 指南

## 1. 概述

本指南介绍将 Ascend C 算子从传统 **Host/Device 分离模式** 迁移到 **torch.library 直调模式** 的方法。

### 1.1 迁移前后对比

| 维度 | 分离模式（原始） | torch.library 框架（迁移后） |
|------|------------------|------------------------------|
| 代码组织 | `op_host/` + `op_kernel/` 分离 | 单一 `csrc/{算子名}/{soc}/` 目录 |
| 注册机制 | aclnn API + REGISTER_OP | `TORCH_LIBRARY_FRAGMENT` + `TORCH_LIBRARY_IMPL` |
| Shape 推导 | `{算子名}_infershape.cpp` | Meta 函数（同一文件内） |
| Kernel 启动 | 框架自动调度 | `<<<blockDim, nullptr, stream>>>` |
| 调用入口 | `aclnnXxx` | `torch.ops.{lib_name}.{op_name}` |
| Tiling | 依赖 `gert::TilingContext*` | 自定义 struct 传参（GE-free） |

### 1.2 目录结构对比

**原始分离模式：**
```
ops-nn/category/op_name/
├── op_host/                    # Host 侧
│   ├── op_name_def.cpp         # 算子定义
│   ├── op_name_tiling.cpp      # Tiling 实现
│   └── op_name_infershape.cpp  # Shape 推导
├── op_kernel/                  # Kernel 侧
│   └── op_name.cpp             # Kernel 实现
└── op_graph/                   # 算子原型（可选）
```

**torch.library 框架：**
```
csrc/op_name/ascend910b/
├── CMakeLists.txt              # 仅一行：add_sources("--npu-arch=dav-2201")
├── op_name.cpp                 # 统一入口（Schema + Meta + Kernel + NPU实现）
├── op_name.h                   # PyTorch 工具函数
├── op_name_tiling.h            # Tiling 类（GE-free 版本）
└── op_kernel/                  # Kernel 侧（基本不变）
    ├── op_name_tilingdata.h    # TilingData struct
    └── op_name_impl.h          # Kernel 实现类
```

---

## 2. 迁移步骤总览

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          完整迁移流程                                     │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  [阶段 1: 信息提取]                                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ 1.1 扫描 op_host/ 和 op_kernel/ 目录                                 │ │
│  │ 1.2 从 {算子名}_def.cpp 提取：输入、输出、属性                         │ │
│  │ 1.3 从 {算子名}_infershape.cpp 提取 Shape 推导逻辑                    │ │
│  │ 1.4 识别 Tiling 文件（如有多个，按芯片/数据类型筛选或让用户指定）        │ │
│  │ 1.5 从 op_kernel/ 提取 TilingKey 分支                                │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                           │
│  [阶段 2: Tiling 改造]                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ 2.1 定义 TensorDescTiling / AttrTiling struct                        │ │
│  │ 2.2 改造 Tiling 类：移除 GE Context，改用 struct 传参                  │ │
│  │ 2.3 改造 TilingData：宏定义 → 标准 struct                              │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                           │
│  [阶段 3: Kernel 改造]                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ 3.1 精简 TilingKey 分支（仅保留目标场景）                               │ │
│  │ 3.2 改造 Kernel 入口：移除 extern "C"，直接传 TilingData struct        │ │
│  │ 3.3 TilingData 访问方式：get_xxx() → 成员变量                          │ │
│  │ 3.4 添加 <<<>>> Kernel Launch 函数                                    │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                           │
│  [阶段 4: 统一入口文件]                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ 4.1 Schema 定义 (TORCH_LIBRARY_FRAGMENT)                              │ │
│  │ 4.2 Meta 函数 (InferShape + InferDtype)                               │ │
│  │ 4.3 Kernel 实现 (__global__ __aicore__)                               │ │
│  │ 4.4 NPU 实现 (参数校验 + Tiling + OpCommand::RunOpApiV2)              │ │
│  │ 4.5 注册到 Meta 和 PrivateUse1                                        │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                              ↓                                           │
│  [阶段 5: 构建配置]                                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐ │
│  │ 5.1 创建 CMakeLists.txt                                               │ │
│  │ 5.2 创建工具函数头文件                                                  │ │
│  │ 5.3 输出到用户指定目录                                                  │ │
│  └─────────────────────────────────────────────────────────────────────┘ │
│                                                                          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 阶段详解

### 3.1 阶段 1: 信息提取

详细步骤请参考 [references/info-extraction.md](references/info-extraction.md)

**核心要点：**
1. 从 `op_host/{算子名}_def.cpp` 提取输入/输出/属性信息
2. 如有多个 Tiling 文件，根据芯片类型和数据类型筛选，不确定时让用户指定
3. 提取 TilingKey 分支，让用户确认需要保留的分支

### 3.2 阶段 2: Tiling 改造

详细步骤请参考 [references/tiling-migration.md](references/tiling-migration.md)

**核心改造点：**
- 移除 `gert::TilingContext*` 依赖
- 定义 `TensorDescTiling` 和 `AttrTiling` struct
- 改造 `DoTiling` 函数签名
- TilingData 从宏定义改为标准 struct

### 3.3 阶段 3: Kernel 改造

详细步骤请参考 [references/kernel-migration.md](references/kernel-migration.md)

**核心改造点：**
- 精简 TilingKey 分支（仅保留用户指定的场景）
- 移除 `extern "C"` 和 `GM_ADDR tiling` 参数
- 直接传递 TilingData struct
- 使用 `<<<blockDim, nullptr, stream>>>` 语法

### 3.4 阶段 4: 统一入口文件

详细模板请参考 [references/unified-entry.md](references/unified-entry.md)

**文件结构：**
```cpp
namespace ascend_ops {
namespace OpNameNs {

// 1. Schema 注册
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m) { ... }

// 2. Meta 函数
std::tuple<...> op_name_meta(...) { ... }
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m) { ... }

// 3. Kernel 实现
__global__ __aicore__ void OpNameKernelLaunch_KEY(...) { ... }

// 4. NPU 实现
std::tuple<...> op_name_npu(...) { ... }
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m) { ... }

} // namespace OpNameNs
} // namespace ascend_ops
```

---

## 4. 关键要点

### 4.1 Schema 语法

```cpp
m.def("op_name(Tensor x, *, Tensor? optional_input=None, "
      "bool flag=False, int mode=0) -> (Tensor, Tensor)");
```

- `Tensor?` 表示可选 Tensor
- `*` 后面是关键字参数
- `-> (Tensor, Tensor)` 表示多输出

### 4.2 Meta 函数

用于推导输出 Shape 和 Dtype，支持 `torch.compile`、AutoGrad、AclGraph：

```cpp
std::tuple<torch::Tensor, torch::Tensor> op_name_meta(
    const torch::Tensor x, const c10::optional<torch::Tensor> optional_input, ...) {
    // 推导 shape
    std::vector<int64_t> yShape = ...;
    // 推导 dtype
    c10::ScalarType yDtype = ...;
    
    torch::Tensor yOutTensor = torch::empty(yShape,
        torch::dtype(yDtype).device(x.device()).layout(x.layout()));
    return std::make_tuple(yOutTensor, ...);
}
```

### 4.3 OpCommand 封装（必须）

Kernel Launch 必须通过 `OpCommand::RunOpApiV2` 封装：

```cpp
auto acl_call = [=]() mutable -> int {
    if (tilingKey == KEY_1) {
        OpNameKernelLaunch_KEY1<<<blockDim, nullptr, stream>>>(..., tilingData);
    } else if (tilingKey == KEY_2) {
        OpNameKernelLaunch_KEY2<<<blockDim, nullptr, stream>>>(..., tilingData);
    } else {
        TORCH_CHECK(false, "unsupported tilingKey: %lu\n", tilingKey);
    }
    return 0;
};

at_npu::native::OpCommand::RunOpApiV2("OP_NAME", acl_call);
```

### 4.4 类型组合管理

对于支持多种数据类型组合的算子：

```cpp
struct TypeCombo {
    c10::ScalarType input_x;
    c10::ScalarType input_weight;
    c10::ScalarType output_y;
    // ...
};

const std::vector<c10::ScalarType> SUPPORTED_DTYPE_X = {c10::ScalarType::Half, c10::ScalarType::BFloat16};
const std::vector<c10::ScalarType> SUPPORTED_DTYPE_WEIGHT = {c10::ScalarType::Float, c10::ScalarType::Float};
const std::vector<c10::ScalarType> SUPPORTED_DTYPE_OUT = {c10::ScalarType::Char, c10::ScalarType::Char};

const std::vector<TypeCombo>& getSupportedCombos() {
    static const auto combos = TypeComboManager::createCombosFromLists(
        SUPPORTED_DTYPE_X, SUPPORTED_DTYPE_WEIGHT, ..., SUPPORTED_DTYPE_OUT);
    return combos;
}
```

### 4.5 注册机制

```cpp
// Schema 定义（只声明，不实现）
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m) {
    m.def("op_name(...)");
}

// Meta 实现（用于图模式优化）
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m) {
    m.impl("op_name", &op_name_meta);
}

// NPU 实现（实际运行）
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m) {
    m.impl("op_name", op_name_npu);
}
```

### 4.6 Kernel 实现文件保持原样

**重要约束**：根据 TilingKey 选中的 Kernel `.h` 代码（如 `op_kernel/op_name_impl.h`），**不需要修改，不需要裁剪里面的内容，尽量保持原有实现**。

具体要求：
1. **直接复制**：将原始 `op_kernel/` 目录下的 `.h` 文件直接复制到迁移后的 `op_kernel/` 目录
2. **不做裁剪**：即使只保留部分 TilingKey 分支，Kernel 实现类（`OpImpl`）的代码也不做任何删减
3. **仅改访问方式**：只需将 `tilingData->get_xxx()` 改为 `tilingData->xxx`（或 `tilingData.xxx`）
4. **保持模板参数**：Kernel 类的模板参数（如 `<half, float, int8_t, 1, 1>`）保持不变

```cpp
// op_kernel/op_name_impl.h - 保持原有实现，仅修改 TilingData 访问方式

template<typename X_T, typename BIAS_T, typename Y_T, int ACT_LEFT, int QUANT_MODE>
class OpImpl {
public:
    __aicore__ inline void Init(
        __gm__ uint8_t* xGM,
        __gm__ uint8_t* yGM,
        SwiGluTilingData* tilingData,  // 指针类型保持不变
        AscendC::TPipe* pipe)
    {
        // 仅修改这里：get_xxx() → xxx
        rowLen_ = tilingData->rowLen;      // 原来是: tilingData->get_rowLen()
        colLen_ = tilingData->colLen;      // 原来是: tilingData->get_colLen()
        // ... 其他代码完全不变
    }

    // Process() 等其他方法完全不变
};
```

---

## 5. 常见问题

### 5.1 编译错误

| 错误信息 | 原因 | 解决方案 |
|---------|------|---------|
| `undefined reference to 'gert::...'` | 未完全移除 GE 依赖 | 检查 Tiling 类是否还有 `context_` 相关代码 |
| `no match dtype combo` | 类型组合不匹配 | 检查 `SUPPORTED_DTYPE_*` 列表是否包含输入类型 |
| `unsupported tilingKey` | TilingKey 分支未实现 | 确认保留的 TilingKey 是否正确 |

### 5.2 运行时错误

| 错误信息 | 原因 | 解决方案 |
|---------|------|---------|
| `tensor must be on NPU device` | 输入不在 NPU 上 | 检查 `checkTensorOnNPU` 调用 |
| `workspace allocate failed` | 内存分配失败 | 检查 `workspaceSize` 计算 |
| `Kernel launch failed` | Kernel 启动失败 | 检查 `<<<>>>` 参数和 stream 获取 |

---

## 6. 迁移清单

| 改造项 | 说明 | 参考文档 |
|-------|------|---------|
| 目录结构 | 迁移到 `csrc/{算子名}/{soc}/` | - |
| 信息提取 | 从 `_def.cpp` 提取输入/输出/属性 | [info-extraction.md](references/info-extraction.md) |
| Tiling 文件选择 | 多文件时按芯片/类型筛选或用户指定 | [info-extraction.md](references/info-extraction.md) |
| Tiling 改造 | 移除 GE Context，改用 struct 传参 | [tiling-migration.md](references/tiling-migration.md) |
| TilingData | 宏定义改为标准 struct | [tiling-migration.md](references/tiling-migration.md) |
| Kernel 入口 | 移除 `extern "C"`，直接传 struct | [kernel-migration.md](references/kernel-migration.md) |
| TilingKey 精简 | 仅保留实际场景所需分支 | [kernel-migration.md](references/kernel-migration.md) |
| Schema 定义 | 使用 `TORCH_LIBRARY_FRAGMENT` | [unified-entry.md](references/unified-entry.md) |
| Meta 函数 | 实现 InferShape + InferDtype | [unified-entry.md](references/unified-entry.md) |
| NPU 实现 | 使用 `OpCommand::RunOpApiV2` | [unified-entry.md](references/unified-entry.md) |
| 类型映射 | c10::ScalarType ↔ 自定义类型 | [type-mapping.md](references/type-mapping.md) |
| API 映射 | GE API → GE-free API | [api-mapping.md](references/api-mapping.md) |

---

## 7. 参考示例

完整迁移示例请参考：
- `/mnt/workspace/gitCode/zhidiao/ops-nn/examples/fast_kernel_launch_example/`
- `/mnt/workspace/gitCode/zhidiao/ops-nn/examples/fast_kernel_launch_example/aclnn_to_zhidiao.md`
