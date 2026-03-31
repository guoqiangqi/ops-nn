# Ascend C 算子从 aclnn 调用迁移为 <<<>>> 直调，并支持接入 torch.library 指南

> 本文档从 `matmul/{operator}` (CANN 分离架构) 迁移到 `examples/fast_kernel_launch_example/csrc/{operator}/ascend910b` (torch.library `<<<` 直调) 的完整操作手册（本文档以 matmul/quant_batch_matmul_v3 在 910B 场景的 int8 @ int8 部分数据流为例）。

**目标**: 在目标目录下生成可通过 `<<<>>>` 直接调用 NPU 核函数的 torch.library 算子，同时附带独立的 tiling 调试环境。

**背景**: 原始 PyTorch->Aclnn->InferShape->Tiling->Kernel，改为 PyTorch->Tiling->Kernel，减少了调用流程和依赖，适合快速调试。

---

## 一、迁移原理

### 1.1 核心问题

原始 tiling 代码的基类 `TilingBaseClass` (`common/inc/op_host/tiling_base.h`) 持有 `gert::TilingContext *context_`，整个 tiling 链路通过 context 获取输入/属性/平台信息。迁移的核心是构造 `PureTilingBaseClass`（从 `TilingBaseClass` 构造函数去掉 context 入参得到），用 `std::vector<PureTensor>` 来构造算子输入，替代 context。

**类继承关系（以 qbmmv3 为例）**:
```
源: QuantBatchMatmulV3BasicTiling → QuantBatchMatmulV3Tiling → QuantBatchMatmulV3TilingBase → Ops::NN::Optiling::TilingBaseClass (持有 context_)

↓ 迁移

目标: QuantBatchMatmulV3BasicTiling → QuantBatchMatmulV3Tiling → QuantBatchMatmulV3TilingBase → Ops::NN::PureOptiling::PureTilingBaseClass (无 context)
```

### 1.2 源目录 vs 目标目录

```
源: matmul/{operator}/
├── op_host/op_tiling/           # Tiling 代码 (依赖 gert::TilingContext)
├── op_kernel/                   # 内核实现 (不修改，直接引用)
└── op_api/                      # 框架注册 (不迁移)

目标: examples/fast_kernel_launch_example/csrc/{operator}/ascend910b/
├── CMakeLists.txt               # 根编译配置 (仅 add_sources)
├── {operator}_custom.cpp        # torch.library 注册 + 核函数
└── op_tiling/                   # 精简的 Tiling 代码
    ├── tiling_base.h            # [新建] PureTilingBaseClass
    ├── *_tiling_base.h/cpp      # [修改] 移除 context 依赖
    ├── *_basic_tiling.h/cpp     # [修改] 简化构造
    ├── *_tiling.h/cpp           # [修改] 返回值改 bool
    ├── *_tiling_cache.h/cpp     # [修改] 命名空间+include 路径
    ├── *_compile_info.h         # [直接复制]
    ├── *_info_factory.h         # [直接复制]
    ├── CMakeLists.txt           # [新建] 独立调试用
    ├── main.cpp                 # [新建] 调试入口
    └── test.sh                  # [新建] 一键编译运行
```

---

## 二、完整文件映射表

| 源文件 (`matmul/{operator}/op_host/op_tiling/`) | 目标文件 | 处理方式 | 关键改动 |
|---|---|---|---|
| `*_tiling_base.h` | `*_tiling_base.h` | 复制并修改 | 改继承、加 Attr 结构体、改签名 |
| `*_tiling_base.cpp` | `*_tiling_base.cpp` | 复制并修改 | context→inTensors、InitCompileInfo 重写 |
| `*_basic_tiling.h` | `*_basic_tiling.h` | 复制并修改 | 简化构造、移除 context 成员 |
| `*_basic_tiling.cpp` | `*_basic_tiling.cpp` | 复制并修改 | 可能需要内联嵌入依赖代码 |
| `*_tiling.h` | `*_tiling.h` | 复制并修改 | 简化构造、改返回值 |
| `*_tiling.cpp` | `*_tiling.cpp` | 复制并修改 | 改构造函数、移除 context 调用 |
| `*_tiling_cache.h` | `*_tiling_cache.h` | 复制并修改 | include 路径、命名空间 |
| `*_tiling_cache.cpp` | `*_tiling_cache.cpp` | 复制并修改 | 命名空间 |
| `*_compile_info.h` | `*_compile_info.h` | 直接复制 | 无改动 |
| `*_info_factory.h` | `*_info_factory.h` | 直接复制 | 无改动 |
| `platform_util.h/cpp` | 不复制 | 吸收到 InitCompileInfo | 功能由 PlatformAscendCManager 替代 |
| 无 | `tiling_base.h` | 新建 | PureTilingBaseClass |
| 无 | `{operator}_custom.cpp` | 新建 | torch.library 包装层 |
| 无 | `CMakeLists.txt` (op_tiling) | 新建 | 独立调试编译配置 |
| 无 | `main.cpp` | 新建 | tiling 调试入口 |
| 无 | `test.sh` | 新建 | 一键编译运行 |

### 直接引用的文件（不复制，通过 include 路径引用）

| 文件 | 来源路径 | 说明 |
|---|---|---|
| `*_kernel_tiling_data.h` | `matmul/{operator}/op_kernel/` | TilingData 结构体定义 |
| `{operator}.h`, `{operator}_cube_basic.h` 等 | `matmul/{operator}/op_kernel/` | Kernel 实现 |
| `{operator}_tiling_key.h` | `matmul/{operator}/op_kernel/` | TilingKey 定义 |
| `math_util.h`, `hash.h`, `tiling_type.h` | `matmul/common/op_host/op_tiling/` | 公共工具 |
| `tiling_cache.h` | `matmul/common/op_host/op_tiling/` | Tiling 缓存模板 |
| `op_cache_tiling.h`, `legacy_common_manager.h` | `common/inc/` | 公共组件 |

---

## 三、迁移操作步骤

### 阶段 1: 创建目标目录结构

```bash
TARGET=examples/fast_kernel_launch_example/csrc/{operator}/ascend910b
mkdir -p $TARGET/op_tiling
```

### 阶段 2: 复制并创建文件

```bash
SOURCE=matmul/{operator}/op_host/op_tiling

# 直接复制（无需修改）
cp $SOURCE/*_compile_info.h    $TARGET/op_tiling/
cp $SOURCE/*_info_factory.h    $TARGET/op_tiling/

# 复制并修改（阶段 3 处理）
cp $SOURCE/*_tiling_base.h     $TARGET/op_tiling/
cp $SOURCE/*_tiling_base.cpp   $TARGET/op_tiling/
cp $SOURCE/*_basic_tiling.h    $TARGET/op_tiling/
cp $SOURCE/*_basic_tiling.cpp  $TARGET/op_tiling/
cp $SOURCE/*_tiling.h          $TARGET/op_tiling/
cp $SOURCE/*_tiling.cpp        $TARGET/op_tiling/
cp $SOURCE/*_tiling_cache.h    $TARGET/op_tiling/
cp $SOURCE/*_tiling_cache.cpp  $TARGET/op_tiling/

# 新建（阶段 4 处理）
touch $TARGET/op_tiling/tiling_base.h
touch $TARGET/{operator}_custom.cpp
touch $TARGET/op_tiling/CMakeLists.txt
touch $TARGET/op_tiling/main.cpp
touch $TARGET/op_tiling/test.sh
```

### 阶段 3: 逐文件修改 tiling 代码

以下按修改顺序排列（先修改被依赖的文件）。

#### 步骤 3.1: 新建 `tiling_base.h`

创建 `Ops::NN::PureOptiling::PureTilingBaseClass`，替代 `Ops::NN::Optiling::TilingBaseClass`。

**关键设计点**:
- 默认构造函数（无 `gert::TilingContext*`）
- `DoTiling(vector<PureTensor>)` 替代 `DoTiling()` (从 context 读取)
- 虚函数返回 `bool` 替代 `ge::graphStatus`
- 无 `PostTiling()`（原始版用于向 context 写回 tiling data）
- `DumpTilingInfo()` 简化为 printf

**PureTensor 结构体**:
```cpp
struct PureTensor {
    std::vector<int64_t> tShape;       // 替代 gert::StorageShape
    ge::DataType tDataType = ge::DT_MAX; // 替代 context_->GetInputDesc()->GetDataType()
    bool tIsNull = false;               // 替代 context_->GetOptionalInputShape() == nullptr
};
```

**DoTiling 执行流程**（对应原始 TilingBaseClass::DoTiling）:
```cpp
bool DoTiling(std::vector<PureTensor> inTensorsSrc) {
    inTensors = inTensorsSrc;
    // 1. GetPlatformInfo  2. GetShapeAttrsInfo  3. IsCapable
    // 4. DoOpTiling       5. DoLibApiTiling     6. GetWorkspaceSize
    // 7. DumpTilingInfo（无 PostTiling）
}
```

#### 步骤 3.2: 修改 `*_tiling_base.h`

| 改动项 | 原始 | 修改后 |
|--------|------|--------|
| 头文件引用 | `#include "op_host/tiling_base.h"` | `#include "tiling_base.h"` |
| 继承 | `public Ops::NN::Optiling::TilingBaseClass` | `public Ops::NN::PureOptiling::PureTilingBaseClass` |
| 构造函数 | `explicit(gert::TilingContext *context, bool isTilingOut)` | `() = default` |
| 虚函数返回值 | `ge::graphStatus` | `bool` |
| 成员 `inputParams_` | `QuantBatchMatmulInfo &inputParams_`（引用） | `QuantBatchMatmulInfo inputParams_`（值） |

**新增成员**:
```cpp
// 用于传递算子属性（原来通过 context_->GetAttrs() 获取）
struct QbmmAttr {
    int64_t outDtype = 0L;
    bool transA = false;
    bool transB = false;
    uint64_t groupSize = 0;
};
QbmmAttr qbmmAttr;               // 新增
std::vector<int64_t> outShape;   // 新增
```

**移除的方法**（依赖 context 或纯校验）:
- `CheckContext()` — context 校验
- `GetX1Shape()` / `GetX2Shape()` / `GetScaleShape()` 等 — 从 context 获取 shape
- `CheckDtype()` / `CheckShape()` — 纯校验逻辑
- `PostTiling()` — 向 context 写回数据

#### 步骤 3.3: 修改 `*_tiling_base.cpp`

**通用替换规则**:

| 原始代码 | 替换为 | 说明 |
|----------|--------|------|
| `context_->GetInputShape(idx)->GetOriginShape()` | `inTensors[idx].tShape` | 获取 shape |
| `context_->GetOptionalInputShape(idx) == nullptr` | `inTensors[idx].tIsNull` | 检查可选输入 |
| `context_->GetInputDesc(idx)->GetDataType()` | `inTensors[idx].tDataType` | 获取 dtype |
| `context_->GetAttrs()->GetAttrPointer<T>(idx)` | `qbmmAttr.xxx` | 获取属性 |
| `shape.GetDim(i)` | `shape[i]` | vector 直接索引 |
| `shape.GetDimNum()` | `shape.size()` | 维度数 |
| `context_->GetPlatformInfo()` | `PlatformAscendCManager::GetInstance()` | 平台信息 |
| `context_->GetCompileInfo()` | `InitCompileInfo()` | 编译信息 |
| `return ge::GRAPH_SUCCESS` | `return true` | |
| `return ge::GRAPH_FAILED` | `return false` | |
| `OP_LOGE_IF(!expr, ge::GRAPH_FAILED, ...)` | `OP_LOGE_IF(!expr, false, ...)` | 第二参数改 false |

**`AnalyzeInputs()` 修改**:
```cpp
// 原始 - 通过 context 获取
auto x1Shape = GetX1Shape(GetX1Idx());
inputParams_.isPertoken = GetPertokenShape(GetPertokenIdx()) != nullptr;

// 修改后 - 通过 inTensors 获取
auto x1Shape = inTensors[GetX1Idx()].tShape;
inputParams_.isPertoken = !inTensors[GetPertokenIdx()].tIsNull;
```

**`AnalyzeAttrs()` 修改**:
```cpp
// 原始 - 从 context 获取属性
auto attrs = context_->GetAttrs();
inputParams_.transA = attrs->GetAttrPointer<bool>(1) ? *... : false;

// 修改后 - 从 qbmmAttr 获取
inputParams_.outDtype = qbmmAttr.outDtype;
inputParams_.transA = qbmmAttr.transA;
inputParams_.transB = qbmmAttr.transB;
```

**`AnalyzeDtype()` 修改**:
```cpp
// 原始 - 从 context 获取 dtype 并做复杂校验
inputParams_.aDtype = context_->GetInputDesc(GetX1Idx())->GetDataType();
OP_TILING_CHECK(!CheckDtype(), ...);

// 修改后 - 直接设置默认值或从 inTensors 获取，去掉 CheckDtype 校验
SetFormat();  // 只保留 format 设置逻辑
```

**`InitCompileInfo()` 修改** — **最关键的改动**:

原始代码通过 `context_->GetPlatformInfo()` + `context_->GetCompileInfo()` 获取硬件参数和能力标志。修改后使用 `PlatformAscendCManager` 单例获取参数，**能力标志需要硬编码**:

```cpp
void InitCompileInfo() {
    auto ascendcPlatform = *platform_ascendc::PlatformAscendCManager::GetInstance();
    compileInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo_.socVersion = ascendcPlatform.GetSocVersion();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfo_.l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo_.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo_.l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo_.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo_.l0bSize);

    // ⚠️ 关键：以下标志原本通过 GetPlatformRes() 获取，必须根据目标平台硬编码
    // 910B (dav-2201) 的典型值:
    compileInfo_.supportL0c2Out = true;    // L0C 直接搬出到 output
    compileInfo_.supportL12BtBf16 = false;  // L1 转 BT 支持 bf16
    compileInfo_.supportMmadS8S4 = false;   // mmad 支持 s8s4
    compileInfoInit_ = true;
}
```

#### 步骤 3.4: 修改 `*_basic_tiling.h/cpp`

```cpp
// 原始构造
explicit QuantBatchMatmulV3BasicTiling(gert::TilingContext *contextIn)
    : QuantBatchMatmulV3Tiling(contextIn), context(contextIn) { }

// 修改后
QuantBatchMatmulV3BasicTiling() = default;
// 移除 gert::TilingContext *context 成员
```

**可能需要内联嵌入的代码**: 某些 tiling 实现文件（如 `*_basic_tiling.cpp`）可能引用了 `legacy_common_manager.h` 中的类。由于独立编译环境无法链接对应的 `.so`，需要将 `LegacyCommonMgr` 类的实现直接嵌入到 cpp 文件中。这通常包括:
- `LegacyCommonMgr` 类的构造/析构/dlopen 逻辑（约 200 行）
- `MurmurHash` 函数（约 30 行）

这些代码位于 `common/src/legacy_common_manager.cpp` 和 `common/inc/legacy_common_manager.h`，需要完整复制到对应的 cpp 文件中。

#### 步骤 3.5: 修改 `*_tiling.h/cpp`

```cpp
// 原始构造
explicit QuantBatchMatmulV3Tiling(gert::TilingContext *context);
// 成员
QuantBatchMatmulV3TilingData tilingDataSelf_{};
QuantBatchMatmulV3TilingData &tilingData_;  // 引用，指向 tilingDataSelf_

// 修改后
QuantBatchMatmulV3Tiling();
// 构造函数实现
QuantBatchMatmulV3Tiling::QuantBatchMatmulV3Tiling() {
    InitCompileInfo();  // 替代原始的从 context 初始化
}
// 成员
QuantBatchMatmulV3TilingData tilingData_{};  // 值类型，不再需要引用
```

**移除的方法**:
- `Reset(gert::TilingContext *context)` — 重置 context
- `PostTiling()` — 向 context 写回 tiling data
- `CheckDtype()` / `CheckShape()` — 纯校验
- `GetTbeTiling()` — 从 context 获取 tbe tiling（如果存在）

#### 步骤 3.6: 修改 `*_tiling_cache.h/cpp`

仅两处改动:

```cpp
// 1. include 路径
// 原始
#include "common/op_host/op_tiling/tiling_cache.h"
// 修改后
#include "matmul/common/op_host/op_tiling/tiling_cache.h"

// 2. 命名空间
// 原始
explicit QuantBatchMatmulV3HashInput(const QuantBatchMatmulInfo &params,
    const Ops::NN::Optiling::AiCoreParams &aicoreParams);
// 修改后
explicit QuantBatchMatmulV3HashInput(const QuantBatchMatmulInfo &params,
    const Ops::NN::PureOptiling::AiCoreParams &aicoreParams);
```

`.cpp` 文件做相同的命名空间修改。

### 阶段 4: 新建 custom.cpp 和 CMakeLists

#### 步骤 4.1: 新建 `{operator}_custom.cpp`

##### 4.1.1 核函数抽取

`{operator}_custom.cpp` 中的核函数（`__global__ __aicore__`）来源于 `matmul/{operator}/op_kernel/{operator}.cpp`，通过以下步骤抽取：

**源文件特征**: 原始 `.cpp` 是一个高度泛化的调度入口，通过模板参数 + 条件编译 + `if constexpr` 覆盖所有平台/类型/转置组合。以 qbmmv3 为例，源函数签名为:
```cpp
template <int TRANS, int KERNEL_TEMPLATE_TYPE, int PERTOKEN, int OPTIONATTR>
__global__ __aicore__ void quant_batch_matmul_v3(GM_ADDR x1, ..., GM_ADDR tiling)
```

**抽取规则**:

1. **选定场景分支** — 根据目标平台和数据类型，在源文件的 `if constexpr` / `#if` 分支中定位对应的 `INVOKE_*` 宏调用。例如 910B + int8 + 无转置 + BASIC 模板对应 `INVOKE_QUANT_BATCH_MATMUL_V3_CUBE_IMPL(false, false)`

2. **展开宏** — 将 `INVOKE_*` 宏展开为实际代码。宏内部的模式统一为:
   ```cpp
   {KernelClass}<模板参数> op;
   op.Init(x1, x2, ..., workSpace, tilingData, &tPipe);
   op.Process();
   ```

3. **固化模板参数** — 源文件的编译期类型（`DTYPE_X1`、`FORMAT_X1` 等）由 CANN 编译系统注入，迁移后改为显式 `#define`:
   ```cpp
   // 源: 由编译系统传入 -DORIG_DTYPE_X1=DT_INT8 等
   // 目标: 直接定义
   #define QBMMV3_DTYPE_X1 int8_t
   #define QBMMV3_FORMAT_X1 2    // 2=ND
   ```

4. **简化 TilingData 传递** — 源文件从 `GM_ADDR tiling` 反序列化（`GET_TILING_DATA(tilingData, tiling)`），迁移后改为核函数参数直传:
   ```cpp
   // 源: __global__ void kernel(..., GM_ADDR tiling) { GET_TILING_DATA(td, tiling); ... }
   // 目标: __global__ void kernel(..., TilingData tilingData) { /* 直接使用 */ }
   ```

5. **移除多余逻辑** — 源文件中的 workspace 空指针检查、`REGISTER_TILING_DEFAULT`、其他平台分支等均可删除

**kernel 类本身不修改**，仍通过 `#include` 引用原始头文件（如 `quant_batch_matmul_v3_cube_basic.h`、`quant_batch_matmul_v3.h`）。

##### 4.1.2 文件结构

**固定结构**（参照 `qbmmv3_custom.cpp`）:

```cpp
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernel_operator.h"

// 引用原始 kernel（从 ops-nn 根目录）
#include "matmul/{operator}/op_kernel/{operator}.h"
#include "matmul/{operator}/op_kernel/{operator}_kernel_tiling_data.h"

// 引用本地 tiling
#include "op_tiling/{operator}_basic_tiling.h"

// 1. 宏定义（需与算子规格匹配）
#define {OP}_DTYPE_X1 int8_t
#define {OP}_DTYPE_X2 int8_t
// ...

// 2. 核函数定义
__global__ __aicore__ void {op}_kernel(
    GM_ADDR x1, GM_ADDR x2, ..., 
    {Operator}TilingData tilingData)
{
    AscendC::{Operator}Kernel<...> op;
    AscendC::TPipe tPipe;
    GM_ADDR workSpace;
    op.Init(x1, x2, ..., workSpace, &tilingData, &tPipe);
    op.Process();
}

// 3. Python 调用入口
namespace ascendc_ops {
at::Tensor ascendc_{op}(const at::Tensor& x1, const at::Tensor& x2, ...) {
    // 3a. 初始化 tiling
    optiling::{Operator}BasicTiling tiling;

    // 3b. 从 tensor 获取 shape，构造 PureTensor
    using Ops::NN::PureOptiling::PureTensor;
    std::vector<PureTensor> inTensors;
    // ... push_back 各输入

    // 3c. 执行 tiling
    tiling.DoTiling(inTensors);

    // 3d. 准备输出 + 调用核函数
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    uint32_t numBlocks = tiling.tilingData_.matmulTiling.usedCoreNum;
    {op}_kernel<<<numBlocks, nullptr, aclStream>>>(..., tiling.tilingData_);

    return y;
}
}

// 4. torch.library 注册
TORCH_LIBRARY(ascendc_ops, m) {
    m.def("ascendc_{op}(...) -> Tensor");
}
TORCH_LIBRARY_IMPL(ascendc_ops, PrivateUse1, m) {
    m.impl("ascendc_{op}", TORCH_FN(ascendc_ops::ascendc_{op}));
}
```

#### 步骤 4.2: 根 CMakeLists.txt

实际的根 CMakeLists.txt 非常简单（由上级构建系统驱动）:

```cmake
add_sources("--npu-arch=dav-2201")
```

2201 代表 ascend910b, 3510 代表 ascend950

#### 步骤 4.3: op_tiling 独立调试 CMakeLists.txt

详见 [第五节: Tiling 独立调试](#五tiling-离线独立调试)。

---

## 四、Include 路径配置

源码引用了来自不同位置的文件。`target_include_directories` 必须覆盖所有来源:

| 引用路径示例 | 来源 | include 目录 |
|---|---|---|
| `"matmul/{operator}/op_kernel/*.h"` | ops-nn 仓库 | `${CMAKE_CURRENT_SOURCE_DIR}/../../../../` (指向 ops-nn 根) |
| `"matmul/common/op_host/op_tiling/*.h"` | ops-nn 仓库 | 同上 |
| `"common/inc/op_host/*.h"` | ops-nn 仓库 | 同上 + `common/inc/` |
| `"tiling/platform/platform_ascendc.h"` | CANN SDK | `${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/` |
| `"register/tilingdata_base.h"` | CANN SDK | 同上 |
| `"tiling/tiling_api.h"` | CANN SDK | 同上 |
| `"graph/utils/type_utils.h"` | CANN SDK | `${ASCEND_HOME_PATH}/aarch64-linux/include/` |
| `"log/log.h"` | CANN SDK | `${ASCEND_HOME_PATH}/aarch64-linux/asc/include/` |
| `"platform/soc_spec.h"` | CANN SDK | 同上 |
| `"kernel_operator.h"` | CANN SDK | 同上 |

**典型 include 目录配置**（以 910B 为例）:
```cmake
set(OPS_NN_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../../../)  # 指向 ops-nn 根目录
set(CANN_ROOT ${ASCEND_HOME_PATH}/aarch64-linux/)

target_include_directories(target PRIVATE
    ${OPS_NN_ROOT}                                          # matmul/..., common/...
    ${OPS_NN_ROOT}/common/inc/                               # op_host/tiling_base.h 等
    ${CANN_ROOT}/pkg_inc/                                    # tiling_api.h 等
    ${CANN_ROOT}/pkg_inc/op_common/op_host/                  # op_cache_tiling.h 等
    ${CANN_ROOT}/pkg_inc/op_common/                          # register/ 等
    ${CANN_ROOT}/pkg_inc/base/                               # 基础类型
    ${CANN_ROOT}/asc/include/                                # kernel_operator.h
    ${CANN_ROOT}/include/                                    # graph/...
)
```

**链接库**:
```cmake
target_link_libraries(target PRIVATE
    tiling_api       # matmul tiling API (TCubeTiling 等)
    c_sec            # memcpy_s 等安全函数
    register         # 算子注册相关
    platform         # PlatformAscendCManager
    unified_dlog     # 日志
    graph_base       # ge::DataType 等
    runtime          # 运行时
    dl m pthread rt  # 系统库
)
```

---

## 五、Tiling 离线独立调试

> 核心收益: 将 tiling 从 NPU 编译链（几分钟）剥离为纯 host C++ 可执行文件，**秒级编译 + 秒级运行 + 无需 NPU**。

### 5.1 环境搭建

在 `op_tiling/` 下创建三个文件:

**CMakeLists.txt**:
```cmake
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)

project(qbmmv3_tiling_runner LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ======================================================================================
# 源文件配置
# ======================================================================================
set(TILING_SOURCES
    quant_batch_matmul_v3_basic_tiling.cpp
    quant_batch_matmul_v3_tiling_base.cpp
    quant_batch_matmul_v3_tiling_cache.cpp
    quant_batch_matmul_v3_tiling.cpp
)

# C++ 主程序：手动构造 Context 并调用 tiling
set(MAIN_CPP
    main.cpp  # 你需要创建这个文件，见下方示例
)

# ======================================================================================
# 可执行文件（纯 C++，无 Python）
# ======================================================================================
add_executable(qbmmv3_tiling_runner 
    ${TILING_SOURCES}
    ${MAIN_CPP}
)

target_include_directories(qbmmv3_tiling_runner PRIVATE
    /mnt/workspace/gitCode/cann/ops-nn/
    /mnt/workspace/gitCode/cann/ops-nn/common/inc/
    /mnt/workspace/gitCode/cann/ops-nn/common/inc/op_host/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/op_host/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/base/
    /home/developer/Ascend/cann/aarch64-linux/include/
    /home/developer/Ascend/cann/aarch64-linux/asc/include/
)
set(CANN_ROOT /home/developer/Ascend/cann/aarch64-linux/)
target_link_directories(qbmmv3_tiling_runner PRIVATE
    ${CANN_ROOT}/lib64
)

# 链接 tiling 相关库
target_link_libraries(qbmmv3_tiling_runner PRIVATE
    # 1. 链接静态库（tiling_api 依赖后面的库）
    tiling_api

    # 2. 链接共享库（提供符号实现）
    c_sec           # 提供 memcpy_s 等安全函数
    register
    platform
    unified_dlog
    graph_base
    runtime         # 可能也需要

    # 3. 系统库放最后
    dl
    m
    pthread
    rt
)

# ======================================================================================
# NPU 编译选项配置
# ======================================================================================
target_compile_options(qbmmv3_tiling_runner PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)

# 如果是 ASC 语言，需要特殊处理链接（通常 tiling 代码是 host 侧，可能不需要特殊链接）
set_target_properties(qbmmv3_tiling_runner PROPERTIES
    ASC_SOURCE_PROPERTY "${TILING_SOURCES}"
)

target_compile_options(qbmmv3_tiling_runner PRIVATE
    -g              # 调试符号
    -O0             # 不优化（调试时必需）
)
```

**main.cpp**:
```cpp
#include <iostream>
#include "quant_batch_matmul_v3_basic_tiling.h"

int main(int argc, char** argv) {
    std::cout << "=== QBMMV3 Tiling Test ===" << std::endl;
    optiling::QuantBatchMatmulV3BasicTiling tiling;

    int64_t m = 1024, k = 1536, n = 768;  // 修改这里测试不同 shape
    using Ops::NN::PureOptiling::PureTensor;
    std::vector<PureTensor> inTensors;
    inTensors.push_back({{m, k}, ge::DT_INT8, false});   // x1
    inTensors.push_back({{k, n}, ge::DT_INT8, false});   // x2
    inTensors.push_back({{n}, ge::DT_UINT64, false});     // scale
    inTensors.push_back({{n}, ge::DT_FLOAT, false});      // offset
    inTensors.push_back({{n}, ge::DT_INT32, true});       // bias (optional)
    inTensors.push_back({{n}, ge::DT_UINT64, true});      // pertoken (optional)

    bool ret = tiling.DoTiling(inTensors);
    std::cout << "Result: " << (ret ? "SUCCESS" : "FAILED") << std::endl;
    if (ret) {
        auto& td = tiling.tilingData_.matmulTiling;
        std::cout << "baseM=" << td.baseM << " baseN=" << td.baseN
                  << " baseK=" << td.baseK << " usedCoreNum=" << td.usedCoreNum << std::endl;
    }
    return ret ? 0 : 1;
}
```

**test.sh**:
```bash
#!/bin/bash
mkdir build -p; cd build
cmake ..; make -j
./qbmmv3_tiling_runner
```

运行前需要先source环境变量（在gitcode空间中如 source /home/developer/Ascend/cann/set_env.sh）

### 5.2 调试技巧

**函数调用追踪** — 在每个成员函数第一行加:
```cpp
std::cout << "Function: " << __func__ << std::endl;
```

**TilingData 二进制转储**:
```cpp
template<typename T>
void printStructAsInt32(const T& obj) {
    static_assert(std::is_trivially_copyable_v<T>);
    constexpr size_t n = sizeof(T) / sizeof(int32_t);
    int32_t buffer[n];
    std::memcpy(buffer, &obj, sizeof(T));
    std::cout << "[";
    for (size_t i = 0; i < n; ++i) {
        std::cout << buffer[i];
        if (i + 1 != n) std::cout << ",";
    }
    std::cout << "]\n";
}
```

**GDB 调试**: 编译带 `-g -O0`，直接 `gdb ./build/{operator}_tiling_runner`。

### 5.3 典型流程

```
改 tiling → bash test.sh → 看调用链 → 检查结果 → 循环
                          ↓
                     结果不对 → GDB 断点 → 定位 → 修复
```

---

## 六、注意事项

### 6.1 CompileInfo 硬编码影响

| 字段 | 硬编码值 | 影响范围 |
|------|---------|---------|
| `supportL0c2Out` | `true` | 代表910b。控制是否走 L0C→Output 路径。影响 `CalcUbTiling`、`CalcUsedL1AndUBSize`、`NeedAtomiClean` 等多个分支 |
| `supportL12BtBf16` | `true` | 代表950。`SetQuantMode()` 中 `!supportL12BtBf16` 会走简化分支（仅判断 `isPerTensor`），设为 `true` 才走完整 quant mode 判断 |

### 6.2 属性传递机制

`qbmmAttr` 是 `QuantBatchMatmulV3TilingBase` 的成员变量，默认值为 `{0, false, false, 0}`（无转置）。`DoTiling(vector<PureTensor>)` 不接受属性参数，因此:

- **默认场景**（无转置）: 直接调用，`qbmmAttr` 默认值即可
- **非默认场景**（有转置/特殊 outDtype）: 需要在调用 `DoTiling` 之前手动设置 `qbmmAttr`:
```cpp
tiling.qbmmAttr = {1L, false, false, 0};  // outDtype=1, transA=false, transB=false
tiling.DoTiling(inTensors);
```

### 6.3 代码内联嵌入

某些依赖（如 `legacy_common_manager.cpp`、`MurmurHash`）在独立编译环境下无法通过链接获取，需要将实现代码直接嵌入到对应的 `.cpp` 文件中。典型嵌入:
- `LegacyCommonMgr` 类（dlopen 逻辑，约 200 行）→ 嵌入到 `*_basic_tiling.cpp`
- `MurmurHash` 函数（约 30 行）→ 嵌入到 `*_basic_tiling.cpp`
- `BatchmatmulCompileParas` / `BatchmatmulRunParas` / `CacheTilingData` 等结构体 → 来自 `op_host/op_cache_tiling.h`

### 6.4 include 路径变更

源码中的 include 路径基于 CANN 编译系统的目录布局。迁移时需统一修改:

```cpp
// 源码 include 路径（基于 CANN 编译系统）
#include "op_host/tiling_base.h"                   // → "tiling_base.h"
#include "common/op_host/op_tiling/tiling_cache.h" // → "matmul/common/op_host/op_tiling/tiling_cache.h"
#include "op_host/op_cache_tiling.h"               // → "op_host/op_cache_tiling.h" (common/inc 在 include path)
#include "../../op_kernel/xxx.h"                   // → "matmul/{operator}/op_kernel/xxx.h"
```

其他找不到的也同理，在ops-nn路径下寻找（如gitcode空间中的 `$OPS_NN_ROOT` /mnt/workspace/gitCode/cann/ops-nn/），或者在 CANN 安装目录寻找（如gitcode空间中的 `$ASCEND_HOME_PATH` /home/developer/Ascend/cann/）

### 6.5 删除无关目录

源码中可能包含多架构目录（如 `arch35/` 代表 950），迁移到 910B 时需删除这些目录相关的条件编译代码。

### 6.6 有tbe相关的tiling引用

tbe中有更改好的tiling选择，但这个依赖于tbe中一些历史代码。如果需要完全AscendC本地代码实现，可以按都走basic模板来走通，如在 CheckUseBasicTiling 这个函数中直接返回 true。然后删除所有tbe、GenTiling相关的使用

---

## 七、完整检查清单

### 7.1 改造前

- [ ] 确认源算子目录: `matmul/{operator}/op_host/op_tiling/` 存在
- [ ] 确认算子规格: 输入输出类型、属性、TilingKey 分支
- [ ] 确认目标平台: NPU 架构（910B = `dav-2201`）
- [ ] 确认类继承关系: 画出完整的 tiling 类层次图
- [ ] 确认 CompileInfo 各字段含义和正确硬编码值

### 7.2 改造中 — Tiling 侧

- [ ] 创建 `tiling_base.h`: PureTilingBaseClass + PureTensor + AiCoreParams
- [ ] 修改 `*_tiling_base.h`: 继承、构造函数、成员变量、签名
- [ ] 修改 `*_tiling_base.cpp`: 6 个核心函数（GetShapeAttrsInfo/AnalyzeInputs/AnalyzeAttrs/AnalyzeDtype/InitCompileInfo/SetPlatformInfoForTiling）
- [ ] 修改 `*_basic_tiling.h/cpp`: 简化构造、嵌入依赖代码
- [ ] 修改 `*_tiling.h/cpp`: 简化构造、改返回值、移除 context 调用
- [ ] 修改 `*_tiling_cache.h/cpp`: include 路径 + 命名空间
- [ ] 复制 `*_compile_info.h`: 无需修改
- [ ] 复制 `*_info_factory.h`: 无需修改
- [ ] 验证所有 `context_->` 引用已移除

### 7.3 改造中 — Host 侧

- [ ] 创建 `{operator}_custom.cpp`: 宏定义、核函数、调用入口、TORCH_LIBRARY
- [ ] 核函数模板参数与 kernel 头文件匹配
- [ ] PureTensor 构造与算子输入 index 匹配
- [ ] `<<<>>>` 调用参数正确

### 7.4 改造中 — 编译

- [ ] 根 CMakeLists.txt: `add_sources("--npu-arch=dav-2201")`
- [ ] include 路径覆盖所有依赖
- [ ] 链接库完整

### 7.5 改造后验证

- [ ] Tiling 独立调试通过: `cd op_tiling && bash test.sh`
- [ ] 全链路编译通过: `cmake .. && make`
- [ ] Python 加载验证: `import ascendc_ops`
- [ ] 功能验证: 输出 shape 正确
- [ ] 精度验证: 与原始算子对比

---

## 八、常见问题

### Q1: 编译报找不到头文件
```
fatal error: matmul/{operator}/op_kernel/xxx.h: No such file or directory
```
→ 检查 `target_include_directories` 是否包含 ops-nn 根目录。

### Q2: 链接报 undefined reference
```
undefined reference to `PlatformAscendCManager::GetInstance()'
```
→ 检查 `target_link_libraries` 是否包含 `platform`。

### Q3: tiling 结果与预期不符
→ 检查 `CompileInfo` 硬编码值，特别是 `supportL12BtBf16` 和 `supportL0c2Out`。

### Q4: `OP_LOGE_IF` 第二参数报错
→ 将 `ge::GRAPH_FAILED` 改为 `false`，将 `ge::GRAPH_SUCCESS` 改为 `true`。

### Q5: 编译报 `LegacyCommonMgr` 相关链接错误
→ 将 `common/src/legacy_common_manager.cpp` 中的实现代码嵌入到对应 cpp 文件中。

---

## 九、参考资源

- [torch.library 注册自定义算子直调样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/02_features/02_framework/00_pytorch/torch_library)
- [cann-samples MXFP4量化矩阵乘算子](https://gitcode.com/cann/cann-samples/tree/master/Samples/2_Performance/matmul_story/matmul_recipes/examples/quant_matmul_mxfp4)
- [Ascend C 算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha003/softwaredevguide/devg/AscendCop/AscendCop_910B_dev_1011.html)
- [torch.library 使用指南](https://pytorch.org/docs/stable/library.html)
