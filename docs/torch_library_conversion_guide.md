# Ascend C 算子从分离架构迁移到 torch.library 框架指南

> 本文档记录从 `matmul/quant_batch_matmul_v3` (op_host/op_tiling) 转换到 `examples/torch_library/quant_batch_matmul_v3` 的完整流程和规律，可作为后续算子转换的参考模板。

**目标**: 根据原始算子目录 `matmul/{operator}` 生成能通过 `<<<` 调用的 torch.library 算子目录 `examples/torch_library/{operator}`

---

## 一、总体规划

### 1.1 转换核心思路

```
原始 CANN 分离架构算子:
matmul/{operator}/
├── op_host/
│   ├── op_tiling/                    # Tiling 代码 (依赖 gert::TilingContext)
│   └── *_def.cpp                     # 算子定义
├── op_kernel/                        # 内核实现
│   ├── *.h/cpp
│   └── *_kernel_tiling_data.h
└── op_api/
    └── aclnn_*.cpp                   # 框架注册

                         ↓ 转换

torch.library 框架算子:
examples/torch_library/{operator}/
├── CMakeLists.txt                    # 编译配置
├── {operator}_custom.cpp             # torch.library 注册 + 核函数定义
│   ├── TORCH_LIBRARY 注册
│   ├── __global__ __aicore__ 核函数
│   └── ascendc_ops::{operator} 调用入口
└── op_tiling/                        # 精简的 Tiling 代码
    ├── tiling_base.h                 # [新建] PureTilingBaseClass 基类
    └── *_tiling*.h/cpp               # [修改] 移除 context 依赖，去掉一些CheckShape*、CheckDtype*的单纯校验
```

QuantBatchMatmulV3(qbmmv3)类泛化关系为：

QuantBatchMatmulV3BasicTiling -> QuantBatchMatmulV3Tiling -> QuantBatchMatmulV3TilingBase -> Ops::NN::Optiling::TilingBaseClass

↓

源头的 TilingBaseClass 就有 gert::TilingContext *context，所以要构造 PureTilingBaseClass 从源头取消依赖 context。并删除所有代码中与context_相关的内容

### 1.2 文件处理方式

| 源文件 (matmul/{op}/op_host/op_tiling/) | 目标文件 (examples/torch_library/{op}/op_tiling/) | 处理方式 |
|----------------------------------------|--------------------------------------------------|----------|
| `*_kernel_tiling_data.h` | 不复制 | **直接引用**（通过 `#include "matmul/..."`） |
| `op_kernel/*.h` | 不复制 | **直接引用** |
| `*_tiling_base.h/cpp` | `*_tiling_base.h/cpp` | **复制并修改**: 移除 context、改继承 |
| `*_basic_tiling.h/cpp` | `*_basic_tiling.h/cpp` | **复制并修改**: 简化构造 |
| `*_tiling.h/cpp` | `*_tiling.h/cpp` | **复制并修改**: 返回值改为 bool |
| `*_tiling_cache.h/cpp` | `*_tiling_cache.h/cpp` | **复制并修改**: 命名空间变更 |
| `*_compile_info.h` | `*_compile_info.h` | **直接复制**: 无需修改 |
| `platform_util.h/cpp` | `platform_util.h/cpp` | 去掉依赖 auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(); |
| 无 | `tiling_base.h` | **新建**: 定义 PureTilingBaseClass 基类 |
| 无 | `{operator}_custom.cpp` | **新建**: torch.library 包装层 |

### 1.3 目标目录结构

```
examples/fast_kernel_launch_example/csrc/{operator_name}/ascend910b/
├── CMakeLists.txt              # 编译配置
├── {operator}_custom.cpp       # torch.library 注册 + 核函数定义
├── op_tiling/                  # 精简的 Tiling 代码
│   ├── tiling_base.h           # 基类定义（新建）
│   ├── {operator}_tiling_base.h/cpp
│   ├── {operator}_basic_tiling.h/cpp
│   ├── {operator}_tiling.h/cpp
│   ├── {operator}_tiling_cache.h/cpp
│   └── {operator}_compile_info.h
└── build/                      # 编译输出目录
    └── libascendc_ops.so
```

---

## 二、逐文件改造详解

### 2.1 新建 `tiling_base.h` - PureTilingBaseClass 基类

**文件路径**: `op_tiling/tiling_base.h`

**核心改动**: 创建不依赖 `gert::TilingContext` 的纯 C++ 基类

**关键结构体**:

| 结构体 | 作用 | 替代对象 |
|--------|------|----------|
| `PureTensor` | 简化输入描述 | `gert::StorageShape` + `ge::DataType` |
| `AiCoreParams` | 平台参数 | 原 `Ops::NN::Optiling::AiCoreParams` |
| `CompileInfoCommon` | 编译信息通用结构 | 各算子自定义的 CompileInfo |

**命名空间变更**:
```cpp
// 原始
Ops::NN::Optiling::AiCoreParams

// 改造后
Ops::NN::PureOptiling::AiCoreParams
```

**PureTilingBaseClass 核心改动**:

| 项目 | 原始 (TilingBaseClass) | 改造后 (PureTilingBaseClass) |
|------|------------------------|------------------------------|
| 构造函数 | `TilingBaseClass(gert::TilingContext *context)` | `PureTilingBaseClass() = default` |
| `DoTiling` 入口 | 通过 context 获取数据 | 直接传入 `std::vector<PureTensor>` |
| 数据成员 | `gert::TilingContext *context_` | `std::vector<PureTensor> inTensors` |
| 命名空间 | `Ops::NN::Optiling` | `Ops::NN::PureOptiling` |

---

### 2.2 修改 `*_tiling_base.h` - Tiling 基类头文件

**关键修改点**:

#### 2.2.1 头文件引用变更
```cpp
// 原始
#include "op_host/tiling_base.h"

// 改造后
#include "tiling_base.h"                    // 改为本地路径
```

#### 2.2.2 继承关系修改
```cpp
// 原始 (matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_tiling_base.h:132-135)
class QuantBatchMatmulV3TilingBase : public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit QuantBatchMatmulV3TilingBase(gert::TilingContext *context, bool isTilingOut);
    ~QuantBatchMatmulV3TilingBase() override = default;

// 改造后 (examples/torch_library/...tiling_base.h:139-142)
class QuantBatchMatmulV3TilingBase : public Ops::NN::PureOptiling::PureTilingBaseClass {
public:
    QuantBatchMatmulV3TilingBase() = default;
    ~QuantBatchMatmulV3TilingBase() override = default;
```

#### 2.2.3 添加 QbmmAttr 属性结构体
```cpp
// 新增：用于传递算子属性（原来通过 context_->GetAttrs() 获取）
struct QbmmAttr {
    int64_t outDtype = 0L;
    bool transA = false;
    bool transB = false;
    uint64_t groupSize = 0;
};
```

#### 2.2.4 虚函数签名变更
```cpp
// 原始 - 返回 ge::graphStatus
virtual ge::graphStatus GetShapeAttrsInfo() override;
virtual bool AnalyzeInputs();
virtual bool AnalyzeDtype();
virtual bool AnalyzeAttrs();

// 改造后 - 返回 bool
virtual bool GetShapeAttrsInfo() override;
virtual bool AnalyzeInputs();
virtual bool AnalyzeDtype();
virtual bool AnalyzeAttrs();
```

#### 2.2.5 移除的方法
```cpp
// 以下方法在改造后被移除，因为不再需要 gert::TilingContext
virtual ge::graphStatus CheckContext();
virtual const gert::Shape GetX1Shape(const size_t index);
virtual const gert::Shape GetX2Shape(const size_t index);
virtual const gert::Shape &GetScaleShape(const size_t index);
virtual const gert::StorageShape *GetPertokenShape(const size_t index);
virtual const gert::StorageShape *GetBiasShape(const size_t index);
virtual bool CheckDtype() const;
virtual bool CheckShape(...);
```

#### 2.2.6 成员变量变更
```cpp
// 原始
QuantBatchMatmulInfo &inputParams_;  // 引用类型

// 改造后
QuantBatchMatmulInfo inputParams_;   // 值类型
std::vector<int64_t> outShape;       // 新增
QbmmAttr qbmmAttr;                   // 新增
```

---

### 2.3 修改 `*_tiling_base.cpp` - Tiling 基类实现

#### 2.3.1 `GetShapeAttrsInfo()` 函数修改

```cpp
// 原始 (返回 ge::graphStatus)
ge::graphStatus QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo()
{
    OP_LOGE_IF(!SetPlatformInfoForTiling(), ge::GRAPH_FAILED, ...);
    inputParams_.opName = context_->GetNodeName();
    OP_TILING_CHECK(CheckContext() != ge::GRAPH_SUCCESS, ...);  // 移除
    OP_TILING_CHECK(!AnalyzeAttrs() || ... , return ge::GRAPH_PARAM_INVALID);
    return ge::GRAPH_SUCCESS;
}

// 改造后 (返回 bool)
bool QuantBatchMatmulV3TilingBase::GetShapeAttrsInfo()
{
    OP_LOGE_IF(!SetPlatformInfoForTiling(), false, ...);
    // 移除: inputParams_.opName = context_->GetNodeName();
    // 移除: CheckContext() 调用
    OP_TILING_CHECK(!AnalyzeAttrs() || !AnalyzeDtype() || !AnalyzeInputs(),
                    ..., return false);
    return true;
}
```

#### 2.3.2 `AnalyzeInputs()` 函数修改

```cpp
// 原始 - 通过 context 获取输入
bool QuantBatchMatmulV3TilingBase::AnalyzeInputs()
{
    auto x1Shape = GetX1Shape(GetX1Idx());           // 虚函数，调用 context
    auto x2Shape = GetX2Shape(GetX2Idx());
    auto scaleShape = GetScaleShape(GetScaleIdx());
    auto pertokenShape = GetPertokenShape(GetPertokenIdx());
    inputParams_.isPertoken = pertokenShape != nullptr;
    auto biasShape = GetBiasShape(GetBiasIdx());
    inputParams_.hasBias = biasShape != nullptr;
    ...
}

// 改造后 - 通过 inTensors 数组获取
bool QuantBatchMatmulV3TilingBase::AnalyzeInputs()
{
    auto x1Shape = inTensors[GetX1Idx()].tShape;
    auto x2Shape = inTensors[GetX2Idx()].tShape;
    auto scaleShape = inTensors[GetScaleIdx()].tShape;
    auto pertokenShape = inTensors[GetPertokenIdx()].tShape;
    inputParams_.isPertoken = !inTensors[GetPertokenIdx()].tIsNull;
    auto biasShape = inTensors[GetBiasIdx()].tShape;
    inputParams_.hasBias = !inTensors[GetBiasIdx()].tIsNull;
    ...
}
```

### 2.4 删除无关目录

和910b无关的如arch35目录（代表950的代码）需要删除，其他tiling里相关

**关键变更对照表**:

| 原始代码 | 改造后代码 | 说明 |
|----------|-----------|------|
| `context_->GetInputShape(idx)->GetOriginShape()` | `inTensors[idx].tShape` | 获取输入形状 |
| `context_->GetOptionalInputShape(idx) == nullptr` | `inTensors[idx].tIsNull` | 检查可选输入 |
| `context_->GetInputDesc(idx)->GetDataType()` | `inTensors[idx].tDataType` | 获取数据类型 |
| `context_->GetAttrs()->GetAttrPointer<T>(idx)` | `qbmmAttr.xxx` | 获取属性值 |
| `shape.GetDim(i)` | `shape[i]` | vector 直接索引 |
| `shape.GetDimNum()` | `shape.size()` | 获取维度数 |
| `context_->GetPlatformInfo()` | `PlatformAscendCManager::GetInstance()` | 获取平台信息 |
| `context_->GetCompileInfo()` | `InitCompileInfo()` | 获取编译信息 |
| `context_->SetTilingKey(key)` | 函数返回值 `tilingKey` | 设置 TilingKey |
| `context_->SetBlockDim(dim)` | 函数返回值 `blockDim` | 设置 BlockDim |
| `context_->GetWorkspaceSizes()` | 函数返回值 `workspaceSize` | 获取 Workspace |
| `ge::graphStatus` | `bool` | 返回值类型 |
| `explicit(gert::TilingContext *ctx)` | `() = default` | 构造函数 ||
| `context_->GetOptionalInputDesc(idx)` | `inTensors[idx].tIsNull` | 检查可选输入 |

#### 2.3.3 `AnalyzeAttrs()` 函数修改

```cpp
// 原始 - 从 context 获取属性
bool QuantBatchMatmulV3TilingBase::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    auto dtypePtr = attrs->GetAttrPointer<int64_t>(0);
    auto transposeX1Ptr = attrs->GetAttrPointer<bool>(1);
    auto transposeX2Ptr = attrs->GetAttrPointer<bool>(2);
    inputParams_.outDtype = *dtypePtr;
    inputParams_.transA = transposeX1Ptr ? *transposeX1Ptr : false;
    ...
}

// 改造后 - 从 qbmmAttr 成员变量获取
bool QuantBatchMatmulV3TilingBase::AnalyzeAttrs()
{
    inputParams_.outDtype = qbmmAttr.outDtype;
    inputParams_.transA = qbmmAttr.transA;
    inputParams_.transB = qbmmAttr.transB;
    inputParams_.groupSize = qbmmAttr.groupSize;
    ...
}
```

#### 2.3.4 `AnalyzeDtype()` 函数修改

```cpp
// 原始
bool QuantBatchMatmulV3TilingBase::CheckDtype() const
{
    // 复杂的 dtype 校验逻辑，依赖 context_->GetInputDesc() 等
    ...
}

bool QuantBatchMatmulV3TilingBase::AnalyzeDtype()
{
    inputParams_.aDtype = context_->GetInputDesc(GetX1Idx())->GetDataType();
    ...
    OP_TILING_CHECK(!CheckDtype(), ...);
    return true;
}

// 改造后 - 简化为直接设置默认值或从 inTensors 获取，并去掉CheckDtype这些校验逻辑
bool QuantBatchMatmulV3TilingBase::AnalyzeDtype()
{
    // 从 inTensors 获取（如果 PureTensor 包含 tDataType）
    inputParams_.aDtype = inTensors[GetX1Idx()].tDataType;
    // 或者使用默认值（根据算子规格）
    SetFormat();
    return true;
}
```

#### 2.3.5 `InitCompileInfo()` 函数修改

```cpp
// 原始 - 通过 context 获取平台信息
void QuantBatchMatmulV3TilingBase::InitCompileInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    platformInfoPtr->GetPlatformRes("version", "Soc_version", compileInfo_.socVersionStr);
    platformInfoPtr->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_fix_pipe_l0c2out", platformRes);
    compileInfo_.supportL0c2Out = !platformRes.empty();
    ...
}

// 改造后 - 使用 PlatformAscendCManager 单例
void QuantBatchMatmulV3TilingBase::InitCompileInfo()
{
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
    // 硬编码平台能力（根据实际情况调整）
    compileInfo_.supportL0c2Out = true;
    compileInfo_.supportL12BtBf16 = true;
    compileInfo_.supportMmadS8S4 = true;
    compileInfoInit_ = true;
}
```

#### 2.3.6 `SetPlatformInfoForTiling()` 函数修改

```cpp
// 原始 - 从 context 获取 CompileInfo
bool QuantBatchMatmulV3TilingBase::SetPlatformInfoForTiling()
{
    if (!compileInfoInit_) {
        auto mmCompileInfo = reinterpret_cast<const QuantBatchMatmulV3CompileInfo*>(context_->GetCompileInfo());
        compileInfo_ = *mmCompileInfo;
    }
    ...
}

// 改造后 - 直接使用已初始化的 compileInfo_
bool QuantBatchMatmulV3TilingBase::SetPlatformInfoForTiling()
{
    OP_LOGE_IF(compileInfo_.aicNum <= 0, false, inputParams_.opName, "coreNum <= 0");
    auto ascendcPlatform = *platform_ascendc::PlatformAscendCManager::GetInstance();
    aicoreParams_.aicNum = compileInfo_.aicNum;
    ...
}
```

---

### 2.4 修改 `*_basic_tiling.h/cpp` - 具体 Tiling 实现

#### 2.4.1 头文件引用修改
```cpp
// 原始
#include "common/op_host/op_tiling/tiling_type.h"  // 某些算子可能有

// 改造后
#include "matmul/common/op_host/op_tiling/tiling_type.h"  // 改为从 ops-nn 根目录引用
```

#### 2.4.2 构造函数修改
```cpp
// 原始 (matmul/quant_batch_matmul_v3/op_host/op_tiling/quant_batch_matmul_v3_basic_tiling.h:50-57)
class QuantBatchMatmulV3BasicTiling : public QuantBatchMatmulV3Tiling {
public:
    explicit QuantBatchMatmulV3BasicTiling(gert::TilingContext *contextIn)
     : QuantBatchMatmulV3Tiling(contextIn), context(contextIn) { }
    QuantBatchMatmulV3BasicTiling(gert::TilingContext *contextIn, QuantBatchMatmulV3TilingData *out)
     : QuantBatchMatmulV3Tiling(contextIn, out), context(contextIn) { }

// 改造后 (examples/torch_library/...basic_tiling.h:50-53)
class QuantBatchMatmulV3BasicTiling : public QuantBatchMatmulV3Tiling {
public:
    QuantBatchMatmulV3BasicTiling() = default;
    ~QuantBatchMatmulV3BasicTiling() override = default;
```

#### 2.4.3 移除 context 成员
```cpp
// 原始
private:
    gert::TilingContext *context;

// 改造后 - 完全移除
```

#### 2.4.4 虚函数签名变更
```cpp
// 原始 - 返回 ge::graphStatus
ge::graphStatus GetShapeAttrsInfo() override;
ge::graphStatus DoOpTiling() override;
ge::graphStatus DoLibApiTiling() override;
ge::graphStatus CalcUbTiling() override;

// 改造后 - 返回 bool
bool GetShapeAttrsInfo() override;
bool DoOpTiling() override;
bool DoLibApiTiling() override;
bool CalcUbTiling() override;
```

---

### 2.5 修改 `*_tiling.h/cpp` - Tiling 主类

#### 2.5.1 构造函数修改
```cpp
// 原始 (quant_batch_matmul_v3_tiling.h:29-30)
explicit QuantBatchMatmulV3Tiling(gert::TilingContext *context);
QuantBatchMatmulV3Tiling(gert::TilingContext *context, QuantBatchMatmulV3TilingData *out);

// 改造后 (examples/...tiling.h:39)
QuantBatchMatmulV3Tiling();
```

#### 2.5.2 移除的方法
```cpp
// 移除以下方法（依赖 context）
void Reset(gert::TilingContext *context) override;
void Reset();
ge::graphStatus PostTiling() override;
bool CheckDtype() const override;
bool CheckShape(...) override;
bool CheckShapeInBoundary(...) const;
bool CheckDimValue(...) const;
```

#### 2.5.3 返回值类型变更
```cpp
// 原始 - 返回 ge::graphStatus
ge::graphStatus GetPlatformInfo() override;
ge::graphStatus GetShapeAttrsInfo() override;
ge::graphStatus DoOpTiling() override;
ge::graphStatus DoLibApiTiling() override;
ge::graphStatus GetWorkspaceSize() override;
ge::graphStatus InitTilingData(...);
ge::graphStatus CalcUbTiling() override;
ge::graphStatus CalcPertokenOptUbTiling();

// 改造后 - 返回 bool
bool GetPlatformInfo() override;
bool GetShapeAttrsInfo() override;
bool DoOpTiling() override;
bool DoLibApiTiling() override;
bool GetWorkspaceSize() override;
bool InitTilingData(...);
bool CalcUbTiling() override;
bool CalcPertokenOptUbTiling();
```

#### 2.5.4 tilingData_ 成员变更
```cpp
// 原始 - 两个成员，一个是值，一个是引用
QuantBatchMatmulV3TilingData tilingDataSelf_{};
QuantBatchMatmulV3TilingData &tilingData_;

// 改造后 - 只有一个值类型成员
QuantBatchMatmulV3TilingData tilingData_{};
```

#### 2.5.5 构造函数实现修改
```cpp
// 原始 (quant_batch_matmul_v3_tiling.cpp:106-108)
QuantBatchMatmulV3Tiling::QuantBatchMatmulV3Tiling(gert::TilingContext *context)
    : QuantBatchMatmulV3TilingBase(context, false), tilingData_(tilingDataSelf_) { Reset(); }

// 改造后 (examples/...tiling.cpp:101-105)
QuantBatchMatmulV3Tiling::QuantBatchMatmulV3Tiling()
{
    InitCompileInfo();
}
```

---

### 2.6 新建 `{operator}_custom.cpp` - torch.library 包装层

**文件路径**: `{operator}_custom.cpp`

**核心组件**:

| 组件 | 作用 | 关键点 |
|------|------|--------|
| 头文件引用 | 引用原始 op_kernel 和本地 op_tiling | 通过 `#include "matmul/..."` 引用原始内核 |
| 宏定义 | 定义数据类型、格式、转置等编译时常量 | 需与算子规格匹配 |
| `__global__ __aicore__` 核函数 | 运行在 AI Core 上的内核 | 传入 tilingData |
| `ascendc_ops::{operator}()` | Python 调用入口 | 构造 PureTensor 数组 + 执行 Tiling |
| `TORCH_LIBRARY` 注册 | 注册到 PyTorch | 使用 torch.library 框架 |

#### 2.6.1 头文件引用
```cpp
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernel_operator.h"

// 引用原始算子内核（从 ops-nn 根目录引用）
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_cube_basic.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_kernel_tiling_data.h"

// 引用本地 tiling
#include "op_tiling/quant_batch_matmul_v3_basic_tiling.h"
```

#### 2.6.2 核函数定义
```cpp
__global__ __aicore__ void qbmmv3_basic(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR y,
    QuantBatchMatmulV3TilingData tilingData)
{
    AscendC::QuantBatchMatmulV3BaseKernel<...> op;
    AscendC::TPipe tPipe;
    GM_ADDR workSpace;
    op.Init(x1, x2, scale, bias, y, workSpace, &tilingData, &tPipe);
    op.Process();
}
```

#### 2.6.3 调用入口
```cpp
namespace ascendc_ops {
at::Tensor ascendc_qbmmv3(const at::Tensor& x1, const at::Tensor& x2, 
                           const at::Tensor& bias, const at::Tensor& scale_uint64)
{
    // 1. 初始化 Tiling 对象
    optiling::QuantBatchMatmulV3BasicTiling quantBatchMatmulV3Tiling;
    
    // 2. 获取 NPU Stream
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    
    // 3. 获取 Shape 并构造 PureTensor 数组
    using Ops::NN::PureOptiling::PureTensor;
    std::vector<PureTensor> inTensors;
    inTensors.push_back({{m, k}, ge::DT_INT8, false});      // X1_INDEX = 0
    inTensors.push_back({{k, n}, ge::DT_INT8, false});      // X2_INDEX = 1
    inTensors.push_back({{n}, ge::DT_UINT64, false});       // SCALE_INDEX = 2
    inTensors.push_back({{n}, ge::DT_FLOAT, false});        // OFFSET_INDEX = 3
    inTensors.push_back({{n}, ge::DT_INT32, true});         // BIAS_INDEX = 4 (optional)
    inTensors.push_back({{n}, ge::DT_UINT64, true});        // PERTOKEN_INDEX = 5 (optional)
    
    // 4. 执行 Tiling
    quantBatchMatmulV3Tiling.DoTiling(inTensors);
    
    // 5. 准备输出 Tensor
    at::Tensor y = at::empty({m, n}, ...);
    
    // 6. 调用核函数
    uint32_t numBlocks = quantBatchMatmulV3Tiling.tilingData_.matmulTiling.usedCoreNum;
    qbmmv3_basic<<<numBlocks, nullptr, aclStream>>>(...);
    
    return y;
}
} // namespace ascendc_ops
```

#### 2.6.4 torch.library 注册（替代 PYBIND11_MODULE）
```cpp
// 原始 - 使用 PYBIND11_MODULE
PYBIND11_MODULE(ascendc_ops, m) {
    m.def("ascendc_qbmmv3", &ascendc_ops::ascendc_qbmmv3, "Quantized Batch MatMul V3");
}

// 改造后 - 使用 TORCH_LIBRARY
TORCH_LIBRARY(ascendc_ops, m) {
    m.def("ascendc_qbmmv3(Tensor x1, Tensor x2, Tensor bias, Tensor scale_uint64) -> Tensor");
}

TORCH_LIBRARY_IMPL(ascendc_ops, PrivateUse1, m) {
    m.impl("ascendc_qbmmv3", TORCH_FN(ascendc_ops::ascendc_qbmmv3));
}
```

---

### 2.7 CMakeLists.txt 配置

**关键配置点**:

```cmake
cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(kernel_samples LANGUAGES ASC CXX)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# ================== 1. 查找 PyTorch/torch_npu ==================
# 获取 PyTorch cmake 路径
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

# 获取 torch_npu 路径
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)
set(TORCH_NPU_LIBRARIES ${TORCH_NPU_PATH}/lib)

# ================== 2. 设置 ASC 语言属性（关键！） ==================
set_source_files_properties(
    op_tiling/*.cpp
    qbmmv3_custom.cpp
    PROPERTIES LANGUAGE ASC  # 使用 ASC 编译器编译
)

# ================== 3. 创建共享库 ==================
add_library(ascendc_ops SHARED
    op_tiling/*.cpp
    qbmmv3_custom.cpp
)

# ================== 4. 包含路径 ==================
target_include_directories(ascendc_ops PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../           # 指向 ops-nn 根目录（关键！）
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../common/inc/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/op_host/ # ${ASCEND_HOME_PATH} 等价于 /home/developer/Ascend/cann/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/base/
    /home/developer/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/3rd/ops_legacy/op_tiling/
)

# ================== 5. 链接库 ==================
target_link_libraries(ascendc_ops PRIVATE
    torch_npu
    Python3::Python
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

# ================== 6. NPU 架构配置 ==================
target_compile_options(ascendc_ops PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>   # 910B
    # $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510> # 950
)
```

**NPU 架构对应表**:

| 硬件 | `--npu-arch` 值 |
|------|-----------------|
| Atlas A2 训练/推理 (910B) | `dav-2201` |
| Atlas A5 训练/推理 (950) | `dav-3510` |

---

### 2.8 Tiling 离线独立调试（秒级编译运行）

> **核心收益**: 将 tiling 从完整的 NPU 编译链（几分钟）中剥离出来，做成纯 host C++ 可执行文件，**秒级编译 + 秒级运行 + 无需 NPU 设备**，极大加速 tiling 逻辑的开发和调试周期。

#### 2.8.1 为什么需要独立调试

| 场景 | 传统方式（NPU 全链路） | 独立 Tiling 调试 |
|------|----------------------|------------------|
| 改一行 tiling 代码 | 编译整个 so (3-10分钟) + 需要 NPU | 秒级编译，秒级运行 |
| 验证一个新 shape | 改 Python → 编译 → 部署 → 运行 | 改 main.cpp 一行 → make → 运行 |
| 排查 tiling 分支逻辑 | 无法断点，只能 printf | GDB 单步调试 |
| 对比不同 shape 的 tiling 结果 | 逐个部署测试 | 循环批量测试 |
| CI/CD 集成 | 需要 NPU 环境 | 纯 host，任何 x86/aarch64 机器 |

#### 2.8.2 目录结构

在算子目录下创建 `op_tiling/` 子目录，放入以下文件：

```
examples/fast_kernel_launch_example/csrc/{operator}/ascend910b/op_tiling/
├── CMakeLists.txt                          # 独立 CMake（不依赖 torch/torch_npu）
├── main.cpp                                # 测试入口，构造 PureTensor 调用 DoTiling
├── test.sh                                 # 一键编译运行: mkdir build && cmake .. && make && ./runner
├── tiling_base.h                           # PureTilingBaseClass（同正式版）
├── {operator}_tiling_base.h/cpp            # tiling 基类（同正式版）
├── {operator}_basic_tiling.h/cpp           # basic tiling（同正式版）
├── {operator}_tiling.h/cpp                 # tiling 主类（同正式版）
├── {operator}_tiling_cache.h/cpp           # 缓存（同正式版）
└── {operator}_compile_info.h               # 编译信息（同正式版）
```

#### 2.8.3 CMakeLists.txt 配置要点

与正式编译的关键差异：

```cmake
# 1. 不需要 find_package(Torch) / torch_npu
find_package(ASC REQUIRED)
project(qbmmv3_tiling_runner LANGUAGES ASC CXX)   # 可执行文件，非 so

# 2. 纯 C++ 可执行文件
add_executable(qbmmv3_tiling_runner ${TILING_SOURCES} main.cpp)

# 3. 只需链接 tiling 相关的 host 库，不需要 kernel 库
target_link_libraries(qbmmv3_tiling_runner PRIVATE
    tiling_api          # matmul tiling API
    c_sec               # memcpy_s 等安全函数
    register platform unified_dlog
    graph_base runtime
    dl m pthread rt
)

# 4. 调试选项（关键！）
target_compile_options(qbmmv3_tiling_runner PRIVATE -g -O0)
```

#### 2.8.4 main.cpp 测试入口模板

```cpp
#include <iostream>
#include "{operator}_basic_tiling.h"

using namespace std;

int main(int argc, char** argv) {
    cout << "=== {Operator} Tiling Test ===" << endl;
    optiling::{Operator}BasicTiling tiling;

    // 构造输入（修改 m/k/n 即可测试不同 shape）
    int64_t m = 1024, k = 1536, n = 768;
    using Ops::NN::PureOptiling::PureTensor;
    std::vector<PureTensor> inTensors;
    inTensors.push_back({{m, k}, ge::DT_INT8, false});      // x1
    inTensors.push_back({{k, n}, ge::DT_INT8, false});      // x2
    inTensors.push_back({{n}, ge::DT_UINT64, false});       // scale
    inTensors.push_back({{n}, ge::DT_FLOAT, false});        // offset
    inTensors.push_back({{n}, ge::DT_INT32, true});         // bias (optional)
    inTensors.push_back({{n}, ge::DT_UINT64, true});        // pertoken (optional)

    bool ret = tiling.DoTiling(inTensors);
    cout << "Tiling result: " << (ret ? "SUCCESS" : "FAILED") << endl;

    // 打印关键 tiling 参数
    auto& td = tiling.tilingData_.matmulTiling;
    cout << "baseM=" << td.baseM << " baseN=" << td.baseN
         << " baseK=" << td.baseK << " usedCoreNum=" << td.usedCoreNum << endl;
    return 0;
}
```

#### 2.8.5 五个关键调试技巧

**技巧 1：函数调用追踪 — 在每个函数入口加 `std::cout`**

在 tiling 代码中每个成员函数的第一行加上：
```cpp
std::cout << "Function: " << __func__ << std::endl;
```

效果：运行后能看到完整的 tiling 调用链路，快速定位走到了哪个分支：
```
Function: QuantBatchMatmulV3Tiling        ← 构造
Function: InitCompileInfo                 ← 初始化平台信息
Function: GetShapeAttrsInfo               ← 解析输入
Basic Function: DoOpTiling               ← 核心 tiling 入口
Basic Function: CheckUseBasicTiling      ← 分支判断
Basic Function: DoBasicTiling            ← 走了 basic tiling 分支
Basic Function: CalcL0Tiling             ← L0 切分
Basic Function: CalcL1Tiling             ← L1 切分
```

**技巧 2：TilingData 二进制转储 — `printStructAsInt32`**

将整个 tilingData 结构体以 int32 数组形式打印，方便与 kernel 侧对比：
```cpp
template<typename T>
void printStructAsInt32(const T& obj) {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(sizeof(T) % sizeof(int32_t) == 0);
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

// 使用
printStructAsInt32(tiling.tilingData_);
```

**技巧 3：GDB 单步调试**

编译带 `-g -O0`，直接 GDB 调试 tiling 逻辑：
```bash
gdb ./build/qbmmv3_tiling_runner
# 设置断点
(gdb) break QuantBatchMatmulV3BasicTiling::DoBasicTiling
(gdb) break QuantBatchMatmulV3BasicTiling::SetBase
# 运行
(gdb) run
# 查看变量
(gdb) print inputParams_.mSize
(gdb) print basicTiling_.baseM
```

**技巧 4：批量 Shape 测试**

在 main.cpp 中批量测试多个 shape，快速覆盖回归：
```cpp
struct TestCase { int64_t m, k, n; const char* desc; };
std::vector<TestCase> cases = {
    {1024, 1536, 768,  "标准 decode"},
    {1,    1536, 768,  "极小 M"},
    {4096, 4096, 4096, "大 shape"},
    {16,   16384, 4096,"长 K"},
};
for (auto& tc : cases) {
    cout << "\n--- " << tc.desc << " M=" << tc.m << " K=" << tc.k << " N=" << tc.n << " ---" << endl;
    // 构造 inTensors, 调用 DoTiling...
}
```

**技巧 5：一键编译运行 — test.sh**

```bash
#!/bin/bash
mkdir build -p; cd build
cmake ..; make -j
./qbmmv3_tiling_runner
```

#### 2.8.6 典型调试流程

```
改 tiling 代码 → bash test.sh → 看函数调用链 → 检查 tiling 结果 → 循环
                     ↓
               结果不对？
                     ↓
          GDB 断点单步 → 定位问题 → 修复 → bash test.sh
```

**对比传统方式**：
```
改 tiling 代码 → 编译 so (5min) → 部署到 NPU → Python 调用 → 看日志 → 发现问题 → 循环
```

#### 2.8.7 注意事项

1. **代码复用**: `op_tiling/` 下的源文件是正式版的拷贝或软链，调试通过的修改可直接同步回正式版
2. **不含 kernel**: 此方式只验证 tiling 逻辑的正确性，kernel 侧仍需 NPU 端到端验证
3. **平台信息**: `PlatformAscendCManager::GetInstance()` 仍需 CANN 环境来获取硬件参数，但不需要实际 NPU 设备
4. **TilingData 对齐**: `printStructAsInt32` 要求结构体是 trivially copyable 且大小是 4 字节的倍数，含 `std::string` 等成员的结构体不适用

---

### 2.9 编译和测试

```bash
# 编译
mkdir -p build && cd build
cmake .. && make -j 15

# 测试
cd ..
python3 -c "
import torch
import torch_npu
import sys; sys.path.append('./build')
import ascendc_ops

x1 = torch.randint(-10, 10, [1024, 1536], dtype=torch.int8).npu()
x2 = torch.randint(-10, 10, [1536, 768], dtype=torch.int8).npu()
bias = torch.randint(-10, 10, [768], dtype=torch.int32).npu()
scale = torch.randint(-10, 10, [768], dtype=torch.uint64).npu()
y = ascendc_ops.ascendc_qbmmv3(x1, x2, bias, scale)
print('Output shape:', y.shape)
"
```

---

## 三、完整改造检查清单

### 3.1 改造前检查（5 项）

- [ ] **确认原始算子目录结构**：`matmul/{operator}/op_host/op_tiling/` 存在
- [ ] **确认算子规格**：了解算子的输入输出类型、属性、TilingKey 分支
- [ ] **确认目标平台**：确定 NPU 架构（910B/950/其他）
- [ ] **确认依赖关系**：检查算子是否依赖其他算子或特殊库
- [ ] **备份原始代码**：确保有原始代码的备份

### 3.2 改造中检查（15 项）

#### Tiling 侧改造检查

- [ ] **创建 `tiling_base.h`**：定义 `PureTilingBaseClass` 基类
- [ ] **修改 `*_tiling_base.h`**：
  - [ ] 修改继承关系：`TilingBaseClass` → `PureTilingBaseClass`
  - [ ] 修改构造函数：移除 `gert::TilingContext *context` 参数
  - [ ] 添加 `QbmmAttr` 结构体（如果需要传递属性）
  - [ ] 修改虚函数签名：`ge::graphStatus` → `bool`
  - [ ] 移除 context 相关的方法
  - [ ] 修改成员变量：`inputParams_` 从引用改为值类型
- [ ] **修改 `*_tiling_base.cpp`**：
  - [ ] 修改 `GetShapeAttrsInfo()` 函数：移除 context 调用
  - [ ] 修改 `AnalyzeInputs()` 函数：使用 `inTensors[idx].tShape`
  - [ ] 修改 `AnalyzeAttrs()` 函数：使用 `qbmmAttr.xxx`
  - [ ] 修改 `AnalyzeDtype()` 函数：使用默认值或从 inTensors 获取
  - [ ] 修改 `InitCompileInfo()` 函数：使用 `PlatformAscendCManager::GetInstance()`
  - [ ] 修改 `SetPlatformInfoForTiling()` 函数：移除 context 调用
- [ ] **修改 `*_basic_tiling.h`**：
  - [ ] 简化构造函数：`() = default`
  - [ ] 移除 `gert::TilingContext *context` 成员
  - [ ] 修改虚函数签名：`ge::graphStatus` → `bool`
- [ ] **修改 `*_tiling.h`**：
  - [ ] 简化构造函数：`() = default`
  - [ ] 修改虚函数签名：`ge::graphStatus` → `bool`
  - [ ] 移除 context 相关的方法
- [ ] **修改 `*_tiling.cpp`**：
  - [ ] 修改构造函数实现
  - [ ] 修改虚函数实现：返回 `bool`
  - [ ] 移除 context 相关调用
- [ ] **修改 `*_tiling_cache.h/cpp`**：
  - [ ] 修改命名空间（如果需要）

#### Host 侧改造检查

- [ ] **创建 `{operator}_custom.cpp`**：
  - [ ] 添加头文件引用（引用原始 op_kernel 和本地 op_tiling）
  - [ ] 定义宏（数据类型、格式、转置等）
  - [ ] 定义 `__global__ __aicore__` 核函数
  - [ ] 实现调用入口 `ascendc_ops::{operator}()`
  - [ ] 使用 `TORCH_LIBRARY` 注册（替代 `PYBIND11_MODULE`）

#### 编译配置检查

- [ ] **创建 `CMakeLists.txt`**：
  - [ ] 配置 PyTorch/torch_npu 依赖
  - [ ] 设置 ASC 语言属性
  - [ ] 创建共享库 `ascendc_ops`
  - [ ] 配置包含路径（指向 ops-nn 根目录）
  - [ ] 链接必要的库
  - [ ] 配置 NPU 架构

### 3.3 改造后验证（8 项）

- [ ] **编译验证**：`cmake .. && make -j 15` 成功
- [ ] **加载验证**：`python3 -c "import ascendc_ops"` 成功
- [ ] **功能验证**：运行测试脚本，输出 shape 正确
- [ ] **精度验证**：与原始算子对比，精度误差在允许范围内
- [ ] **性能验证**：性能不低于原始算子
- [ ] **内存验证**：无内存泄漏
- [ ] **边界测试**：测试各种边界条件（空输入、大 shape 等）
- [ ] **文档更新**：更新 README.md 和相关文档

---

## 四、常见问题与解决方案

### 4.1 编译错误

#### 问题 1：找不到头文件
```
fatal error: matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3.h: No such file or directory
```

**解决方案**：
- 检查 `CMakeLists.txt` 中的包含路径是否正确
- 确保 `target_include_directories` 包含 `${CMAKE_CURRENT_SOURCE_DIR}/../../../`

#### 问题 2：链接错误
```
undefined reference to `PlatformAscendCManager::GetInstance()'
```

**解决方案**：
- 检查 `target_link_libraries` 是否包含 `platform`
- 确保链接了 `tiling_api`、`register`、`platform`、`unified_dlog` 等库


#### 问题 3：精度异常
```
shape（如 [1024, 1024]）输出不正确
```

**解决方案**：
- 检查 TilingData 中的核数计算是否正确
- 检查 Workspace 大小是否足够
- 检查是否使用了正确的 TilingKey 分支

---

## 五、参考资源

### 5.1 官方文档

- [Ascend C 算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/800alpha003/softwaredevguide/devg/AscendCop/AscendCop_910B_dev_1011.html)
- [torch.library 使用指南](https://pytorch.org/docs/stable/library.html)
- [torch.library注册自定义算子直调样例](https://gitcode.com/cann/asc-devkit/tree/master/examples/01_simd_cpp_api/02_features/02_framework/00_pytorch/torch_library)

---

## 六、总结

### 关键改动点

1. **新增 `tiling_base.h`**：创建不依赖 GE 的纯 C++ 基类
2. **修改继承关系**：`TilingBaseClass` → `PureTilingBaseClass`
3. **修改 API 调用**：`context_->` → `inTensors[idx].tShape` / `qbmmAttr.xxx`
4. **修改返回值**：`ge::graphStatus` → `bool`
5. **新增 `QbmmAttr`**：用于传递算子属性
6. **修改注册方式**：`built-in` → `TORCH_LIBRARY`

### 改造收益

1. **去除 GE 依赖**：可在非 GE 环境下直接调用
2. **简化调用链路**：直接 `<<<` 调用，无需 aclnn API
3. **秒级 Tiling 调试**：Tiling 独立编译运行（见 [2.8 节](#28-tiling-离线独立调试秒级编译运行)），从分钟级缩短到秒级
4. **保持兼容性**：不破坏原始算子的功能
