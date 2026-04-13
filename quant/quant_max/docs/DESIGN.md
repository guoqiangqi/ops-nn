# QuantMax 设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始版本 | 2026-04-02 | CANNBot |
| v1.1 | 架构变更：5种调用方式、op_graph模块、AtomicCas跨核同步、双缓冲流水线 | 2026-04-02 | CANNBot |

---

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | QuantMax |
| 算子类别 | 融合算子（Elementwise Cast + Reduction Max） |
| 支持数据类型 | 输入 x: fp32 / fp16 / bf16；输出 y: HIFLOAT8 / FP8_E5M2 / FP8_E4M3；输出 amax: 与 x 同类型 |
| **目标芯片** | Ascend950DT / Ascend950PR |
| **目标架构** | arch35 |

### 1.2 算子功能

QuantMax 是一个融合算子，将 FP8 量化和绝对值最大值（amax）计算合并为一次计算，减少对 Global Memory 的访问次数。用于大模型推理场景中对激活值进行 FP8 量化，同时记录 amax 用于动态量化的 scale 更新。

### 1.3 数学公式

$$y = \text{Cast}(x \times scale, \text{dst\_type}, \text{round\_mode})$$

$$amax = \max(|x|)$$

其中：
- $x$ 为输入张量（1-8维，fp32/fp16/bf16）
- $scale$ 为量化缩放因子（fp32 标量）
- $\text{dst\_type}$ 指定输出量化类型（HIFLOAT8 / FP8_E5M2 / FP8_E4M3）
- $\text{round\_mode}$ 指定 FP32 到 FP8 的舍入模式
- $amax$ 为输入张量所有元素绝对值的最大值（per-tensor 标量）

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：对外暴露算子调用接口，处理输入校验、类型转换、内存管理 | `aclnn_quant_max.h`, `aclnn_quant_max.cpp`, `quant_max.h`, `quant_max.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `quant_max_def.cpp`, `quant_max_infershape.cpp`, `arch35/quant_max_tiling.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 计算逻辑 | `quant_max_arch35.cpp`, `arch35/quant_max.h`, `arch35/quant_max_tiling_data.h`, `arch35/quant_max_tiling_key.h` |
| **op_graph** | 图模式适配：GE 图模式算子原型注册（静态/动态 shape） | `quant_max_proto.h` |

**模块依赖**：

```
op_api (ACLNN接口层)
├── aclnnQuantMaxGetWorkspaceSize() ──> op_host (Tiling)
└── aclnnQuantMax() ──> op_kernel (Kernel执行)
```

> 注意：本算子仅提供 arch35 实现，不提供 arch32 实现。op_graph 模块提供 GE 图模式适配（静态/动态 shape）。

### 2.2 开发视图

```
quant_max/
├── CMakeLists.txt                  # 构建配置
├── README.md                       # 算子说明
├── build.sh                        # 构建脚本
├── examples/                       # 调用示例
│   └── test_aclnn_quant_max.cpp
├── op_host/                        # Host侧实现
│   ├── quant_max_def.cpp           # 算子原型注册
│   ├── quant_max_infershape.cpp    # Shape推导
│   ├── CMakeLists.txt
│   └── arch35/                     # Ascend950 (DAV_3510)
│       └── quant_max_tiling.cpp    # Tiling实现
├── op_kernel/                      # Kernel侧实现
│   ├── CMakeLists.txt
│   ├── quant_max_arch35.cpp        # Kernel入口（arch35）
│   └── arch35/                     # Ascend950 实现
│       ├── quant_max.h             # Kernel类定义
│       ├── quant_max_tiling_data.h # TilingData结构体
│       └── quant_max_tiling_key.h  # TilingKey定义
├── op_api/                         # ACLNN接口
│   ├── aclnn_quant_max.h           # L2 API头文件
│   ├── aclnn_quant_max.cpp         # L2 API实现
│   ├── quant_max.h                 # L0 API头文件
│   └── quant_max.cpp               # L0 API实现
├── op_graph/                       # 图模式适配
│   └── quant_max_proto.h           # GE图模式算子原型注册
└── tests/                          # 测试代码
    ├── ut/                         # 单元测试
    │   ├── common/
    │   ├── op_host/
    │   └── op_api/
    └── st/                         # 系统测试
```

### 2.3 运行视图

**数据流**：

```
GM (Global Memory)
  │
  │ DataCopyPad (GM → UB): x 数据、scale 值
  ▼
UB (Unified Buffer)
  │
  │ 计算路径A (量化):
  │   [fp16/bf16→fp32 Cast] → Muls(scale) → Cast(→FP8, round_mode) → y
  │ 计算路径B (amax):
  │   Abs → ReduceMax → 局部amax
  ▼
UB (Unified Buffer)
  │
  │ DataCopyPad (UB → GM): y 数据
  │ DataCopyPad (UB → GM): 局部amax → workspace
  ▼
GM (Global Memory)
  │
  │ 跨核合并: AtomicCas 票据计数器 → 最后一个完成的核遍历 workspace → 全局amax → GM(amax)
  ▼
GM (最终输出)
```

**执行流程**：

```
aclnnQuantMaxGetWorkspaceSize()
     │
     ├──> op_host/quant_max_def.cpp: 获取算子定义
     ├──> op_host/arch35/quant_max_tiling.cpp: 计算 Tiling 参数 → 生成 TilingData
     │    └── workspace = (coreNum + 1) * 4B (跨核amax合并用，每核1个float + 1个uint32_t票据计数器)
     │
     ▼
aclnnQuantMax()
     │
     ├──> 加载 Kernel 二进制
     ├──> 传递 TilingData 到 Device
     │
     ▼
NPU Device 执行 (每个 AI Core)
     ├──> Phase1: 读取 TilingData
     │    ├── 读取 scale 值到标量寄存器
     │    └── 初始化局部amax = 0
     ├──> Phase2: 分 tile 循环处理
     │    ├── CopyIn: GM(x[slice]) → UB
     │    ├── Compute:
     │    │   ├── [可选] Cast fp16/bf16 → fp32
     │    │   ├── Abs(x) → ReduceMax → 更新局部amax
     │    │   ├── Muls(x, scale)
     │    │   ├── Cast(fp32 → FP8, round_mode)
     │    │   └── [可选] 还原输出dtype
     │    └── CopyOut: UB(y[slice]) → GM
     ├──> Phase3: 局部amax → workspace
     │    └── DataCopyPad: UB(localAmax) → GM(workspace[blockIdx * 4B])
     │    └── AtomicCas: 票据计数器原子递增（workspace[(coreNum) * 4B]）
     └──> Phase4: 最后一个完成的核合并全局amax
          ├── AtomicCas 返回值 == coreNum - 1 时，当前核为最后完成的核
          ├── 遍历 workspace[0..coreNum-1] 的局部amax
          ├── 求全局最大值
          ├── [可选] Cast fp32 → 原始dtype
          └── 写入 GM(amax)
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过 aclnn 接口直接调用 |
| **torch_npu 单算子** | 通过 torch_npu 扩展调用 |
| **torch.compile 入图** | 通过 torch.compile 编译入图调用 |
| **GE 图模式-静态 shape** | 通过 GE 图模式静态 shape 调用 |
| **GE 图模式-动态 shape** | 通过 GE 图模式动态 shape 调用 |

**典型使用流程**：

```
ACLNN调用: aclnnQuantMaxGetWorkspaceSize() → 分配workspace → aclnnQuantMax()执行Kernel
GE图模式: 构建GE IR图 → 添加QuantMax节点 → 图编译执行
```

---

## 3. 实现方案

### 3.1 模板划分总览

**算子分析**：
- QuantMax 是融合算子，融合了 Elementwise（量化）和 Reduction（amax）两种计算模式
- 从 Tiling 角度看，本质上是一个全局归约（amax = max(|x|)）加上逐元素量化（y = Cast(x * scale)）
- 全局归约场景：所有维度合并为 R，A0=1，属于 AR 模式（全轴归约）
- 逐元素量化场景：输入输出 shape 相同，按元素独立计算

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| D_T_X | DataType | {C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16} | 输入 x 的数据类型 |
| DST_TYPE | UINT | {0, 1, 2} | 输出 FP8 类型：0=HIFLOAT8, 1=FP8_E5M2, 2=FP8_E4M3 |

**模板划分表**：

| 模板 | 触发条件 | 模板参数 | 适用场景 |
|-----|---------|---------|---------|
| 模板一 | x.dtype == float | `D_T_X=float, DST_TYPE=0/1/2` | FP32 直接量化，无需提精度 |
| 模板二 | x.dtype == half | `D_T_X=half, DST_TYPE=0/1/2` | FP16 需先提精度到 FP32 |
| 模板三 | x.dtype == bfloat16 | `D_T_X=bfloat16, DST_TYPE=0/1/2` | BF16 需先提精度到 FP32 |

> 说明：三种输入 dtype 的 Kernel 逻辑结构相同，差异仅在于是否需要 Cast 到 FP32 以及最终 amax 的 Cast-back。使用 if constexpr 在 Kernel 中区分。DST_TYPE 控制输出 FP8 格式选择，由 round_mode 配合 Cast API 实现。

### 3.2 TilingData 结构体

**文件位置**：`op_kernel/arch35/quant_max_tiling_data.h`

```cpp
struct QuantMaxTilingData {
    uint64_t totalLength = 0;       // 输入 x 的总元素数
    uint64_t blockFactor = 0;       // 每个核处理的元素数
    uint64_t ubFactor = 0;          // 每次 UB 循环处理的元素数（FP32 对齐）
    uint32_t coreNum = 0;           // 实际使用的核数
    uint32_t dstType = 0;           // 输出 FP8 类型: 0=HIFLOAT8, 1=E5M2, 2=E4M3
    uint32_t roundMode = 0;         // 舍入模式（映射为 RoundMode 枚举值）
};
```

**字段设计说明**：

| 字段 | 来源 | 用途 |
|------|------|------|
| totalLength | `GetInputShape(0)->GetStorageShape().GetShapeSize()` | 确定总工作量 |
| blockFactor | `CeilDiv(totalLength, coreNum)` | 多核切分，每核分配的元素数 |
| ubFactor | UB 容量计算 | 单次 UB 循环处理量 |
| coreNum | `GetCoreNumAiv()` | Phase4 跨核合并时遍历范围 |
| dstType | 算子属性 | Kernel 中选择 Cast 目标类型 |
| roundMode | 算子属性（string→enum映射） | 传递给 Cast API |

---

### 3.3 模板一：FP32 直接量化

#### 3.3.1 触发条件

`x.dtype == DT_FLOAT`

此模板下无需 Cast 提精度，直接在 FP32 上执行量化和 amax 计算。

#### 3.3.2 Host 侧 Tiling

**文件**: `op_host/arch35/quant_max_tiling.cpp`

**核心逻辑**：

```cpp
static ge::graphStatus QuantMaxTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);

    // 2. 获取输入信息
    auto inputX = context->GetInputShape(0);
    uint64_t totalLength = inputX->GetStorageShape().GetShapeSize();
    ge::DataType dtypeX = context->GetInputDesc(0)->GetDataType();

    // 3. 获取算子属性
    uint32_t dstType = ...; // 从 context 获取 dstType 属性
    uint32_t roundMode = ...; // 从 context 获取 roundMode 属性并映射为枚举值

    // 4. 多核切分
    uint64_t blockFactor = CeilDiv(totalLength, coreNum);
    uint64_t usedCoreNum = CeilDiv(totalLength, blockFactor);

    // 5. UB 切分
    // FP32 模式下 UB 内需要的 buffer（双缓冲 BUFFER_NUM=2）:
    //   - inBuf (VECIN, x2):  2 * ubFactor * 4B (输入 x)
    //   - outBuf (VECOUT, x2): 2 * ubFactor * 1B (FP8 输出 y)
    //   - mulBuf (中间结果): ubFactor * 4B (Abs/Muls 复用)
    //   - reduceTmpBuf: 4KB (ReduceMax Level 2 临时空间)
    //   - scalarBuf: 256B (ReduceMax 结果、局部amax、标量存储)
    // 总计每元素: 2*4 + 2*1 + 4 = 14 字节 + 固定 4KB + 256B
    uint64_t fixedBufSize = 4096 + 256;
    uint64_t perElemSize = 2 * 4 + 2 * 1 + 4; // 14 bytes
    uint64_t ubFactor = FloorAlign((ubSize - fixedBufSize) / perElemSize, 8);
    // 8 = 32 / sizeof(float)，FP32 的 32 字节对齐元素数

    // 6. 填充 TilingData
    QuantMaxTilingData* tiling = context->GetTilingData<QuantMaxTilingData>();
    tiling->totalLength = totalLength;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->coreNum = usedCoreNum;
    tiling->dstType = dstType;
    tiling->roundMode = roundMode;

    // 7. 设置 BlockDim
    context->SetBlockDim(usedCoreNum);

    // 8. 设置 Workspace (跨核 amax 合并 + AtomicCas 票据计数器)
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = (usedCoreNum + 1) * 4; // 每核 1 个 float(4B) + 1 个 uint32_t 票据计数器(4B)

    // 9. 设置 TilingKey
    uint32_t dTypeX = static_cast<uint32_t>(dtypeX);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, dstType);

    return ge::GRAPH_SUCCESS;
}
```

#### 3.3.3 Kernel 侧模板实例化

**文件**: `op_kernel/quant_max_arch35.cpp`

```cpp
#include "arch35/quant_max.h"

template <typename D_T_X, int DST_TYPE>
__global__ __aicore__ void quant_max(
    GM_ADDR x, GM_ADDR scale, GM_ADDR y, GM_ADDR amax,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantMaxTilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantMaxTilingData, tilingData, tiling);
    NsQuantMax::QuantMax<D_T_X, DST_TYPE> op;
    op.Init(x, scale, y, amax, workspace, &tilingData);
    op.Process();
}
```

#### 3.3.4 API 映射

| 计算步骤 | Ascend C API | 输入类型 | 输出类型 | 说明 |
|---------|-------------|---------|---------|------|
| 数据搬入 x | DataCopyPad | GM(float) | UB(float) | 搬入输入数据 |
| 数据搬入 scale | DataCopyPad | GM(float) | UB(float) | 搬入 scale 标量 |
| 求绝对值 | Abs | UB(float) | UB(float) | 计算 |x| |
| 局部 ReduceMax | ReduceMax(Level 2) | UB(float) | UB(float) | tile 内求 max(|x|) |
| 更新局部 amax | Max 标量比较 | UB(float) | scalar | 与已有 localAmax 比较更新 |
| 乘 scale | Muls | UB(float) | UB(float) | x * scale |
| Cast 到 FP8 | Cast | UB(float) | UB(fp8) | Cast(fp32 → fp8, round_mode) |
| 数据搬出 y | DataCopyPad | UB(fp8) | GM(fp8) | 搬出量化结果 |
| 搬出局部amax | DataCopyPad | UB(float) | GM(workspace) | 写入 workspace |
| 票据原子递增 | AtomicCas | GM(uint32_t) | GM(uint32_t) | workspace 票据计数器原子+1，返回旧值 |
| 跨核合并amax | DataCopyPad + ReduceMax | GM(workspace) | UB(float) | 最后完成的核合并 |
| 写全局amax | DataCopyPad | UB(float) | GM(float) | 最后完成的核写最终结果 |

#### 3.3.5 数据流设计

```
Phase1: 初始化
  DataCopyPad: GM(scale) → UB(scaleBuf) → 读取标量 scaleValue
  localAmax = 0.0f (标量)

Phase2: 分 tile 循环 (loopCount = ceil(blockLength / ubFactor))
  每次循环:
    1. DataCopyPad: GM(x[offset]) → UB(inBuf)
    2. Abs: UB(inBuf) → UB(absBuf)              // |x|
    3. ReduceMax: UB(absBuf) → UB(scalarBuf)    // tile 内 max(|x|)
    4. localAmax = max(localAmax, tileMax)       // 标量更新
    5. Muls: UB(inBuf) * scaleValue → UB(mulBuf)  // x * scale
    6. Cast: UB(mulBuf, fp32) → UB(outBuf, fp8)   // fp32 → fp8
    7. DataCopyPad: UB(outBuf) → GM(y[offset])

Phase3: 写局部 amax 到 workspace + 票据递增
  Duplicate(scalarBuf, localAmax)
  DataCopyPad: UB(scalarBuf) → GM(workspace[blockIdx * 4B])
  oldTicket = AtomicCas(workspace[coreNum * 4B], expected=oldTicket, desired=oldTicket+1)

Phase4: 跨核合并 (最后一个完成的核，即 oldTicket == coreNum - 1)
  if (oldTicket == coreNum - 1):
    globalAmax = 0.0f
    for i in 0..coreNum-1:
      DataCopyPad: GM(workspace[i * 4B]) → UB(tmpBuf)
      coreAmax = tmpBuf.GetValue(0)
      globalAmax = max(globalAmax, coreAmax)
    Duplicate(scalarBuf, globalAmax)
    DataCopyPad: UB(scalarBuf) → GM(amax)
```

#### 3.3.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **inBuf (VECIN, x2)** | `2 * ubFactor * sizeof(float)` | 输入 x（fp32），双缓冲 |
| **outBuf (VECOUT, x2)** | `2 * ubFactor * sizeof(fp8)` | FP8 输出数据块，双缓冲 |
| **mulBuf (中间结果)** | `ubFactor * sizeof(float)` | Abs→ReduceMax，然后 Muls，顺序复用 |
| **reduceTmpBuf** | `4096` 字节 | ReduceMax Level 2 临时空间 |
| **scalarBuf** | `256` 字节 | ReduceMax 结果、局部 amax 存储 |
| **Workspace (GM)** | `(coreNum + 1) * 4` 字节 | 跨核 amax 合并（每核 1 个 float）+ 1 个 uint32_t 票据计数器 |

**x 不覆盖**：inBuf 只读（双缓冲自动管理），所有中间结果写入独立的 mulBuf。mulBuf 先做 Abs→ReduceMax（amax 路径），Abs 结果消费后再做 Muls（量化路径），顺序复用同一块内存。

**UB 方程**：

```
perElemSize = 2 * sizeof(float) + 2 * sizeof(fp8) + sizeof(float)
            = 2*4 + 2*1 + 4 = 14 字节
fixedBufSize = 4096 + 256 = 4352 字节
ubFactor = FloorAlign((248KB - 4352) / 14, 8)
         = FloorAlign((253952 - 4352) / 14, 8)
         = FloorAlign(17828, 8)
         = 17824 元素
```

**执行顺序**：
```
1. Abs(fp32Buf) → mulBuf          // |x|, fp32Buf 不变
2. ReduceMax(mulBuf) → amax       // max(|x|), mulBuf 消费完毕
3. Muls(fp32Buf, scale) → mulBuf  // x*scale, mulBuf 复用
4. Cast(mulBuf) → outBuf          // fp8
```

---

### 3.4 模板二/三：FP16/BF16 提精度量化

#### 3.4.1 触发条件

`x.dtype == DT_FLOAT16` 或 `x.dtype == DT_BF16`

此模板下需要先将输入 Cast 到 FP32 再执行量化，amax 也在 FP32 上计算后 Cast 回原始 dtype。

#### 3.4.2 Host 侧 Tiling

与模板一相比，UB 需要额外的 Cast buffer：

```cpp
// FP16/BF16 模式下 UB 内需要的 buffer（双缓冲 BUFFER_NUM=2）:
//   - inBuf (VECIN, x2):    2 * ubFactor * 2B (输入 x, fp16/bf16)
//   - outBuf (VECOUT, x2):  2 * ubFactor * 1B (FP8 输出 y)
//   - fp32Buf (中间结果): ubFactor * 4B (Cast→FP32 后的中间 buffer，Abs/Muls 复用)
//   - reduceTmpBuf: 4KB
//   - scalarBuf: 256B
// 复用后每元素: 2*2(输入双缓冲) + 2*1(输出双缓冲) + 4(fp32中间) = 10 字节
uint64_t perElemSize = 2 * 2 + 2 * 1 + 4; // 10 bytes
uint64_t fixedBufSize = 4096 + 256;
uint64_t ubFactor = FloorAlign((ubSize - fixedBufSize) / perElemSize, 16);
// 16 = 32 / sizeof(half)，FP16 的 32 字节对齐元素数
```

#### 3.4.3 Kernel 侧模板实例化

与模板一共用同一 Kernel 入口，通过 `if constexpr` 区分 dtype：

```cpp
template <typename D_T_X, int DST_TYPE>
__global__ __aicore__ void quant_max(...)
{
    // D_T_X = half 或 bfloat16_t 时执行提精度路径
    // D_T_X = float 时执行直接路径
    NsQuantMax::QuantMax<D_T_X, DST_TYPE> op;
    op.Init(...);
    op.Process();
}
```

#### 3.4.4 API 映射

| 计算步骤 | Ascend C API | 输入类型 | 输出类型 | 说明 |
|---------|-------------|---------|---------|------|
| 数据搬入 x | DataCopyPad | GM(fp16) | UB(fp16) | 搬入原始精度数据 |
| Cast 提精度 | Cast | UB(fp16) | UB(fp32) | CAST_NONE，无精度损失 |
| 求绝对值 | Abs | UB(fp32) | UB(fp32) | 在 FP32 上计算 |x| |
| 局部 ReduceMax | ReduceMax(Level 2) | UB(fp32) | UB(fp32) | tile 内 max(|x|) |
| 更新局部 amax | Max 标量比较 | UB(fp32) | scalar | 标量更新 |
| 乘 scale | Muls | UB(fp32) | UB(fp32) | x_fp32 * scale |
| Cast 到 FP8 | Cast | UB(fp32) | UB(fp8) | Cast(fp32 -> fp8, round_mode) |
| 数据搬出 y | DataCopyPad | UB(fp8) | GM(fp8) | 搬出量化结果 |
| 跨核合并amax | (同模板一, AtomicCas 票据机制) | - | - | 最后完成的核合并 |
| amax Cast回原dtype | Cast | UB(fp32) | UB(fp16) | CAST_ROUND |
| 写全局amax | DataCopyPad | UB(fp16) | GM(fp16) | core0 写最终结果 |

#### 3.4.5 数据流设计

```
Phase1: 初始化（同模板一）

Phase2: 分 tile 循环
  每次循环:
    1. DataCopyPad: GM(x[offset], fp16/bf16) → UB(inBuf, fp16/bf16)
    2. Cast: UB(inBuf, fp16) → UB(castBuf, fp32)    // 提精度
    3. Abs: UB(castBuf, fp32) → UB(absBuf, fp32)    // |x|（absBuf 与 castBuf 可复用）
    4. ReduceMax: UB(absBuf) → UB(scalarBuf)        // tile max
    5. localAmax = max(localAmax, tileMax)           // 标量更新
    6. Muls: UB(castBuf, fp32) * scaleValue → UB(mulBuf, fp32)  // x * scale
    7. Cast: UB(mulBuf, fp32) → UB(outBuf, fp8)     // fp32 → fp8
    8. DataCopyPad: UB(outBuf, fp8) → GM(y[offset])

Phase3: 写局部 amax（同模板一，含 AtomicCas 票据递增）

Phase4: 跨核合并 (最后一个完成的核)
  (同模板一，AtomicCas 票据判定后合并得到 globalAmax_fp32)
  Cast: fp32 → fp16/bf16 (CAST_ROUND)
  DataCopyPad: UB → GM(amax)
```

#### 3.4.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **inBuf (VECIN, x2)** | `2 * ubFactor * sizeof(half)` | 输入 fp16/bf16 数据块，双缓冲 |
| **outBuf (VECOUT, x2)** | `2 * ubFactor * sizeof(fp8)` | FP8 输出数据块，双缓冲 |
| **fp32Buf (中间结果)** | `ubFactor * sizeof(float)` | Cast→FP32 后的中间 buffer，Abs/Muls 可覆盖（从 inBuf 重新 Cast 恢复） |
| **reduceTmpBuf** | `4096` 字节 | ReduceMax 临时空间 |
| **scalarBuf** | `256` 字节 | 标量存储 |
| **Workspace (GM)** | `(coreNum + 1) * 4` 字节 | 跨核 amax 合并（每核 1 个 float）+ 1 个 uint32_t 票据计数器 |

**x 不覆盖**：inBuf 保持原始 fp16/bf16 数据只读（双缓冲自动管理）。fp32Buf 是 Cast 后的副本，可安全覆盖后从 inBuf 重新 Cast 恢复。

**UB 方程**：

```
perElemSize = 2 * sizeof(half) + 2 * sizeof(fp8) + sizeof(float)
            = 2*2 + 2*1 + 4 = 10 字节
fixedBufSize = 4096 + 256 = 4352 字节
ubFactor = FloorAlign((248KB - 4352) / 10, 16)
         = FloorAlign((253952 - 4352) / 10, 16)
         = FloorAlign(24960, 16)
         = 24960 元素
```

**执行顺序**：
```
1. Cast(inBuf, fp16) → fp32Buf        // x_fp32
2. Abs(fp32Buf) → fp32Buf (原位)       // |x|, fp32Buf 覆盖
3. ReduceMax(fp32Buf) → amax           // max(|x|)
4. Cast(inBuf, fp16) → fp32Buf        // 从 inBuf 重新 Cast 恢复 x_fp32
5. Muls(fp32Buf, scale) → fp32Buf     // x*scale
6. Cast(fp32Buf) → outBuf             // fp8
```

---

### 3.5 TilingKey 定义

**文件**: `op_kernel/arch35/quant_max_tiling_key.h`

```cpp
#include "ascendc/host_api/tiling/template_argument.h"

// DST_TYPE 取值：0=HIFLOAT8, 1=FP8_E5M2, 2=FP8_E4M3
ASCENDC_TPL_ARGS_DECL(QuantMax,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16,
                              ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(DST_TYPE, 2, ASCENDC_TPL_UI_LIST, 0, 1, 2)
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(DST_TYPE, ASCENDC_TPL_UI_LIST, 0, 1, 2)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(DST_TYPE, ASCENDC_TPL_UI_LIST, 0, 1, 2)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(DST_TYPE, ASCENDC_TPL_UI_LIST, 0, 1, 2)
    ),
);
```

**TilingKey 组合数**：3 (dtype) x 3 (dstType) = 9 个 TilingKey

---

## 4. 性能优化

### 4.1 并行策略

**多核并行**：
- 将总元素数 totalLength 按 AI Core 数量均分
- 每个核独立处理 blockFactor 个元素
- 核数通过 `GetCoreNumAiv()` 动态获取，禁止写死
- 尾核处理 `totalLength - blockFactor * (coreNum - 1)` 个元素

**计算路径融合**：
- 量化（x * scale → Cast FP8）和 amax（Abs → ReduceMax）在同一个 tile 循环中完成
- 避免对 GM 数据的重复读取，减少 IO 开销
- 这是本算子的核心优化点

### 4.2 流水线设计

**双缓冲模式**：
- 使用 TQue 的 VECIN/VECOUT 队列，固定 BUFFER_NUM=2
- 输入数据通过 VECIN 队列管理（inBuf x2），输出数据通过 VECOUT 队列管理（outBuf x2）
- CopyIn、Compute、CopyOut 三级流水并行，第 N+1 个 tile 的搬入与第 N 个 tile 的计算/搬出重叠

**流水线结构**：

```
Tile 0:  CopyIn → Compute → CopyOut
Tile 1:           CopyIn  → Compute → CopyOut
Tile 2:                     CopyIn  → Compute → CopyOut
...
```

**跨核同步**：
- Phase3 结束后通过 AtomicCas 对 workspace 中的 uint32_t 票据计数器执行原子递增
- AtomicCas 返回旧值 == coreNum - 1 时，当前核为最后完成的核，负责执行 Phase4 跨核合并
- 相比 SyncAll()，AtomicCas 票据机制避免了全核屏障等待，允许先完成的核提前退出
- workspace 布局：coreNum 个 float（每核局部 amax）+ 1 个 uint32_t（票据计数器），共 (coreNum + 1) * 4B

### 4.3 Buffer 复用策略

**FP32 模式**：

```
Loop iteration:
  1. inBuf ← DataCopyPad(x)
  2. absBuf ← Abs(inBuf)        // absBuf 独立 buffer
  3. ReduceMax(absBuf) → amax
  4. mulBuf ← Muls(inBuf, scale) // mulBuf 可复用 absBuf（Abs 结果已消费）
  5. outBuf ← Cast(mulBuf → fp8)
  6. DataCopyPad(outBuf → y)
```

优化：步骤 4 中 mulBuf 复用 absBuf 的内存，因为 absBuf 在步骤 3 完成后不再使用。

**FP16/BF16 模式**：

```
Loop iteration:
  1. inBuf ← DataCopyPad(x, fp16)
  2. castBuf ← Cast(inBuf → fp32)
  3. absBuf ← Abs(castBuf)       // absBuf 可复用 castBuf（原位计算）
  4. ReduceMax(absBuf) → amax
  5. castBuf ← Cast(inBuf → fp32) // 需要重新 Cast（如果 absBuf 复用了 castBuf）
  6. mulBuf ← Muls(castBuf, scale)
  7. outBuf ← Cast(mulBuf → fp8)
  8. DataCopyPad(outBuf → y)
```

备选优化：步骤 2-3 可以改为先做 Muls 再做 Abs，避免重新 Cast。具体策略：

```
Loop iteration (优化版):
  1. inBuf ← DataCopyPad(x, fp16)
  2. castBuf ← Cast(inBuf → fp32)
  3. mulBuf ← Muls(castBuf, scale)   // 先乘 scale
  4. outBuf ← Cast(mulBuf → fp8)     // 量化输出
  5. absBuf ← Abs(castBuf)           // 用 castBuf 做 Abs（castBuf 在步骤3后仍有效）
  6. ReduceMax(absBuf) → amax
  7. DataCopyPad(outBuf → y)
```

> 注意：这种策略要求 castBuf 和 mulBuf 不能复用同一块内存。具体选择在开发阶段根据 UB 容量和实际 profiling 结果确定。

---

## 5. 风险评估

### 5.1 API 风险

| 风险项 | 描述 | 影响 |
|--------|------|------|
| Cast FP32→FP8 API | Cast API 对 FP8 目标类型的支持依赖 arch35 硬件指令，需确认 round_mode 参数的完整支持 | 功能正确性 |
| FP8 数据类型 | `fp8_e5m2_t`、`fp8_e4m3fn_t`、`hifloat8_t` 类型仅 arch35 可用，需确认 DataCopyPad 对 1 字节类型的支持 | 数据搬运正确性 |
| ReduceMax + Abs | Abs 和 ReduceMax 的组合在 FP32 上是标准用法，风险较低 | 低 |

### 5.2 精度风险

| 风险项 | 描述 | 影响 |
|--------|------|------|
| 二进制一致要求 | 需求要求量化输出和 amax 均为二进制一致，无浮点误差容忍 | 必须确保计算路径与 Golden 完全一致 |
| FP16/BF16 提精度 | 需确认 Cast(fp16→fp32, CAST_NONE) 的二进制正确性 | 中等 |
| amax Cast-back | FP32 全局 amax Cast 回 fp16/bf16 需使用 CAST_ROUND | 需验证 |

### 5.3 应对措施

| 风险 | 应对方案 |
|------|---------|
| Cast FP32→FP8 API 支持 | 迭代一穿刺时优先验证 Cast API 对三种 FP8 类型的支持，使用 cannsim 进行 bit-accurate 仿真 |
| DataCopyPad 对 FP8 类型 | 穿刺时验证 1 字节 FP8 数据的搬入搬出正确性 |
| 二进制一致性 | 使用精确的 Golden 参考实现（PyTorch），逐 bit 对比验证 |
| 计算顺序 | 确保所有核的计算顺序一致，amax 的 Max 归约满足交换律和结合律 |

---

## 6. 交付件清单

**必需**：

| 交付件 | 文件路径 | 说明 |
|--------|---------|------|
| 算子定义 | `op_host/quant_max_def.cpp` | 算子原型注册（仅 ascend950 配置） |
| Shape推导 | `op_host/quant_max_infershape.cpp` | y 与 x 同 shape，amax 为 [1] |
| Tiling | `op_host/arch35/quant_max_tiling.cpp` | arch35 Tiling 实现 |
| TilingData | `op_kernel/arch35/quant_max_tiling_data.h` | Tiling 数据结构 |
| TilingKey | `op_kernel/arch35/quant_max_tiling_key.h` | 模板参数定义 |
| Kernel入口 | `op_kernel/quant_max_arch35.cpp` | arch35 Kernel 入口 |
| Kernel实现 | `op_kernel/arch35/quant_max.h` | Kernel 类定义 |
| L0 API | `op_api/quant_max.h`, `op_api/quant_max.cpp` | 内部实现接口 |
| L2 API | `op_api/aclnn_quant_max.h`, `op_api/aclnn_quant_max.cpp` | 对外 ACLNN 接口 |
| 图模式适配 | `op_graph/quant_max_proto.h` | GE 图模式算子原型注册（静态/动态 shape） |
| 构建配置 | `CMakeLists.txt`, `build.sh` | 构建脚本 |
| UT测试 | `tests/ut/` | 单元测试 |
| ST测试 | `tests/st/` | 系统测试 |

**可选**（本算子不需要）：

| 交付件 | 说明 |
|--------|------|
| arch32 实现 | 仅支持 arch35，不提供 arch32 |

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| 迭代一 | 骨架搭建 | 单TilingKey(fp16+HIFLOAT8) + 预埋骨架 | 核心路径用例（Tiling/InferShape） | L0标准用例（基础shape + fp16→HIFLOAT8） |
| 迭代二 | 策略完善 | 多TilingKey实现（fp16 + 3种FP8类型） | Tiling分支覆盖（dtype/dstType） | 多shape用例（fp16 + 3种FP8类型） |
| 迭代三 | 规格完整 | 全dtype(fp32/fp16/bf16) + 全FP8类型 + 边界处理 | 全覆盖用例 | 全dtype + 边界case |

---

## 8. 需求追溯

| 需求项 | 需求文档章节 | 设计对应章节 | 状态 |
|--------|------------|------------|------|
| 算子功能 | 4.1 基本信息 | 1.2 算子功能 | 已覆盖 |
| 数学公式 | 4.1 基本信息 | 1.3 数学公式 | 已覆盖 |
| 输入输出规格 | 4.2 输入输出规格 | 3.2 TilingData, 3.3-3.4 数据流 | 已覆盖 |
| 数据类型支持 | 4.3 数据类型支持 | 3.1 模板划分, 3.5 TilingKey | 已覆盖 |
| 精度要求 | 4.4 精度要求 | 5.2 精度风险 | 已覆盖 |
| ACLNN API | 5.1-5.4 接口定义 | 2.1 逻辑视图 | 已覆盖 |
| 图模式 | 6. 图模式 IR 定义 | 2.1 逻辑视图, 2.2 开发视图, 6 交付件 | 已覆盖（op_graph/quant_max_proto.h） |
| 性能要求 | 7. 性能要求 | 4.1-4.3 性能优化 | 已覆盖 |
| 计算约束 | 8.1 计算约束 | 3.3-3.4 数据流设计 | 已覆盖 |
| 资源约束 | 8.2 资源约束 | 3.3.6/3.4.6 内存管理 | 已覆盖 |
| 确定性计算 | 8.3 确定性计算 | 4.2 流水线设计 | 已覆盖 |
| arch35 约束 | 8.4 特殊约束 | 1.1 基本信息, 2.2 开发视图 | 已覆盖 |
| 目标芯片 | 2. 运行环境 | 1.1 基本信息 | Ascend950DT/Ascend950PR, arch35 |
