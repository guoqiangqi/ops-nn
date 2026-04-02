# HardSwish 设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | HardSwish |
| 算子类别 | Elementwise（逐元素单目运算） |
| 支持数据类型 | fp16 / fp32 / bf16 |
| **目标芯片** | Ascend910B |
| **目标架构** | arch32 |

### 1.2 算子功能

HardSwish 实现 HardSwish 激活函数，是 MobileNetV3 等轻量级网络中广泛使用的激活函数。相比标准 Swish（`x * sigmoid(x)`），HardSwish 使用分段线性近似，计算开销更低，适合移动端和推理场景。

### 1.3 数学公式

主公式：

```
y = x * max(0, min(x + 3, 6)) / 6
```

等价表达：`y = x * clamp(x + 3, 0, 6) / 6`，即 `y = x * ReLU6(x + 3) / 6`

分段表达：

```
y = 0,                  当 x <= -3
y = x,                  当 x >= 3
y = x * (x + 3) / 6,   当 -3 < x < 3
```

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：对外暴露算子调用接口，处理输入校验、类型转换、内存管理（手写实现） | `aclnn_hard_swish.h`, `aclnn_hard_swish.cpp`, `hard_swish.h`, `hard_swish.cpp` |
| **op_host** | Host 侧逻辑：算子定义、Tiling 切分、Shape 推导 | `hard_swish_def.cpp`, `hard_swish_tiling.cpp`, `hard_swish_infershape.cpp` |
| **op_kernel** | Kernel 侧实现：NPU 上的 HardSwish 计算逻辑 | `hard_swish_arch32.cpp`, `arch32/hard_swish.h`, `arch32/hard_swish_tiling_data.h`, `arch32/hard_swish_tiling_key.h` |

**模块依赖**：

```
op_api (ACLNN接口层)
├── aclnnHardSwishGetWorkspaceSize() ──> op_host (Tiling)
└── aclnnHardSwish() ──> op_kernel (Kernel执行)
```

> 注：本算子仅支持 ACLNN 调用，不需要 op_graph 模块。ACLNN 接口为手写实现，不使用 ATVOSS 框架自动生成。

### 2.2 开发视图

```
hard_swish/
├── CMakeLists.txt                          # 构建配置
├── README.md                               # 算子说明
├── docs/                                   # 文档
│   ├── REQUIREMENT_ANALYSIS.md             # 需求分析
│   └── DETAILED_DESIGN.md                  # 详细设计（本文档）
├── op_host/                                # Host侧实现
│   ├── CMakeLists.txt
│   ├── hard_swish_def.cpp               # 算子原型注册
│   ├── hard_swish_infershape.cpp        # Shape推导
│   └── arch32/                             # Ascend910B (DAV_2201)
│       └── hard_swish_tiling.cpp        # Tiling实现
├── op_kernel/                              # Kernel侧实现
│   ├── CMakeLists.txt
│   ├── hard_swish_arch32.cpp            # Kernel入口（arch32）
│   └── arch32/                             # Ascend910B (DAV_2201)
│       ├── hard_swish.h                 # Kernel类定义
│       ├── hard_swish_tiling_data.h     # TilingData结构体
│       └── hard_swish_tiling_key.h      # TilingKey定义
├── op_api/                                 # ACLNN接口（手写）
│   ├── aclnn_hard_swish.h               # 对外接口声明
│   ├── aclnn_hard_swish.cpp             # 接口实现
│   ├── hard_swish.h                     # L0算子接口
│   └── hard_swish.cpp                   # L0算子实现
└── tests/                                  # 测试代码
    ├── ut/                                 # 单元测试
    │   ├── common/
    │   │   ├── tiling_context_faker.h
    │   │   ├── tiling_case_executor.h
    │   │   ├── infershape_context_faker.h
    │   │   └── infershape_case_executor.h
    │   ├── op_host/
    │   │   ├── test_hard_swish_tiling.cpp
    │   │   ├── test_hard_swish_infershape.cpp
    │   │   └── test_op_host_main.cpp
    │   └── op_kernel/
    │       └── test_hard_swish.cpp
    └── st/                                 # 集成测试
        ├── test_aclnn_hard_swish.cpp
        ├── CMakeLists.txt
        └── run.sh
```

### 2.3 运行视图

**数据流**：

```
GM (Global Memory)
  |
  | DataCopy (GM -> UB)
  v
UB (Unified Buffer)
  |
  | Adds(x, 3) -> Mins(_, 6) -> Maxs(_, 0) -> Mul(x, _) -> Muls(_, 1/6)
  v
UB (Unified Buffer)
  |
  | DataCopy (UB -> GM)
  v
GM (Global Memory)
```

**执行流程**：

```
aclnnHardSwishGetWorkspaceSize()
     |
     |---> op_host/hard_swish_def.cpp: 获取算子定义
     |---> op_host/arch32/hard_swish_tiling.cpp: 计算 Tiling 参数 -> 生成 TilingData
     |
     v
aclnnHardSwish()
     |
     |---> 加载 Kernel 二进制
     |---> 传递 TilingData 到 Device
     |
     v
NPU Device 执行
     |---> 读取 TilingData
     |---> GM -> UB 数据搬运（CopyIn）
     |---> 执行 HardSwish 计算逻辑（Compute）
     |---> UB -> GM 结果写回（CopyOut）
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过手写 aclnn 接口直接调用 |

**典型使用流程**：

```
ACLNN调用: aclnnHardSwishGetWorkspaceSize() -> 分配workspace -> aclnnHardSwish() 执行Kernel
```

---

## 3. 实现方案

### 3.1 模板划分总览

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| schMode | UINT | {0, 1, 2} | 调度模式，区分不同数据类型 |

**TilingKey 映射**：

| TilingKey | schMode 值 | 触发条件 | 适用场景 |
|-----------|-----------|---------|---------|
| HARDSWISH_TPL_SCH_MODE_FP32 | 0 | `dtype == DT_FLOAT` | fp32 计算路径 |
| HARDSWISH_TPL_SCH_MODE_FP16 | 1 | `dtype == DT_FLOAT16` | fp16 计算路径 |
| HARDSWISH_TPL_SCH_MODE_BF16 | 2 | `dtype == DT_BF16` | bf16 计算路径 |

**说明**：三种数据类型使用不同的 TilingKey 分支，主要原因是：
- fp32 直接使用 `float` 类型进行向量运算
- fp16 需要注意中间结果溢出问题，计算逻辑采用先 clamp 再乘的顺序
- bf16 需要提升为 fp32 进行计算后再转换回 bf16，以保证精度

### 3.2 TilingData 结构体

**文件位置**：`op_kernel/arch32/hard_swish_tiling_data.h`

```cpp
struct HardSwishTilingData {
    int64_t totalNum = 0;      // 总元素数量
    int64_t blockFactor = 0;   // 每个核处理的元素数量
    int64_t ubFactor = 0;      // 每次UB循环处理的元素数量
};
```

**字段说明**：

| 字段 | 类型 | 计算方式 | 说明 |
|-----|------|---------|------|
| totalNum | int64_t | `input.shape.GetShapeSize()` | 输入张量展平后的总元素数 |
| blockFactor | int64_t | `CeilDiv(totalNum, coreNum)` | 多核切分，每个 AI Core 处理的元素数 |
| ubFactor | int64_t | `FloorAlign(ubCanUse / typeSize / BUFFER_NUM, ubBlockSize)` | UB 切分，每次循环处理的元素数 |

### 3.3 TilingKey 定义

**文件位置**：`op_kernel/arch32/hard_swish_tiling_key.h`

```cpp
#include "ascendc/host_api/tiling/template_argument.h"

#define HARDSWISH_TPL_SCH_MODE_FP32 0
#define HARDSWISH_TPL_SCH_MODE_FP16 1
#define HARDSWISH_TPL_SCH_MODE_BF16 2

ASCENDC_TPL_ARGS_DECL(
    HardSwish,
    ASCENDC_TPL_UINT_DECL(schMode, 2, ASCENDC_TPL_UI_LIST,
                          HARDSWISH_TPL_SCH_MODE_FP32,
                          HARDSWISH_TPL_SCH_MODE_FP16,
                          HARDSWISH_TPL_SCH_MODE_BF16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
                         HARDSWISH_TPL_SCH_MODE_FP32,
                         HARDSWISH_TPL_SCH_MODE_FP16,
                         HARDSWISH_TPL_SCH_MODE_BF16)));
```

---

### 3.4 模板一：fp32 计算路径

#### 3.4.1 触发条件

`input.dtype == DT_FLOAT`

fp32 精度充足，中间结果溢出风险低，直接使用 float 类型进行向量运算。

#### 3.4.2 Host 侧 Tiling

**文件**: `op_host/arch32/hard_swish_tiling.cpp`

Tiling 逻辑概述：

```cpp
// 1. 获取平台信息
uint64_t ubSize;
int64_t coreNum;
GetPlatformInfo(context, ubSize, coreNum);

// 2. 获取输入信息
int64_t totalNum = inputShape.GetShapeSize();
ge::DataType dataType = inputDesc->GetDataType();

// 3. 多核切分
tiling->totalNum = totalNum;
tiling->blockFactor = CeilDiv(totalNum, coreNum);
int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

// 4. UB切分
// BUFFER_NUM = 4：输入x1(双缓冲) + 输出y1(双缓冲) = 4个tensor
// 还需要1个临时buffer用于中间结果（clamp_result），但可以复用输出buffer
// 实际需要额外tmpBuf，所以 BUFFER_NUM = 6（输入x2 + 临时buf2 + 输出buf2）
constexpr int64_t BUFFER_NUM = 6;
int64_t typeSize = sizeof(float); // = 4
tiling->ubFactor = FloorAlign(FloorDiv(ubCanUse / typeSize, BUFFER_NUM), ubBlockSize);

// 5. 设置TilingKey
context->SetTilingKey(GET_TPL_TILING_KEY(HARDSWISH_TPL_SCH_MODE_FP32));
context->SetBlockDim(usedCoreNum);
```

**UB Buffer 规划（fp32）**：

| Buffer | 数量 | 用途 |
|--------|------|------|
| inputQueueX | 2 (双缓冲) | 存放输入数据 x |
| tmpQueue | 2 (双缓冲) | 存放中间结果 clamp(x+3, 0, 6) |
| outputQueueY | 2 (双缓冲) | 存放输出结果 y |
| **合计** | **6** | BUFFER_NUM = 6 |

#### 3.4.3 Kernel 侧模板实例化

**文件**: `op_kernel/hard_swish_arch32.cpp`

```cpp
#include "arch32/hard_swish.h"

enum class HardSwishTilingKey : uint32_t {
    TILING_KEY_FP32 = 0,
    TILING_KEY_FP16 = 1,
    TILING_KEY_BF16 = 2,
};

template <uint32_t schMode>
__global__ __aicore__ void hard_swish(
    GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HardSwishTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(HardSwishTilingKey::TILING_KEY_FP32)) {
        NsHardSwish::HardSwish<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(HardSwishTilingKey::TILING_KEY_FP16)) {
        NsHardSwish::HardSwish<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(HardSwishTilingKey::TILING_KEY_BF16)) {
        NsHardSwish::HardSwishBf16 op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
```

#### 3.4.4 API 映射

| 计算步骤 | Ascend C API | 输入 | 输出 | 说明 |
|---------|-------------|------|------|------|
| 1. 数据搬入 | `DataCopyPad` | GM(x) | UB(xLocal) | GM -> UB |
| 2. x + 3 | `Adds` | UB(xLocal), scalar(3.0f) | UB(tmpLocal) | 标量加法 |
| 3. min(_, 6) | `Mins` | UB(tmpLocal), scalar(6.0f) | UB(tmpLocal) | clamp 上界 |
| 4. max(_, 0) | `Maxs` | UB(tmpLocal), scalar(0.0f) | UB(tmpLocal) | clamp 下界 |
| 5. x * clamp_result | `Mul` | UB(xLocal), UB(tmpLocal) | UB(yLocal) | 向量乘法 |
| 6. _ * (1/6) | `Muls` | UB(yLocal), scalar(1.0f/6.0f) | UB(yLocal) | 标量乘法（除以6） |
| 7. 数据搬出 | `DataCopyPad` | UB(yLocal) | GM(y) | UB -> GM |

> 注意：步骤 2-4 先计算 `clamp(x+3, 0, 6)` 后再与 x 相乘，这样可以避免 fp16 下 `x * (x+3)` 的中间结果溢出问题。

#### 3.4.5 数据流设计

```
CopyIn:
  1. DataCopyPad: GM(x[offset]) -> UB(xLocal)

Compute:
  1. Adds(tmpLocal, xLocal, 3.0f)       -- tmpLocal = x + 3
  2. Mins(tmpLocal, tmpLocal, 6.0f)     -- tmpLocal = min(x + 3, 6)
  3. Maxs(tmpLocal, tmpLocal, 0.0f)     -- tmpLocal = max(min(x + 3, 6), 0) = clamp(x+3, 0, 6)
  4. Mul(yLocal, xLocal, tmpLocal)      -- yLocal = x * clamp(x+3, 0, 6)
  5. Muls(yLocal, yLocal, 1.0f/6.0f)   -- yLocal = x * clamp(x+3, 0, 6) / 6

CopyOut:
  1. DataCopyPad: UB(yLocal) -> GM(y[offset])
```

#### 3.4.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **inputQueueX** | `ubFactor * sizeof(float) * 2` | 输入 x 双缓冲 |
| **tmpQueue** | `ubFactor * sizeof(float) * 2` | 中间结果 clamp(x+3,0,6) 双缓冲 |
| **outputQueueY** | `ubFactor * sizeof(float) * 2` | 输出 y 双缓冲 |
| **UB 总计** | `ubFactor * 4 * 6 = ubFactor * 24 bytes` | 不超过 192KB |
| **Workspace** | 0 | 不需要 GM workspace |

---

### 3.5 模板二：fp16 计算路径

#### 3.5.1 触发条件

`input.dtype == DT_FLOAT16`

fp16 动态范围有限（最大值 65504），需要注意中间结果溢出。设计上采用先 clamp 再乘的计算顺序：先计算 `clamp(x+3, 0, 6)` 将中间值限制在 [0, 6] 范围内，再与 x 相乘，最后除以 6。

#### 3.5.2 Host 侧 Tiling

与 fp32 路径相同的 Tiling 逻辑，差异仅在：

```cpp
// typeSize 对应 fp16 = 2 bytes
int64_t typeSize = sizeof(half); // = 2

// UB 切分
tiling->ubFactor = FloorAlign(FloorDiv(ubCanUse / typeSize, BUFFER_NUM), ubBlockSize);

// 设置TilingKey
context->SetTilingKey(GET_TPL_TILING_KEY(HARDSWISH_TPL_SCH_MODE_FP16));
```

由于 fp16 元素更小（2 bytes vs 4 bytes），相同 UB 空间下单次可处理更多元素。

#### 3.5.3 Kernel 侧模板实例化

```cpp
if constexpr (schMode == static_cast<uint32_t>(HardSwishTilingKey::TILING_KEY_FP16)) {
    NsHardSwish::HardSwish<half> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
```

#### 3.5.4 API 映射

与 fp32 路径完全相同的 API 调用序列，数据类型为 `half`：

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 1. 数据搬入 | `DataCopyPad` | GM -> UB |
| 2. x + 3 | `Adds` | half 标量加法 |
| 3. min(_, 6) | `Mins` | clamp 上界 |
| 4. max(_, 0) | `Maxs` | clamp 下界（先 clamp 再乘，避免溢出） |
| 5. x * clamp_result | `Mul` | half 向量乘法 |
| 6. _ * (1/6) | `Muls` | half 标量乘法 |
| 7. 数据搬出 | `DataCopyPad` | UB -> GM |

#### 3.5.5 数据流设计

与 fp32 路径相同，数据类型为 `half`。

#### 3.5.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **inputQueueX** | `ubFactor * sizeof(half) * 2` | 输入 x 双缓冲 |
| **tmpQueue** | `ubFactor * sizeof(half) * 2` | 中间结果双缓冲 |
| **outputQueueY** | `ubFactor * sizeof(half) * 2` | 输出 y 双缓冲 |
| **UB 总计** | `ubFactor * 2 * 6 = ubFactor * 12 bytes` | 不超过 192KB |
| **Workspace** | 0 | 不需要 |

---

### 3.6 模板三：bf16 计算路径

#### 3.6.1 触发条件

`input.dtype == DT_BF16`

bf16 的向量运算 API（如 `Adds`、`Mins`、`Maxs`）在 Ascend910B 上对 bfloat16 的直接支持有限。设计方案为：将 bf16 输入提升为 fp32 进行计算，计算完成后将结果转换回 bf16 输出。

#### 3.6.2 Host 侧 Tiling

```cpp
// bf16 需要提升为 fp32 计算，buffer 按 fp32 大小规划
// BUFFER_NUM = 8：输入bf16(x2) + 提升fp32(x2) + 临时fp32(x2) + 输出bf16(x2)
// 但由于 bf16 和 fp32 大小不同，实际按 fp32 buffer 数量计算
// 简化方案：按 fp32 大小计算，BUFFER_NUM = 6（与fp32路径相同）
// 加上 bf16 输入和输出的额外buffer
constexpr int64_t BUFFER_NUM_BF16 = 8;
int64_t typeSize = sizeof(float); // fp32 = 4, 按计算类型算
tiling->ubFactor = FloorAlign(FloorDiv(ubCanUse / typeSize, BUFFER_NUM_BF16), ubBlockSize);

// 设置TilingKey
context->SetTilingKey(GET_TPL_TILING_KEY(HARDSWISH_TPL_SCH_MODE_BF16));
```

#### 3.6.3 Kernel 侧模板实例化

bf16 使用独立的 Kernel 类 `HardSwishBf16`，内部进行类型提升：

```cpp
if constexpr (schMode == static_cast<uint32_t>(HardSwishTilingKey::TILING_KEY_BF16)) {
    NsHardSwish::HardSwishBf16 op;
    op.Init(x, y, &tilingData);
    op.Process();
}
```

#### 3.6.4 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 1. 数据搬入 | `DataCopyPad` | GM(bf16) -> UB(bf16) |
| 2. 类型提升 | `Cast` | UB(bf16) -> UB(fp32), RoundMode::CAST_NONE |
| 3. x + 3 | `Adds` | fp32 标量加法 |
| 4. min(_, 6) | `Mins` | fp32 clamp 上界 |
| 5. max(_, 0) | `Maxs` | fp32 clamp 下界 |
| 6. x * clamp_result | `Mul` | fp32 向量乘法 |
| 7. _ * (1/6) | `Muls` | fp32 标量乘法 |
| 8. 类型转换 | `Cast` | UB(fp32) -> UB(bf16), RoundMode::CAST_ROUND |
| 9. 数据搬出 | `DataCopyPad` | UB(bf16) -> GM(bf16) |

#### 3.6.5 数据流设计

```
CopyIn:
  1. DataCopyPad: GM(x_bf16[offset]) -> UB(xBf16Local)
  2. Cast: UB(xBf16Local) -> UB(xFp32Local)        -- bf16 -> fp32

Compute (fp32):
  1. Adds(tmpLocal, xFp32Local, 3.0f)
  2. Mins(tmpLocal, tmpLocal, 6.0f)
  3. Maxs(tmpLocal, tmpLocal, 0.0f)
  4. Mul(yFp32Local, xFp32Local, tmpLocal)
  5. Muls(yFp32Local, yFp32Local, 1.0f/6.0f)

CopyOut:
  1. Cast: UB(yFp32Local) -> UB(yBf16Local)         -- fp32 -> bf16
  2. DataCopyPad: UB(yBf16Local) -> GM(y_bf16[offset])
```

#### 3.6.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **inputBf16Queue** | `ubFactor * sizeof(bfloat16_t) * 2` | 输入 bf16 双缓冲 |
| **inputFp32Queue** | `ubFactor * sizeof(float) * 2` | 提升后 fp32 输入双缓冲 |
| **tmpQueue** | `ubFactor * sizeof(float) * 2` | fp32 中间结果双缓冲 |
| **outputBf16Queue** | `ubFactor * sizeof(bfloat16_t) * 2` | 输出 bf16 双缓冲 |
| **UB 总计** | `ubFactor * (2+4+4+2) * 2 = ubFactor * 24 bytes` | 不超过 192KB |
| **Workspace** | 0 | 不需要 |

> 注：bf16 路径的 UB 使用量与 fp32 路径相近，因为虽然 bf16 元素更小（2 bytes），但需要额外的 fp32 提升 buffer。

---

## 4. 性能优化

### 4.1 并行策略

**多核切分**：
- 使用 `GetCoreNumAiv()` 动态获取可用 AI Core 数量（禁止硬编码核数）
- 将总元素数按核数均分：`blockFactor = CeilDiv(totalNum, coreNum)`
- 实际使用核数：`usedCoreNum = CeilDiv(totalNum, blockFactor)`
- 最后一个核处理剩余元素（可能少于 blockFactor）

**UB 切分**：
- 每个 AI Core 内按 UB 容量进行二级切分
- 单次处理 `ubFactor` 个元素，循环处理直到本核任务完成
- ubFactor 按 UB 块大小（`GetUbBlockSize`）向下对齐，确保数据对齐

### 4.2 流水线设计

**双缓冲（Double Buffer）优化**：
- 所有 Queue 均使用 `BUFFER_NUM = 2` 配置双缓冲
- CopyIn、Compute、CopyOut 三阶段可以流水线并行
- 当第 i 次迭代在 Compute 阶段时，第 i+1 次迭代可以同时进行 CopyIn

**三阶段流水线**：

```
迭代0:  [CopyIn] [Compute] [CopyOut]
迭代1:           [CopyIn]  [Compute] [CopyOut]
迭代2:                     [CopyIn]  [Compute] [CopyOut]
```

### 4.3 计算优化

- 使用 `Muls(_, 1.0f/6.0f)` 代替 `Divs(_, 6.0f)`，乘法比除法效率更高
- 先 clamp 再乘的计算顺序，既避免 fp16 溢出，也减少了分支判断
- 逐元素算子为带宽受限（Memory Bound），优化重点在数据搬运效率

---

## 5. 风险评估

### 5.1 API 风险

| 风险项 | 风险等级 | 说明 |
|-------|---------|------|
| `Adds`/`Mins`/`Maxs` bf16 支持 | 中 | Ascend910B 上 bf16 向量运算 API 可能不直接支持，需通过 fp32 提升解决 |
| `DataCopyPad` 对齐要求 | 低 | 非对齐数据搬运可能需要 padding 参数配置 |

### 5.2 精度风险

| 风险项 | 风险等级 | 说明 |
|-------|---------|------|
| fp16 中间结果溢出 | 中 | 当 x 接近 fp16 最大值（65504）时，`x * (x+3)` 可能溢出；已通过先 clamp 再乘的策略缓解 |
| bf16 精度损失 | 低 | bf16 -> fp32 -> bf16 转换存在舍入误差，但在双千分之一标准内可接受 |
| fp32 精度 | 低 | fp32 精度充足，双万分之一标准容易满足 |

### 5.3 应对措施

| 风险 | 应对措施 |
|-----|---------|
| fp16 溢出 | 采用先 clamp 后乘的计算顺序：先计算 `clamp(x+3, 0, 6)`（结果在 [0,6] 范围内），再与 x 相乘 |
| bf16 API 不支持 | bf16 路径使用独立 Kernel 类，内部提升为 fp32 计算后再转换回 bf16 |
| 非对齐数据 | 使用 `DataCopyPad` 替代 `DataCopy`，支持非对齐的数据搬运 |
| 边界情况（空 tensor / 标量） | Tiling 阶段处理标量转 {1} shape；ACLNN 层处理空 tensor 快速返回 |

---

## 6. 交付件清单

### 必需交付件

| 模块 | 文件 | 说明 |
|------|------|------|
| **构建** | `CMakeLists.txt` | 项目构建配置 |
| **op_host** | `hard_swish_def.cpp` | 算子原型定义（输入输出、芯片配置） |
| **op_host** | `hard_swish_infershape.cpp` | Shape推导（输出shape = 输入shape） |
| **op_host** | `arch32/hard_swish_tiling.cpp` | Tiling实现（多核切分、UB切分、TilingKey选择） |
| **op_kernel** | `hard_swish_arch32.cpp` | Kernel入口（模板分发） |
| **op_kernel** | `arch32/hard_swish.h` | Kernel类定义（Init/Process/CopyIn/Compute/CopyOut） |
| **op_kernel** | `arch32/hard_swish_tiling_data.h` | TilingData结构体 |
| **op_kernel** | `arch32/hard_swish_tiling_key.h` | TilingKey定义 |
| **tests/ut** | `test_hard_swish_tiling.cpp` | Tiling单元测试 |
| **tests/ut** | `test_hard_swish_infershape.cpp` | InferShape单元测试 |
| **tests/st** | `test_aclnn_hard_swish.cpp` | 系统测试 |

### 手写 ACLNN 交付件

| 模块 | 文件 | 说明 |
|------|------|------|
| **op_api** | `aclnn_hard_swish.h` | 对外接口声明 |
| **op_api** | `aclnn_hard_swish.cpp` | 接口实现（参数检查、流程编排） |
| **op_api** | `hard_swish.h` | L0算子接口声明 |
| **op_api** | `hard_swish.cpp` | L0算子实现 |

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| **迭代一** | 骨架搭建 | 单TilingKey（fp32）+ 预埋 fp16/bf16 分支骨架 + 算子定义 + InferShape + 手写 ACLNN 接口 | 核心路径用例（fp32 基础 shape） | L0标准用例（基础 shape + fp32 单 dtype） |
| **迭代二** | 策略完善 | 实现 fp16 TilingKey 分支 + fp32 多种 shape 覆盖 | Tiling 分支覆盖（fp32 + fp16 TilingKey 路径） | 多 shape 用例（fp32 单 dtype 下不同 shape） |
| **迭代三** | 规格完整 | 实现 bf16 TilingKey 分支 + 全 dtype 支持 + 边界处理（空 tensor、标量、大 shape） | 全覆盖用例（三种 dtype + 边界） | 全 dtype（fp32/fp16/bf16）+ 边界用例 |

### 各迭代详细说明

**迭代一（骨架搭建）**：
- 完成所有基础框架文件：`_def.cpp`、`_infershape.cpp`、`CMakeLists.txt`
- 实现 fp32 完整计算路径（Tiling + Kernel）
- 手写 ACLNN 两段式接口（GetWorkspaceSize + Execute）
- 在 TilingKey 和 Kernel 入口中预留 fp16/bf16 分支骨架（编译通过但不进入）
- 验收标准：编译通过 + fp32 基础用例 UT/ST 通过

**迭代二（策略完善）**：
- 实现 fp16 计算路径（注意先 clamp 再乘的溢出处理）
- 验证 fp32 在各种 shape 下的正确性（小 shape、大 shape、非对齐）
- 验收标准：编译通过 + fp32/fp16 UT 通过 + 多 shape ST 通过

**迭代三（规格完整）**：
- 实现 bf16 计算路径（fp32 提升计算 + 类型转换）
- 处理边界情况（空 tensor、标量输入 0-D、极大 shape）
- 验收标准：编译通过 + 三种 dtype 全量 UT/ST 通过 + 无回归

---

## 8. 需求追溯

| 需求项 | 需求文档章节 | 设计文档章节 | 说明 |
|-------|------------|------------|------|
| 数学公式 | 4.1 基本信息 | 1.3 / 3.4.4-3.6.4 | `y = x * clamp(x+3,0,6) / 6`，API 映射完整覆盖 |
| fp16/fp32/bf16 支持 | 4.3 数据类型 | 3.1 / 3.4-3.6 | 三种 dtype 分别对应三个 TilingKey 模板 |
| 精度要求 | 4.4 精度要求 | 5.2 / 5.3 | fp16 先 clamp 后乘避免溢出；bf16 提升 fp32 计算 |
| ACLNN 手写接口 | 5.1 / 8.4 | 2.1 / 6 | op_api 模块手写实现，不使用 ATVOSS |
| 芯片 Ascend910B | 2 运行环境 | 1.1 / 2.2 | arch32 目录，DAV_2201 编译宏 |
| 空 tensor 处理 | 5.3 约束 | 5.3 应对措施 | ACLNN 层快速返回 |
| 32 字节对齐 | 8.2 资源约束 | 4.1 并行策略 | ubFactor 按 UB 块大小对齐 |
| 动态核数 | 8.2 资源约束 | 4.1 并行策略 | 使用 GetCoreNumAiv() 动态获取 |
| 带宽利用率 > 60% | 7 性能要求 | 4.2 流水线设计 | 双缓冲流水线优化 |
