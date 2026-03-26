# MaskedScatter 算子设计方案

## 一、需求背景

### 1.1 需求来源

MaskedScatter 算子是一个常见的数据操作算子，用于根据布尔掩码将输入张量的元素散布到输出张量的对应位置。该算子在深度学习框架中广泛应用于条件赋值、数据筛选等场景。

### 1.2 背景介绍

MaskedScatter 算子实现优化：基于 MaskedScatter 算子历史 TBE 版本，使用 Ascend C 编程语言进行优化实现。

### 1.3 算子现状分析

#### TBE 版本支持能力

通过对 MaskedScatter 算子 TBE 版本的功能分析，当前支持的能力如下：

- **支持的数据类型**：
  - input：int32、int64、float32、float64
  - mask：bool
  - output：与 input 相同

- **支持的数据格式**：ND（任意维度）
- **支持的张量维度**：1-8 维

#### MaskedScatter 算子 TBE 版本整体流程图

```mermaid
flowchart TD
    A[开始] --> B[读取 input 数据]
    B --> C[读取 mask 数据]
    C --> D[读取 output 数据]
    D --> E{遍历每个元素 i}
    E -->|mask i 为 True| F[output i = input i]
    E -->|mask i 为 False| G[output i 保持不变]
    F --> H{是否还有元素}
    G --> H
    H -->|是| E
    H -->|否| I[输出结果]
    I --> J[结束]
```

#### 各阶段处理流程

**CopyIn 阶段**：
```mermaid
flowchart TD
    A[Global Memory] --> B[UB Buffer]
    B --> C[input buffer]
    B --> D[mask buffer]
    B --> E[output buffer]
    C --> F[数据校验]
    D --> F
    E --> F
```

**Compute 阶段**：
```mermaid
flowchart TD
    A[遍历元素] --> B{判断 mask}
    B -->|True| C[执行赋值]
    B -->|False| D[跳过]
    C --> E{下一元素}
    D --> E
    E -->|是| A
    E -->|否| F[计算完成]
```

**CopyOut 阶段**：
```mermaid
flowchart TD
    A[UB Buffer] --> B[Global Memory]
    B --> C[同步结果]
    C --> D[结束]
```

---

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用。

---

## 三、需求模块设计

### 3.1 算子原型

| 参数名 | 类别 | dtype | format | shape | 介绍 |
|--------|------|-------|--------|-------|------|
| input | 输入 | int32/int64/fp32/fp64 | ND | all | 输入张量，提供要散布的数据 |
| mask | 输入 | bool | ND | all | 布尔掩码，指示哪些位置需要更新 |
| output | 输出 | 同 input | ND | 同 input | 散布后的输出张量 |

### 3.2 输出相关约束

- Atlas A2 训练系列产品
- Atlas 800I A2 推理产品
- 支持的数据类型：int32、int64、float32、float64

---

## 四、需求详细设计

### 4.1 使能方式

| 框架 | 是否支持 |
|------|:--------:|
| TF训练/推理 | - |
| PyTorch训练/推理 | - |
| ATC推理 | - |
| **Aclnn直调** | **√** |
| OPAT调优 | - |
| SGAT子图切分 | - |

### 4.2 需求总体设计

#### 4.2.1 Host 侧设计

**Tiling 策略：**

当不需要广播的情况下，算子计算过程不涉及数据的维度信息，故在 host 侧将数据视为一维向量，仅考虑数据个数，不考虑数据维度信息。

**Host 侧 Tiling 流程图：**

```mermaid
flowchart TD
    A[获取 input shape] --> B[获取 mask shape]
    B --> C[获取 output shape]
    C --> D[计算 total_elements]
    D --> E[获取 UB 内存大小]
    E --> F[获取核心数量]
    F --> G[计算 Block Size]
    G --> H[计算 Tile Size]
    H --> I[任务均分]
    I --> J[设置 Tiling 参数]
    J --> K[传递参数到 Kernel]
```

**Tiling Key 规划策略：**

```mermaid
flowchart TD
    A[数据规模判断] --> B{total_elements 小于 1024}
    A --> C{1024 到 65536 之间}
    A --> D{total_elements 大于等于 65536}
    B --> E[tilingkey=0 单Block处理]
    C --> F[tilingkey=1 多Block并行]
    D --> G[tilingkey=2 多核并行加向量化]
```

#### 4.2.2 Kernel 侧设计

进行 Init 和 Process 两个阶段，其中 Process 包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。

**Ascend C 的 MaskedScatter 算子整体流程图：**

```mermaid
flowchart TD
    A[Init 阶段] --> B[Process 阶段]
    B --> C[CopyIn 阶段]
    C --> D[Compute 阶段]
    D --> E[CopyOut 阶段]
    E --> F[结束]
```

**Kernel 侧 CopyIn 阶段流程：**

```mermaid
flowchart TD
    A[获取 Tiling 信息] --> B[分配 UB 内存]
    B --> C[搬运 input 到 UB]
    C --> D[搬运 mask 到 UB]
    D --> E[搬运 output 到 UB]
    E --> F[数据校验]
    F --> G[进入 Compute 阶段]
```

**Kernel 侧 Compute 阶段流程：**

```mermaid
flowchart TD
    A[初始化循环变量] --> B{遍历每个元素}
    B --> C{mask i 为 True}
    C -->|是| D[output i = input i]
    C -->|否| E[跳过]
    D --> F{下一元素}
    E --> F
    F -->|还有元素| B
    F -->|遍历完成| G[计算完成]
```

**Kernel 侧 CopyOut 阶段流程：**

```mermaid
flowchart TD
    A[同步计算完成] --> B[搬运结果到 Global Memory]
    B --> C[释放 UB 内存]
    C --> D[返回结果]
```

**多核并行执行流程：**

```mermaid
flowchart LR
    A[Core 0] -->|处理 Block 0| A1[计算]
    B[Core 1] -->|处理 Block 1| B1[计算]
    C[Core N] -->|处理 Block N| C1[计算]
    A1 --> D[结果同步]
    B1 --> D
    C1 --> D
```

---

## 五、支持硬件

| 芯片版本 | 是否支持 |
|----------|:--------:|
| Atlas A2 训练系列产品 | **√** |
| Atlas 800I A2 推理产品 | **√** |
| A200I A2 Box 异构组件 | **√** |

---

## 六、算子约束

- **不支持广播**
- input、mask、output 形状必须完全相同
- mask 必须为布尔类型

---

## 七、特性交叉分析

### 7.1 可维可测分析

- 提供完整的单元测试用例
- 支持多种数据类型和 shape 的测试
- 提供性能测试工具

### 7.2 精度标准/性能标准

| 验收标准 | 描述 | 标准来源 |
|----------|------|----------|
| 精度标准 | 不低于 TBE 版本 | AscendOpTest 默认阈值 |
| 性能标准 | 不低于 TBE 版本 95% | 任务书要求 |

### 7.3 兼容性分析

新算子，不涉及兼容性分析。

---

## 八、版本信息

| 项目 | 版本 |
|------|------|
| 算子版本 | v1.0 |
| CANN 版本 | 8.0+ |
| 目标硬件 | Atlas A2 训练系列产品 |
| 开发语言 | Ascend C |

---

## 九、代码仓库

个人仓库地址：
https://gitcode.com/gcw_3bzf0JPe/ops-nn/tree/feature/masked_scatter_readme
