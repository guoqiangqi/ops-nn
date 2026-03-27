# MaskedScatter 算子设计方案

## 一、需求背景

### 1.1 需求来源

MaskedScatter 算子是深度学习框架中高频使用的数据操作算子，核心语义为：根据布尔掩码张量 mask，将 updates 张量的元素按顺序散布到输入张量 x 中 mask 为 True 的位置，最终返回更新后的张量。该算子广泛应用于条件赋值、数据筛选、掩码更新等深度学习场景。

本方案基于昇腾算子开源仓开发要求，参考昇腾版本内置 MaskedScatter 算子的 TBE 实现，基于 Ascend C 编程语言完成功能一致的算子开发，适配 Atlas A2 训练系列硬件平台。

### 1.2 背景介绍

基于 MaskedScatter 算子历史 TBE 版本，使用 Ascend C 编程语言进行优化实现，保证算子功能、精度与原 TBE 版本完全对齐，性能满足验收要求，最终合入昇腾算子开源仓。

### 1.3 算子现状分析

#### TBE 版本支持能力

通过对 MaskedScatter 算子 TBE 版本的功能分析，当前支持的能力如下：

- **支持的数据类型**：
  - x/updates/y：float、float16、int8、uint8、int16、int32、bfloat16
  - mask：bool

- **支持的数据格式**：ND（任意维度格式）
- **支持的张量维度**：1-8 维

#### 算子语义约束

- 输入 x 与 mask 的 shape 必须完全一致，不支持广播操作
- 输入 updates 的元素总数，必须等于 mask 中值为 True 的元素总数
- 输出 y 与输入 x 的 shape、dtype 完全一致
- 实现算子泛化功能，满足各类合法输入场景的计算需求，适配泛化数据验收要求

#### TBE 版本整体执行流程

```mermaid
flowchart TD
    A[开始] --> B[Init 初始化阶段]
    B --> C[获取多核并行参数]
    C --> D[计算 Tiling 分块参数]
    D --> E[初始化全局张量]
    E --> F[初始化流水队列]
    F --> G[Process 阶段]
    G --> H{Tile 循环}
    H -->|i &lt; tileNum| I[设置当前 Tile 处理数据量]
    I --> J[CopyIn 阶段]
    J --> K[计算 GM 内存偏移]
    K --> L[分配 UB 内存]
    L --> M[搬运数据 GM→UB]
    M --> N[数据压入输入队列]
    N --> O[Compute 阶段]
    O --> P[从输入队列取数据]
    P --> Q[分配输出 UB 内存]
    Q --> R[数据类型预处理]
    R --> S[掩码匹配与赋值计算]
    S --> T[输出数据类型转换]
    T --> U[结果压入输出队列]
    U --> V[释放输入 UB 内存]
    V --> W[CopyOut 阶段]
    W --> X[从输出队列取结果]
    X --> Y[搬运数据 UB→GM]
    Y --> Z[释放输出 UB 内存]
    Z --> AA{继续循环}
    AA -->|是| H
    AA -->|否| AB[结束]
```

#### 各阶段核心逻辑

**CopyIn 阶段**：负责将全局内存 GM 中的输入张量（x、mask、updates），按当前 Tile 的分块偏移，搬运到片上 UB 内存中，并压入流水队列，为 Compute 阶段提供数据。

**Compute 阶段**：从输入队列取出数据，在 UB 内存中完成掩码匹配与元素赋值的核心计算，完成后将结果压入输出队列，释放输入内存。

**CopyOut 阶段**：从输出队列取出计算结果，将数据从 UB 内存搬运回 GM 全局内存，释放输出内存，完成当前 Tile 的处理。

---

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，与原 TBE 算子接口完全对齐。

---

## 三、需求模块设计

### 3.1 算子原型

| 参数名 | 类别 | dtype | format | shape | 介绍 |
|--------|------|-------|--------|-------|------|
| x | 输入 | float/float16/int8/uint8/int16/int32/bfloat16 | ND | all | 待更新的输入张量，输出张量的初始值来自该张量 |
| mask | 输入 | bool | ND | 同 x | 布尔掩码张量，shape 必须与 x 完全一致，值为 True 的位置会被 updates 的元素更新 |
| updates | 输入 | 同 x | ND | all | 用于散布更新的张量，其元素总数必须等于 mask 中值为 True 的元素个数 |
| y | 输出 | 同 x | ND | 同 x | 输出张量，shape、dtype 与 x 完全一致，mask 为 True 的位置被 updates 的元素替换 |

### 3.2 输出相关约束

**支持硬件**：
- Atlas A2 训练系列产品

**支持的数据类型**：
- x/updates/y：float、float16、int8、uint8、int16、int32、bfloat16
- mask：bool

**张量维度约束**：支持 1-8 维 ND 格式张量

**Shape 约束**：
- x 与 mask 的 shape 必须完全一致
- 输出 y 与 x 的 shape、dtype 完全一致

**广播约束**：不支持广播，所有输入张量不进行自动广播处理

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

**Tiling 策略**：

MaskedScatter 的 Tiling 分块需要考虑 mask 的分块处理、updates 的元素索引匹配，保证多核任务均分，无数据碎片。核心参数计算包括：

- **单核心处理数据量**：coreDataNum = totalElements / coreNum
- **Tile 分块数**：tileNum = ceil(coreDataNum / tileSize)
- **尾块数据量**：tailDataNum = coreDataNum % tileSize
- **GM 偏移计算**：gmOffset = blockIdx * coreDataNum + tileIdx * tileSize

**Tiling Key 规划**：

tilingkey 固定为 0，无需分支，kernel 侧运行时处理所有数据规模，适配泛化输入场景。

#### 4.2.2 Kernel 侧设计

**Init 阶段**：
1. 获取多核并行参数：blockIdx、blockNum
2. 计算 Tiling 分块参数：coreDataNum、tileNum、tailDataNum
3. 从 Tiling 数据读取维度、数据类型等信息
4. 初始化 GlobalTensor（全局内存 GM 的输入/输出张量）
5. 初始化流水队列 pipe.InitBuffer，配置输入/输出队列

**数据格式处理**：

本算子仅支持 ND（任意维度）格式，处理逻辑如下：

1. **ND 格式特性**：
   - ND 格式表示张量在内存中按行优先连续存储
   - 无需格式转换，直接按内存偏移访问元素
   - 支持 1-8 维张量，维度信息通过 Tiling 参数传递

2. **多维张量扁平化处理**：
   - 将 N 维张量视为一维连续内存（按行优先顺序）
   - Tiling 分块基于元素总数（totalElements）进行，与具体维度无关
   - Kernel 侧按元素索引处理，无需感知原始维度结构

3. **内存访问方式**：
   - 输入 x、mask、输出 y：按相同的元素索引访问（shape 必须一致）
   - updates：按 mask 中 True 的顺序依次取值
   - 通过 GM 偏移 + Tile 偏移 + 元素索引计算最终内存地址

4. **维度信息处理**：
   - Host 侧 Tiling 阶段：计算 totalElements，传递给 Kernel
   - Kernel 侧：无需解析维度，仅按元素索引遍历
   - 输出 y 的 shape 由 InferShape 保证与 x 一致

**Process 阶段（核心循环）**：

```mermaid
flowchart TD
    A[for i in range tileNum] --> B{i &lt; tileNum}
    B -->|否| C[循环结束]
    B -->|是| D[设置 processDataNum]
    D --> E[CopyIn 阶段]
    E --> F[Compute 阶段]
    F --> G[CopyOut 阶段]
    G --> H[循环继续]
    H --> A
```

**CopyIn 阶段**：
1. 计算当前 Tile 的 GM 内存偏移索引
2. AllocTensor 分配 UB 片上内存
3. DataCopy 将输入张量从 GM 搬运到 UB
4. EnQueue 将数据压入输入流水队列

**Compute 阶段**：
1. DeQueue 从输入队列取出待计算数据
2. AllocTensor 分配输出张量的 UB 内存
3. 数据类型预处理：float16/int8/uint8 转 float32 高精度计算
4. 核心算子逻辑：向量化掩码匹配与元素赋值
5. 输出数据类型转换：计算完成后转回原输入数据类型
6. EnQueue 将计算结果压入输出流水队列
7. FreeTensor 释放输入张量的 UB 内存

**CopyOut 阶段**：
1. DeQueue 从输出队列取出计算结果
2. DataCopy 将结果从 UB 搬运到 GM 全局内存
3. FreeTensor 释放输出张量的 UB 内存

---

## 五、支持硬件

| 芯片版本 | 是否支持 |
|----------|:--------:|
| Atlas A2 训练系列产品 | **√** |

---

## 六、算子约束

- **不支持广播**：所有输入张量不进行自动广播处理，输入 shape 不一致直接报错
- **Shape 一致性**：x 与 mask 的 shape 必须完全一致
- **元素数量匹配**：updates 的元素总数必须等于 mask 中 True 的元素个数
- **输出一致性**：输出 y 与 x 的 shape、dtype 完全一致
- **泛化支持**：支持所有合法输入场景，适配泛化数据验收要求

---

## 七、特性交叉分析

### 7.1 可维可测分析

- 提供完整的单元测试用例，覆盖常规场景、边界场景、泛化输入场景等所有功能场景
- 支持所有指定数据类型、合法 shape 的测试验证
- 提供配套的性能测试工具与精度验证脚本

### 7.2 精度标准/性能标准

| 验收标准 | 描述 |
|----------|------|
| 精度标准 | 严格符合 AscendOpTest 工具默认阈值，具体为：float32 最大绝对误差 ≤ 1e-5，float16 最大绝对误差 ≤ 1e-3，整数类型精确计算 |
| 性能标准 | 1. 所有核参与计算场景下，性能不低于原 TBE 算子的 95%，算子整体性能与原 TBE 实现算子持平；2. 针对 10us 以下的小 shape 场景，若存在 3us 以内的差值，将提供性能仿真图和分析结论，证明 Ascend C 实现与 TBE 完全一致或优于 TBE 实现 |

### 7.3 兼容性分析

新算子实现，与原 TBE 算子接口、功能完全对齐，不涉及兼容性问题。

---

## 八、版本信息

| 项目 | 版本 |
|------|------|
| 算子版本 | v1.0 |
| CANN 版本 | 算子开源仓指定版本 |
| 目标硬件 | Atlas A2 训练系列产品 |
| 开发语言 | Ascend C |

---

## 九、代码仓库

**上游开源仓地址**：https://gitcode.com/cann/ops-nn

**个人开发仓地址（fork 自上游开源仓）**：https://gitcode.com/gcw_3bzf0JPe/ops-nn/tree/feature/masked_scatter_readme

---

## 十、交付件说明

本设计文档为验收交付件之一，配套交付件包含：

- 算子工程完整代码
- 多组 aclnn 调用测试代码
- 全场景测试用例文档
- 测试自验证报告（含测试执行日志、精度/性能验证截图）
- 算子 README 使用文档
