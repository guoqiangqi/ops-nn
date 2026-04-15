# 【社区任务】ScatterAdd算子设计文档

## 一、 需求背景

### 1.1 需求来源

通过社区任务完成开源算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 ScatterAdd 算子实现优化

基于 ScatterAdd 算子历史 TBE 版本，使用 Ascend C 编程语言进行重构与性能优化。

- **TBE 算子源码获取路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/scatter_add.py`
- **算子信息库路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json`
- **Aclnn 接口适配**：参考社区规范，本项目计划复制仓内已有的 `aclnn_scatter_add` 接口源码的 `op_api` 目录到本算子目录下，修改 `CMakeLists.txt` 中的编译选项为 `aclnn_exclude`，并重新编译部署 `experimental/index/scatter_add`，以确保能使用手写 aclnn 接口调用自定义算子。

#### 1.2.2 ScatterAdd 算子现状分析

通过对 ScatterAdd 算子 TBE 版本的源码及配置分析，当前现状如下：

1. **数据类型与格式支持**：`var` 和 `updates` 支持 `float16`、`float32`、`int32` 三种数据类型，`indices` 支持 `int32`、`int64` 数据类型。**数据格式均支持 ND**。输出 `var_out` 与 `var` 类型保持一致。

2. **核心逻辑**：将 `updates` 中的值累加到全局 `var` 张量中由 `indices` 指定的对应位置上。具体数学表达式为：`var[indices[i]] += updates[i]`。

3. **TBE 算子实现流程描述**：

   TBE 版本中，根据输入数据类型的不同以及硬件是否支持原子加，拆分了多达 17 个冗长的逻辑分支（Mode 1 - 17）。其核心流程是通过 `DataCopy` 将 `indices` 搬入 UB，解析索引后，将对应的 `updates` 搬入 UB。在 `float32` 等支持原子加的场景下，依赖硬件的原子加特性防止写踩踏；在不支持的场景下，则进行复杂的软同步和分块累加。

**TBE版本整体流程图如下：**

```mermaid
graph TD
    A[Input: var, indices, updates] --> B{检查dtype与原子加支持}
    B -->|支持Atomic| C[Mode 1-5, 16-17: 启用硬件Atomic Add分支]
    B -->|不支持Atomic| D[Mode 6-15: 复杂切分与软同步分支]
    C --> E[DataCopy: 搬入 indices]
    E --> F[DataCopy: 搬入 updates]
    F --> G[执行 vec_add 或直接触发 atomic_add]
    G --> H[回写/更新至 Global Memory]
    D --> H
    H --> I[Return var_out]
```

## 二、 需求分析

### 2.1 外部组件依赖

本项目不涉及特殊的外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用。根据社区常见问题解答指导，复用开源仓内已有的 aclnn 接口源码。

### 2.3 需求模块设计

#### 2.3.1 Ascend C 算子原型

| **名称** | **类别** | **dtype**             | **format** | **shape** | **介绍**             |
| -------- | -------- | --------------------- | ---------- | --------- | -------------------- |
| var      | 输入     | float16/float32/int32 | ND         | all       | 被更新的全局变量张量 |
| indices  | 输入     | int32                 | ND         | all       | 索引张量             |
| updates  | 输入     | float16/float32/int32 | ND         | all       | 提供更新值的张量     |
| var_out  | 输出     | float16/float32/int32 | ND         | 同 var    | 更新后的输出张量     |

#### 2.3.2 Ascend C 算子相关约束

1. 依据任务书要求，暂无需支持 `int64`、`double` 数据类型。
2. 暂无需支持广播（Broadcast）操作。
3. `updates` 的数据类型及 shape 必须与操作逻辑匹配，且 dtype 需与 `var` 保持一致。

## 三、 需求详细设计

### 3.1 使能方式

| **上层框架**     | **涉及的框架勾选** |
| ---------------- | ------------------ |
| TF训练/推理      |                    |
| Pytorch训练/推理 |                    |
| ATC推理          | √                  |
| Aclnn直调        | √                  |
| OPAT调优         |                    |
| SGAT子图切分     |                    |

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

**3.2.1.1 分核策略**

遵循**优先使用满核**的原则。由于本算子不涉及广播，计算过程可将输入视为一维向量。切分基准设定为 `indices` 张量的总元素个数（`N_indices`）。

获取当前硬件可用的核心数（`N_core`）。如果 `N_indices` 能被 `N_core` 整除，则视作无大小核区分，各核分配的数据块一致；若不能均分，则计算出余出的数据尾块，将其均匀分配给前几个核（大核），剩余核（小核）处理常规数据量，确保所有可用核满载参与计算。

**3.2.1.2 数据分块和内存优化策略**

遵循**充分使用 UB 空间**的原则，需计算单次循环能处理的最大元素个数，并严格遵守 32 Bytes 内存对齐规范。

**参数定义：**

- `N_indices`：`indices` 的总元素个数。
- `N_core`：参与计算的 AI Core 数量。
- `S_ub`：单核可用于数据搬运的 UB 内存总大小（单位：Bytes）。**为掩盖数据搬运延迟，设计中将开启 Double Buffer（双缓冲）。**
- `S_indices_type`：`indices` 数据类型的字节数（int32 为 4）。
- `S_var_type`：`var` 和 `updates` 数据类型的字节数。

**计算公式：**

1. **核间数据分配（Core Tiling）**：
   - 每个 Core 基础处理的 indices 个数：`N_base = floor(N_indices / N_core)`
   - 不能均分的尾部个数：`N_tail = N_indices % N_core`。前 `N_tail` 个核（大核）分配 `N_base + 1` 个元素，其余核分配 `N_base` 个元素。
2. **核内 UB 空间分配（UB Tiling）**：
   - 由于 UB 中需同时容纳搬入的 `indices` 和 `updates` 片段，单次最大处理个数 `L_max` 计算如下： `L_max = floor((S_ub / 2) / (S_indices_type + S_var_type))`
3. **32 Bytes 内存对齐规则**：
   - 依据 Ascend C 规范，搬运数据需满足 32 Bytes 对齐。对齐所需的基础元素个数：`N_align = 32 / S_var_type`
   - 最终单次 Tile 处理的对齐元素个数：`L_tile = floor(L_max / N_align) * N_align`
   - 不足 `L_tile` 的极小尾块（Tail）在单核计算的最后一次循环中单独作为小块处理。

**3.2.1.3 TilingKey 规划策略**

本算子暂无需支持广播操作，且核心计算逻辑均统一使用 Ascend C 底层硬件的原子加特性（`SetAtomicAdd`）。不同数据类型（fp16/fp32/int32）的内存搬运和累加流程在物理执行层面高度一致，仅在 C++ 模板实例化时存在类型差异，不产生宏观执行流的分支。

因此，为降低 Host 与 Device 侧的交互开销，**本算子无需感知复杂的 Host 侧状态，统一规划 `tilingKey = 0` 即可覆盖所有泛化场景。**

#### 3.2.2 Kernel 侧设计

**3.2.2.1 Kernel 侧实现描述**

算子执行分为 `Init` 和 `Process` 两个基础阶段。在 `Process` 阶段，采用 `CopyIn -> Compute -> CopyOut` 的流水线矢量编程范式。

- **CopyIn 阶段**：根据 Host 侧传入的 Tiling 参数，计算 Global 内存偏移量，使用 `DataCopy` 将对应片段的 `indices` 和 `updates` 从 Global Memory 搬运到 Local Memory (UB) 中。
- **Compute 阶段 (核心设计)**：为彻底解决多核并发写入 `var` 全局内存同一位置时导致的数据踩踏冲突，**本设计强依赖并开启硬件原子加特性**。解析出 UB 中的索引后，调用 Ascend C 的 `SetAtomicAdd(true)` 接口开启原子加。随后，通过特定的内存操作指令将 `updates` 直接累加至 `var` 的目标位置，操作完成后调用 `SetAtomicAdd(false)` 关闭原子加。
- **CopyOut 阶段**：由于原子加直接作用于 Global Memory 上的 `var` 张量，属于原地更新（In-place update），因此无需再将结果从 UB 显式搬运回 Global Memory。

**3.2.2.2 Ascend C 实现流程图**

```mermaid
graph TD
    A[Start: 获取 Tiling 参数] --> B[计算当前 Core 的数据偏移与长度]
    B --> C[Loop: 单核内数据分块循环]
    C --> D[CopyIn: 将 indices 和 updates 搬入 UB]
    D --> E[调用 AscendC::SetAtomicAdd true]
    E --> F[Compute: 遍历索引, 将 updates 累加至 Global Memory 的 var 中]
    F --> G[调用 AscendC::SetAtomicAdd false]
    G --> H{判断单核循环是否结束}
    H -->|否| C
    H -->|是| I[End]
```

**3.2.2.3 Ascend C 实现流程图与 TBE 流程图存在的差异点和原因**

- **差异点**：TBE 版本为了兼容旧硬件对不同数据类型原子加支持不完善的情况，设计了十余种复杂的逻辑分支；而 Ascend C 版本流程大幅简化，全场景统一采用“原子加”策略，且去除了冗余的软同步控制流。
- **原因**：Ascend C 目标硬件（Atlas A2 系列）对原子加的底层支持非常完善，全面覆盖了 fp16、fp32 和 int32。统一使用硬件原生的原子加特性，可以极其高效地解决多核写冲突，避免了 TBE 时代的“历史包袱”，从而大幅精简代码结构并确保性能达标。

### 3.3 支持硬件

| **支持的芯片版本**        | **涉及勾选** |
| ------------------------- | ------------ |
| 香橙派OrangePi AIpro      |              |
| Atlas 200I/500 A2推理产品 |              |
| Atlas 800I/T A2           | √            |

### 3.4 算子约束限制

1. 仅支持 Atlas A2 训练系列产品。
2. 仅支持 `float16`、`float32`、`int32` 数据类型，暂不支持 `int64`、`double`。
3. 暂不支持广播（Broadcast）操作。

## 四、 特性交叉分析

不涉及。

## 五、 可维可测分析

### 5.1 精度标准/性能标准

| **验收标准** | **描述(不涉及说明原因)**                                     | **标准来源**                 |
| ------------ | ------------------------------------------------------------ | ---------------------------- |
| 精度标准     | 需满足 AscendOpTest 工具默认阈值，不低于 TBE 版本            | 《ScatterAdd算子开发任务书》 |
| 性能标准     | 所有核计算场景下性能不低于原 TBE 算子的 95%，算子整体性能与原 TBE 算子持平 | 《ScatterAdd算子开发任务书》 |

### 5.2 兼容性分析

新算子使用 Ascend C 重写，需确保原有调用接口（Aclnn）的参数高度兼容。本项目复用仓内已有的 `aclnn` 接口逻辑进行适配，对上层框架调用完全透明，不存在兼容性断裂风险。