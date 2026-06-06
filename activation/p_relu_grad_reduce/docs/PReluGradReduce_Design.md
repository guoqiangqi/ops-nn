# PReluGradReduce 算子设计文档

## 1 需求背景

### 1.1 需求来源

基于 PReLU（Parametric ReLU）激活函数的反向传播计算需求，对 updates 张量执行 ReduceSum 操作，计算 weight 梯度 da。参考历史 TBE 版本实现，使用 Ascend C 编程语言进行优化。

### 1.2 背景介绍

#### 1.2.1 PReluGradReduce 算子实现优化

基于 PReluGradReduce 算子历史 TBE 版本使用 Ascend C 编程语言进行优化，利用 atvoss/reduce DAG 框架实现高效的归约计算。

PReluGradReduce 算子实现路径为：`activation/p_relu_grad_reduce/`

#### 1.2.2 PReluGradReduce 算子现状分析

通过对 PReluGradReduce 算子 TBE 版本的功能分析，当前 Ascend C 版本已基于 atvoss/reduce DAG 框架完成 ascend950（arch35）实现。当前 ATLAS A2（ascend910b/arch22）训练系列产品需要补充支持。

Ascend C 实现的功能如下：
- grads、features、weights、updates 输入支持 float16、float32、bfloat16 三种格式
- da 输出支持 float16、float32、bfloat16 三种格式
- 使用 ReduceSum 对 updates 做归约计算得到 da
- 基于 `ReduceSch` + `PreluGradReduceDag` 模板框架实现

Ascend C 实现的 DAG 计算流程如下：

```
GM input → CopyIn<T> → Cast<T→PromoteT> → ReduceSumOp<PromoteT> → Cast<PromoteT→T> → CopyOut<T> → GM output
```

PromoteT 类型映射：
- half → float
- float → float
- bfloat16 → float

TBE 版本实现参考路径：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl`

## 2 需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

| 模块 | 说明 |
| :--- | :--- |
| op_host | 算子定义注册、tiling 策略 |
| op_kernel | Ascend C kernel 入口、DAG 定义 |
| config/binary | 各 SOC 二进制配置 |

适配 Aclnn 接口和图模式调用。

### 2.3 需求模块设计

#### 2.3.1 算子原型

**原型设计**

| 名称 | 类别 | dtype | format | shape | 介绍 |
| :--- | :--- | :--- | :----- | :---- | :--- |
| grads | 输入 | fp16/fp32/bf16 | ND | all | prelu 正向输出反向传播的梯度 |
| features | 输入 | fp16/fp32/bf16 | ND | all | prelu 正向的输入 features |
| weights | 输入 | fp16/fp32/bf16 | ND | all | prelu 正向的输入 weights (weight 维度) |
| updates | 输入 | fp16/fp32/bf16 | ND | all | weight 梯度计算的中间结果 |
| da | 输出 | fp16/fp32/bf16 | ND | 同 updates | weight 的梯度 |

#### 2.3.2 相关约束

Atlas A2 训练系列产品支持 float16、float32、bfloat16 数据类型。
Ascend 950PR 支持 float16、float32、bfloat16 数据类型。

## 3 需求详细设计

### 3.1 使能方式

| 上层框架 | 勾选 |
| :------- | :--: |
| TF 训练/推理 | |
| Pytorch 训练/推理 | |
| ATC 推理 | √ |
| Aclnn 直调 | √ |
| OPAT 调优 | |
| SGAT 子图切分 | |

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

Tiling 策略基于 `atvoss/reduce` 框架的 `Tiling4ReduceOp` 模板实现，自动完成分块参数计算。

**Reduce axes 计算**（`GetPreluGradReduceAxes`）：

根据 features 和 weights 的 shape 确定归约轴：
1. 当 weights 为标量（shape size == 1）时，对所有 feature 维度做归约
2. 当 weight 维度数比 feature 少 1 且 weight 维度数 > 1 时，对 batch 维度和 weight 为 1 的维度做归约
3. 其他情况：除第一个维度外的所有维度做归约

**Tiling key 生成**：

通过 `GEN_REDUCE_TILING_KEY` 宏将 `{patternID, loopARCount, loopInnerARCount}` 编码为 uint64_t tiling key，Kernel 侧根据 tiling key 选择不同的 pattern 变体。

**硬件适配**（`TilingPrepare4PreluGradReduce`）：

通过 `PlatformAscendC` 查询硬件信息：
- vectorCoreNum：AI Vector Core 数量
- ubSize：UB 内存大小
- cacheLineSize：缓存行大小
- ubBlockSize：UB 块大小
- vRegSize：向量寄存器大小

**数据类型分发**（`DoTiling`）：

根据输入数据类型分派到不同的 DAG 模板：
- SIZE8（int64）：`PreluGradReduceDag<int64_t, int64_t>`
- SIZE4（float32）：`PreluGradReduceDag<float, float>`
- SIZE2（float16/bfloat16）：`PreluGradReduceDag<half, float>`

#### 3.2.2 Kernel 侧设计

基于 `ReduceSch` 模板框架，分 Init 和 Process 两个阶段。

**DAG 定义**（`PreluGradReduceDag`）：

```cpp
using OpCopyIn0 = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
using Cast0 = Bind<Vec::Cast<PromteT, T, 0>, OpCopyIn0>;
using ReduceOp0 = Bind<Vec::ReduceSumOp<PromteT>, Cast0>;
using Cast1 = Bind<Vec::Cast<T, PromteT, 1>, ReduceOp0>;
using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, Cast1>;
using Outputs = Elems<OpCopyOut>;
using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
using OpDag = DAGSch<Outputs, void, MemCfg>;
```

DAG 计算流程：
1. `CopyIn<T>`：将 updates 数据从 GM 搬入 L2
2. `Cast<T→PromoteT>`：将数据类型提升（half→float, bfloat16→float 等）
3. `ReduceSumOp<PromoteT>`：在提升类型上执行 ReduceSum
4. `Cast<PromoteT→T>`：将结果转换回原始类型
5. `CopyOut<T>`：将 da 结果从 L2 搬出到 GM

**Kernel 入口**：

通过 `__global__ __aicore__ void prelu_grad_reduce` 函数注册，使用 `REGISTER_TILING_DEFAULT(ReduceOpTilingData)` 和 `GET_TILING_DATA_WITH_STRUCT` 获取 tiling 数据。

`ReduceSch<REDUCE_TPL_VALUE, OpDag>` 模板自动完成 Init 初始化（Pipe 创建、buffer 分配）和 Process（多核任务切分、数据流调度）。

**多核切分策略**：

`ReduceSch` 框架根据 tiling 数据中的 `patternID`、`loopARCount`、`loopInnerARCount` 自动确定每个核心处理的数据范围，实现多核并行归约。

### 3.3 支持硬件

| 芯片版本 | 涉及勾选 |
| :------- | :------: |
| Atlas 800I/T A2（ascend910b） | √ |
| Ascend 950PR（ascend950） | √ |

### 3.4 算子约束限制

- 所有输入和输出必须为 ND 格式
- 输入 updates 的 shape 与 grads/features/weights 经前向计算得到的 updates shape 一致
- da 输出 shape 与 weights shape 一致

## 4 特性交叉分析

无。

## 5 可维可测分析

### 5.1 精度标准 / 性能标准

| 验收标准 | 描述 | 标准来源 |
| :------- | :--- | :------- |
| 精度标准 | 不低于 TBE 版本，满足 AscendOpTest 默认阈值 | 继承 TBE 精度标准 |
| 性能标准 | 不低于 TBE 版本的 95% | 继承 TBE 性能标准 |
| 小 shape 性能 | 10us 以下场景相差 3us 以内，需提供性能仿真图 | 差异化标准 |

### 5.2 兼容性分析

算子为新实现，不涉及向前兼容性问题。Ascend C 实现替换 TBE 实现，接口语义一致。
