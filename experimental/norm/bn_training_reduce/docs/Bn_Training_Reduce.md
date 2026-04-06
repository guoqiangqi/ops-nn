# BnTrainingReduce算子设计方案

## 一、需求背景

### 1.1 需求来源

通过社区任务完成开源仓算子贡献的需求。

### 1.2 背景介绍

#### 1.2.1 BnTrainingReduce算子实现优化

基于 BnTrainingReduce 算子历史 TBE 版本，使用 Ascend C 编程语言进行优化。
BnTrainingReduce算子（TBE）原型路径、kernel路径和算子信息库路径：

1. kernel 实现路径：
	- /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/bn_training_reduce.py
2. 算子原型路径：
	- /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/reduce_ops.h
3. 算子信息库路径：
	- /usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info-legacy.json


#### 1.2.2 BnTrainingReduce算子现状分析

##### 1.2.2.1 TBE算子支持的数据类型和数据格式

###### 1）数据类型（dtype）

- 输入 x：float16、float32、bfloat16  
- 输出 sum、squareSum：固定 float32  

###### 2）数据格式（format）

TBE 动态实现支持的输入布局包含：

- NCHW
- NHWC
- NCDHW
- NC1HWC0
- NDC1HWC0

输出 sum、squareSum 为 ND，与输入数据的通道维保持一致。


##### 1.2.2.2 TBE算子实现描述

###### 1）功能定义

BNTrainingReduce 对输入 x 的非通道维进行规约，输出每个通道的 sum、squareSum。核心表达式为：


  $$
  sum_i = \sum_{n=0}^{N-1} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,i,h,w)}
  $$

  $$
  squareSum_i = \sum_{n=0}^{N-1} \sum_{h=0}^{H-1} \sum_{w=0}^{W-1} x_{(n,i,h,w)}^2
  $$

###### 2）实现逻辑

1. 先读取输入 dtype。
2. 当 dtype 为 float16 或 bfloat16 时，先转换到 float32；float32 则直接参与计算。
3. 计算：

```
square_x = x * x
```
4. 使用 tuple reduce 对 `[x, square_x]` 同步规约，得到 sum 与 squareSum。

规约轴按数据格式自动选择：

- NCHW / NC1HWC0：$\text{axis} = [0,2,3]$
- NHWC：$\text{axis} = [0,1,2]$
- NCDHW：$\text{axis} = [0,2,3,4]$
- NDC1HWC0：$\text{axis} = [0,1,3,4]$

完成调度与构建后生成对应 kernel。

###### 3）精度路径

- 低精度输入（fp16/bf16）统一转 fp32 规约  
- 输出固定 fp32，与算子原型定义一致  

##### 1.2.2.3 TBE算子实现流程图
![NCHW Tiling Data Processing-2026-04-04-161941.png](https://raw.gitcode.com/user-images/assets/9545652/174397fe-9c3b-4f02-9dea-5f0110e52042/NCHW_Tiling_Data_Processing-2026-04-04-161941.png 'NCHW Tiling Data Processing-2026-04-04-161941.png')

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

适配 Aclnn 接口和图模式调用，与原 TBE 算子接口完全对齐。


### 2.3 需求模块设计

#### 2.3.1 Ascend算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
|------|------|------|--------|-------|------|
| x | 输入 | fp16/fp32/bf16 | NCHW / NHWC / NCDHW / NC1HWC0 / NDC1HWC0 | NCHW:(N,C,H,W)；NHWC:(N,H,W,C)；NCDHW:(N,C,D,H,W)；NC1HWC0:(N,C1,H,W,C0)；NDC1HWC0:(N,D,C1,H,W,C0) | 表示需要求和的源数据张量 |
| sum | 输出 | fp32 | ND | 与 input_x 同秩，非通道维按 keepdims=True 规约为 1 | 表示求和的输出Tensor |
| squareSum | 输出 | fp32 | ND | 与 sum 完全一致 | 表示求平方和的输出Tensor |

规约轴（与 TBE dynamic 一致）：

- NCHW / NC1HWC0：$\text{axis} = [0,2,3]$
- NHWC：$\text{axis} = [0,1,2]$
- NCDHW：$\text{axis} = [0,2,3,4]$
- NDC1HWC0：$\text{axis} = [0,1,3,4]$

#### 2.3.2 Ascend算子相关约束

相对于tbe版本，暂无需支持 int64、double 数据类型，暂无需支持广播操作。

## 三、需求详细设计

### 3.1 使能方式

| 上层框架 | 是否支持 |
|----------|----------|
| TF训练/推理 | |
| Pytorch训练/推理 | |
| ATC推理 | |
| Aclnn直调 | √ |
| OPAT调优 | |
| SGAT子图切分 | |

### 3.2 需求总体设计

#### 3.2.1 host侧设计

#### 3.2.1.1 分核策略

BnTrainingReduce 的计算本质是“按通道统计，沿非通道维规约”。Host 侧分核优先遵循“按通道切核、满核优先、负载均衡”原则，减少跨核归并开销。

1. 规约轴确定

- NCHW/NC1HWC0：$\text{axis} = [0,2,3]$
- NHWC：$\text{axis} = [0,1,2]$
- NCDHW：$\text{axis} = [0,2,3,4]$
- NDC1HWC0：$\text{axis} = [0,1,3,4]$

2. 核心计算规模定义

- 设 R 为单通道规约长度（规约轴元素乘积）：

$$
R = \prod_{i\in\text{axis}} D_i
$$

- 设 C_{outer} 为可并行通道块数量：

$$
C_{\text{outer}}=\begin{cases}
C & \text{for NCHW/NHWC/NCDHW},\\
C_1 & \text{for NC1HWC0/NDC1HWC0}.
\end{cases}
$$

3. 核数选择：

- 设设备可用 AI Core 数为 CoreMax，则：

$$
\operatorname{CoreUsed}=\min(\operatorname{CoreMax},\;C_{\text{outer}})
$$

- 每核处理通道块数：

$$
q=\left\lfloor\frac{C_{\text{outer}}}{\text{CoreUsed}}\right\rfloor,\qquad r= C_{\text{outer}} \bmod \text{CoreUsed}
$$

前 $r$ 个核分配 $q+1$ 个通道块，其余分配 $q$ 个通道块。

#### 3.2.1.2 数据分块和内存优化策略（LocalMemory/UB）
Host 侧根据 LocalMemory（UB）容量计算单核 tile 大小，确保“可装入UB + 向量计算高效 + 尾块可处理”。

1. 数据类型与累加精度策略：

- 输入 fp16/bf16：计算前转 fp32
- 输入 fp32：直接计算
- 输出 sum/squareSum 固定 fp32

因此规约累计缓冲按 fp32 规划。

2. UB容量模型：

设：

- UBavail：单核可用UB字节数
- Bin：输入元素字节（fp16/bf16 为2，fp32 为4）
- $B_{acc} = 4$：累加字节
- kbuf：buffer系数（单缓冲取1，双缓冲取2）
- ktemp：临时系数

则单次 tile 元素数估算为：

$$
\operatorname{TileElem}=\left\lfloor\frac{\operatorname{UBavail}}{k_{\text{buf}}\times\bigl(B_{\text{in}}+k_{\text{temp}}\times B_{\text{acc}}\bigr)}\right\rfloor
$$

并按向量对齐粒度 Align 修正：

$$
\operatorname{TileElemAligned}=\left\lfloor\frac{\operatorname{TileElem}}{\operatorname{Align}}\right\rfloor\times\operatorname{Align}
$$

3. tile循环切分：

- 对单通道规约长度 R

$$
\operatorname{TileNum}=\left\lfloor\frac{R}{\operatorname{TileElemAligned}}\right\rfloor,\qquad \operatorname{Tail}=R\bmod\operatorname{TileElemAligned}
$$

- 前 $\text{TileNum}$ 次走标准 tile 流程；
- 当 $\text{Tail}>0$ 时走尾块流程，保证泛化 shape 完整覆盖。

4. LocalMemory优化策略：

- 大 shape 优先启用双缓冲（搬运/计算重叠）；
- 小 shape 场景可关闭双缓冲，降低流水调度开销；
- sum 与 squareSum 累加寄存器/UB 常驻，减少重复读写。

#### 3.2.1.3 tilingKey规划策略

Host 侧基于“格式族 + 是否cast + 规模档位”设置 tilingKey，Kernel 按 key 选择对应分支。

1. 一级划分：格式族
   - $\text{FormatGroup} = 0$：NCHW/NHWC/NCDHW
   - $\text{FormatGroup} = 1$：NC1HWC0/NDC1HWC0
2. 二级划分：dtype路径
   - $\text{CastFlag} = 0$：输入 fp32（无需 cast）
   - $\text{CastFlag} = 1$：输入 fp16/bf16（需 cast 到 fp32）
3. 三级划分：规模档位
   - $\text{SizeClass} = 0$：小规约长度（$R \le T_{\text{small}}$）
   - $\text{SizeClass} = 1$：大规约长度（$R > T_{\text{small}}$）
4. 示例编码规则

$$
\operatorname{TilingKey} = \operatorname{FormatGroup} \times 4 + \operatorname{CastFlag} \times 2 + \operatorname{SizeClass}
$$

5. 设置条件说明
   - $\text{FormatGroup}$ 由输入 format 决定；
   - $\text{CastFlag}$ 由输入 dtype 决定；
   - $\text{SizeClass}$ 由 $R$ 与阈值 $T_{\text{small}}$ 比较决定。


### 3.2.2 kernel侧设计

#### 3.2.2.1 kernel侧实现描述

Ascend C BnTrainingReduce kernel 采用 Init + Process 两阶段设计，Process 细分为 CopyIn / Compute / CopyOut 三段流水，语义与 TBE dynamic 实现保持一致（按格式选择规约轴、低精度转 fp32、同时输出 sum 与 squareSum）。

##### Init阶段

- 读取 Host 下发的 TilingData（格式类型、dtype类型、是否cast、分核范围、tile大小、尾块信息等）。
- 初始化 GlobalMemory 地址映射、LocalMemory（UB）队列与流水控制对象。
- 根据 tilingKey 选择对应 kernel 分支（格式族 + cast路径 + 规模档位）。

##### Process阶段

- 以“核处理通道块”为外层循环；以“tile切分规约长度”为内层循环。
- 每个通道块独立累计两个统计量：sum 和 squareSum（累计类型均为 fp32）。

##### CopyIn阶段

- 按 tileElem 从 GM 读取输入切片到 UB。
- 对 fp16/bf16 输入，进入 cast 路径，先转换到 fp32 缓冲；fp32 输入直接参与计算。

##### Compute阶段

- 计算 `x2 = x * x`。
- 对当前 tile 同步执行双路规约：

$$
\begin{aligned}
\operatorname{sum} &\leftarrow \operatorname{sum} + \operatorname{reduce}(x),\\
\operatorname{squareSum} &\leftarrow \operatorname{squareSum} + \operatorname{reduce}(x^2).
\end{aligned}
$$

- 对 tail 采用同语义尾块处理，保证结果完整。

##### CopyOut阶段

- 将每个通道块的 sum、squareSum（fp32）写回 GM。
- 输出结果与 TBE 语义一致：按通道统计的两路结果。



#### 3.2.2.2 AscendC实现流程图

![NCHW Tiling Data Processing-2026-04-04-165835.png](https://raw.gitcode.com/user-images/assets/9545652/ccac6c0a-a388-4e5f-a74d-a92c6d45ead7/NCHW_Tiling_Data_Processing-2026-04-04-165835.png 'NCHW Tiling Data Processing-2026-04-04-165835.png')


#### 3.2.2.3 与TBE差异

在“计算语义一致”的前提下，Ascend C 与 TBE 在工程实现机制上存在以下差异：
1. 调度生成方式不同
	- TBE：通过 classify + auto_schedule + build 自动调度生成执行计划。
	- Ascend C：通过 Host 显式 tiling + tilingKey 选择 kernel 分支。
	- 原因：Ascend C更强调可控的显式并行与可复用模板化实现。
2. 规约表达方式不同
	- TBE：使用 tuple_sum([x, x*x], axis, keepdims=True) 统一表达双输出规约。
	- Ascend C：在 kernel 中显式执行 x*x 与双路累计。
	- 原因：Ascend C需要显式组织 UB 流水、向量计算与写回阶段。
3. 分核/分片实现位置不同
	- TBE：由图模式分组与调度策略隐式完成分片映射。
	- Ascend C：由 Host 直接计算 core 分配与 tile 切分参数。
	- 原因：模板库需要稳定、可解释、可复用的分核策略与参数化能力。
4. 动态能力承载方式不同
	- TBE：在算子侧集成 unknown-rank/format 选择逻辑。
	- Ascend C：通过运行时 shape 解析与 tiling 参数化支持动态输入。
	- 原因：Ascend C模板库采用“运行时参数驱动”来提升复用性与可维护性。
5. 流程形态不同但结果一致
	- TBE流程更偏“算子图与调度描述”；
	- Ascend C流程更偏“内核流水与内存搬运控制”；
	- 两者在规约轴选择、低精度转fp32、sum/squareSum 输出语义上保持一致。

### 3.3 支持硬件
| 支持的芯片版本 | 涉及勾选 |
|----------|----------|
| 香橙派OrangePi AIpro | |
| Atlas 200I/500 A2推理产品 | |
| Atlas 800I/T A2 | |
| Atlas A2 训练系列产品 | √ |

### 3.4 算子约束限制

- 暂不支持 int64、double 数据类型；
- 暂不支持广播操作；
- 暂只支持“Atlas A2 训练系列产品”，其它平台可能会有精度问题。
 

## 四、特性交叉分析

## 五、可维可测分析

### 5.1 精度标准、性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
|------|------|--------|
| 精度标准 | 不低于TBE版本 | |
| 性能标准 | 不低于TBE版本 | |

### 5.2 兼容性分析

新算子，不涉及兼容性分析。