# PReluGradUpdate 算子设计说明
## 需求背景（required）

### 需求来源

* 通过社区任务完成开源仓算子贡献的需求

### 背景介绍
#### 算子功能
计算prelu反向传播，计算公式为：
$$
dx =
\begin{cases}
grads, & features > 0 \\
weight \times grads, & features \le 0
\end{cases}
$$

$$
update =
\begin{cases}
0, & features > 0 \\
features \times grads, & features \le 0
\end{cases}
$$

### PReluGradUpdate算子实现优化
* kernel实现：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/prelu_grad_update.py
* 算子信息库：/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json

### PReluGradUpdate 算子现状分析
* 通过对当前 TBE 版本实现的代码分析，可归纳出如下现状：
    * 支持数据类型 `float16`、`float32`、`bfloat16`，且三个输入 dtype 必须一致。
    * `grads`、`features` 支持 `ND`、`NCHW`、`NC1HWC0` 格式。
    * `weights` 会根据输入形状和格式被改写为可广播形态，兼容单值权重、按 channel 权重以及 `NC1HWC0` 打包后的权重形式。
    * `op_select_format` 会根据 `weights` 原始 shape 和平台 BF16 能力动态生成支持的 dtype/format 组合。
    * 在 `v200` 及以上平台使用 `vcmp + vsel` 构造正负分支掩码；旧路径使用 `vmins/vmaxs/vmuls/vadds/vabs` 组合模拟掩码。
    * 对 `float16`、`bfloat16` 输入，若平台支持，则先转 `float32` 计算以提高数值稳定性，最终再转回原 dtype。

* 整体实现流程如下图所示
![PReluGradUpdate Tbe flow](./docs/prelu_grad_update_flow.svg)

## 需求分析

### 外部组件依赖

不涉及额外外部组件依赖。

### 内部适配模块

适配Aclnn接口调用。

### 需求模块设计

#### 算子原型

| 名称 | 类别 | dtype | format | shape | 介绍 |
| --- | --- | --- | --- | --- | --- |
| grads | 输入 | float16 / float32 / bfloat16 | ND | all | PReLU 反向传播输入梯度 |
| features | 输入 | float16 / float32 / bfloat16 | ND | all | PReLU 前向输入特征 |
| weights | 输入 | float16 / float32 / bfloat16 | ND | all| PReLU 负半轴斜率参数 |
| dx | 输出 | float16 / float32 / bfloat16 | ND | 同输入| `features` 的梯度 |
| update | 输出 | float16 / float32 / bfloat16 | ND | 同输入 | `weight` 梯度的逐元素中间结果 |

相关约束如下：

* 三个输入的shape需保持一致（开发任务中提及：暂无需支持 int64、double 数据类型，暂无需支持广播操作）

## 需求详细设计

### 使能方式

| 上层框架 | 涉及的框架勾选 |
| --- | --- |
| TF 训练/推理 |  |
| Pytorch 训练/推理 |  |
| ATC 推理 | √  |
| Aclnn 直调 | √  |
| OPAT 调优 |  |
| SGAT 子图切分 |  |

### 需求总体设计

#### host 侧设计

* tiling策略：
    * 任务均分：coreNum 根据输入长度和块大小动态调整，确保每个核心处理的数据块数均匀。
    * 批量搬运：tailTileLength 和 formerTileLength 计算单次搬运的数据量，通过 tailTileNum 和 formerTileNum 确定小核/大核的搬运次数，将多次搬运合并为批量操作，减少冗余开销。尾块的处理逻辑确保不完整块也能被合并到计算流程中，避免数据碎片。
* 分核策略
    * 优先使用满核的原则。
    * 如果核间能均分，可视作无大小核区分，大核小核数据块一致；
    * 如果核间不能均分，需要将余出的数据块分配到前几个核上。

* 输入数据大小计算：通过GetInputShape和GetDataTypeLength函数获取输入数据的大小和类型长度，计算出输入数据的总字节数。

* UB内存大小和核心数量获取：通过平台信息获取UB内存大小和核心数量，并根据这些信息调整核心数量。数据分块和内存优化策略
充分使用UB空间的原则。需要考虑不同硬件的UB大小不同、是否开启double buffer、kernel侧API实现过程中是否需要临时数据的储存，综合考虑单核内切分的大小。
* UB内存大小获取：通过GetCoreMemSize函数获取UB内存的大小，用于后续的数据切分计算。

* Tile块计算：根据UB内存大小和预定义的BLOCK_SIZE及BUFFER_NUM，计算出每个Tile块的数据数量。

* 数据切分：将输入数据按照计算出的Tile块大小进行切分，计算出每个core需要处理的数据块数量和最后一个block的剩余数据量。

* 设置切分参数：将计算出的切分参数（如每个core的数据量、Tile块大小等）设置到RsqrtGradTilingData对象中。
* tiling key设计：无

这些策略确保了数据在多个核心之间的均匀分布，并且在单个核心内进行了合理的切分，以提高并行处理的效率。

#### kernel 侧设计
进行Init和Process两个阶段，其中Process包括数据搬入（CopyIn）、计算（Compute）、搬出（CopyOut）三个阶段。
1. 以host测计算的相关tiling参数作为kernel侧连续数据得搬入、计算、搬出长度
2. 对输入张量的数据类型进行判断，如果是float16和bfloat16的数据，先用Cast API将其转化为float32的数据类型
3. 使用AscendC::Compare、AscendC::Select构造用来计算结果的中间张量，例如res_dx， res_dx中的每一个数据与当前计算所用到的feature张量相对应，如果feature张量中的其中一个数据小于0，那么res_dx对应的数据为对应的weight，否则为0。res_updata同理。
4. 最终结果计算,逐元素结果分别为：
   * `dx = res_dx * grads`
   * `update = res_update * grads`
5. 输出回写  
   `dx` 和 `update` 最终会根据原始 dtype 做 cast 或 round。  
   其中 `update` 会先补一条与 `dx` 对齐的零加法链路，再转回原 dtype。
6. 用到的API有DataCopy、DataCopyPad、Compare、Select、Mul、Add
#### AscendC kernel 侧流程图

说明：为与算子公式保持一致，图中的 `res_dx` 和 `res_update` 表示逐元素计算系数，其中 `res_dx` 在 `features > 0` 时取 `1`、否则取 `weight`；`res_update` 在 `features > 0` 时取 `0`、否则取 `features`。

![PReluGradUpdate AscendC kernel flow](./docs/prelu_grad_update_kernel_flow.svg)

### 3.3 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
|Atlas A2 训练系列产品 | √ |


### 3.4 算子约束限制

不支持广播

## 特性交叉分析、可维可测分析

 精度标准 / 性能标准

| 验收标准 | 描述（不涉及说明原因） | 标准来源 |
| --- | --- | --- |
| 精度标准 | 与当前 `prelu_grad_update.py` 的 TBE 实现保持一致| 现有 TBE 实现 |
| 性能标准 | 不低于当前TBE 实现 | 现有 TBE 实现 |

### 兼容性分析

新算子，不涉及兼容性分析
