## 1. 背景与需求说明

### 1.1 任务背景

本任务要求参考 CANN 内置 LogSoftmaxGrad TBE 实现，在昇腾 NPU 上使用 Ascend C 编程语言实现功能等价的 LogSoftmaxGrad 自定义算子，并完成设计、开发与测试，最终提交到开源算子仓和通过华为验收。

核心要求包括：

* 功能与内置 TBE LogSoftmaxGrad 完全对齐；
* 支持与 TBE 相同的数据类型与数据格式（可暂不支持 `int64` 和 `double`）；
* 可暂不支持广播；
* 性能在“使用所有核进行计算”时，需达到内置 TBE 算子性能的 **95% 以上**；
* 算子需实现 **泛化功能**，支持动态形状 / 大小；
* 需提供设计文档、算子代码、README、自验证用例与报告，并通过华为评审。

### 1.2 算子功能概述

LogSoftmaxGrad 用于计算 LogSoftmax 的反向梯度。给定：

* 前向输出：$y = \text{log\_softmax}(x)$
* 反向梯度输入 $g_y = \frac{\partial L}{\partial y}$

算子输出：

* 输入梯度 $g_x = \frac{\partial L}{\partial x}$

该算子常用于分类网络的最后一层与交叉熵损失配合，用于反向传播更新参数。

---

## 2. 算子数学定义与接口规范

### 2.1 前向 LogSoftmax 数学定义（回顾）

对给定向量 $x = (x_1, \dots, x_n)$，在某个归约维度（例如最后一维）上定义

1. 数值稳定的对数和指数：

   * $m = \max_i x_i$
   * $S = \sum_i \exp(x_i - m)$

2. LogSoftmax 输出：

   * $y_i = x_i - m - \log S$

### 2.2 反向 LogSoftmaxGrad 数学定义

对于上述 $y_i$，其梯度为：

* 上游梯度：$g_y(i) = \frac{\partial L}{\partial y_i}$
* 目标：$g_x(i) = \frac{\partial L}{\partial x_i}$

可推得：

1. Softmax 值：

   * $\text{softmax}_i = \exp(y_i)$

2. 归约维度上的梯度和：

   * $G = \sum_j g_y(j)$

3. 最终梯度：

   * $g_x(i) = g_y(i) - \exp(y_i) \cdot G$

> **说明**：实际实现中不必重新计算前向的 `logsumexp`，仅需使用 `y` 即可得到 $\exp(y_i)$。

### 2.3 形状与归约维度

假设输入张量形状为：

* $Y, G_Y, G_X \in \mathbb{R}^{s_0 \times s_1 \times \dots \times s_{k-1}}$

其中在某一归约维度 `axis` 上做 LogSoftmax，例如：

* `axis` 默认是最后一维：`axis = -1` 或 `axis = k - 1`。

则：

* 在 `axis` 维上，对每个「切片」独立计算：

  * $G$ 为该切片上 $g_y$ 的求和；
  * $g_x$ 与 $g_y$ 形状一致。

### 2.4 数据类型与格式支持

按任务要求，与内置 TBE 算子保持一致，暂定：

* **数据类型（Input/Output）**

  * 支持：`float16`, `bfloat16`, `float32`
  * 暂不支持：`int64`, `double`（可在后续版本扩展）

* **数据格式**

  * 支持：`ND`, `NCHW`, `NHWC` 等常规格式
  * 若 TBE 原算子支持 `NC1HWC0` 等特殊格式，本算子需同步支持
  * 具体格式以 `/usr/local/Ascend/.../op_proto/inc/` 中 LogSoftmaxGrad 原型为准

* **广播**

  * 暂不支持广播，所有输入输出张量形状需完全一致（或满足 TBE 原算子允许的形状关系）

---

## 3. Ascend C 实现总体方案

### 3.1 计算流程总体思路

针对每个「LogSoftmax 归约片」的计算流程：

1. 从全局内存（GM）读取当前片对应的：

   * `y_slice`（LogSoftmax 输出）
   * `gy_slice`（上游梯度）
2. 计算：

   * `softmax_slice = exp(y_slice)`
   * `G = sum(gy_slice)`（归约）
3. 计算结果：

   * `gx_slice = gy_slice - softmax_slice * G`
4. 写回 GM。

整个算子在 NPU 上需进行：

* 维度展开与 tiling 划分；
* 行/列方向的多核并行；
* 利用向量指令完成 `exp`、`mul`、`sub`、`reduce_sum` 等操作。

### 3.2 核函数调用接口（示意）

---

## 4. 详细计算流程与流程图

### 4.1 逻辑步骤拆分

以完整输入张量为整体，算子流程分为：

1. **输入检查与参数解析**

   * 校验 `y`、`gy`、`gx` 的 shape 和 dtype 一致；
   * 解析 `axis` 参数并标准化为非负索引；
   * 计算：

     * `outer_size`：归约维度之前的所有维度乘积；
     * `axis_size`：归约维度长度；
     * `inner_size`：归约维度之后的所有维度乘积（如需）。

2. **多核并行划分**

   * 总的「片数」为 `outer_size * inner_size`，每个片长度为 `axis_size`；
   * 将这些片按核数平均分配，保证负载均衡。

3. **单核内循环**

   * 对当前核负责的每个片：

     1. 从 GM 搬运 `y_slice` 和 `gy_slice` 到 L1；
     2. 计算 `softmax_slice = exp(y_slice)`；
     3. 计算 `G = sum(gy_slice)`；
     4. 计算 `gx_slice = gy_slice - softmax_slice * G`；
     5. 将 `gx_slice` 写回 GM。

4. **边界与异常处理**

   * 当 `axis_size` 较小或较大时，适配不同 tile 大小；
   * 保证在 GM/L1/L0 内存限制下的安全运行；
   * 对空张量、零维等情况做适当处理（一般由 op 前置保证）。

### 4.2 流程图（带引号）

下面是一个可直接放进 Markdown 的 Mermaid 流程图，节点文字都加了引号：

```mermaid
flowchart TD
    Start["开始"]
    ParseAttrs["解析算子属性（axis, shape）"]
    CheckDtype["检查数据类型和格式"]
    ComputeSize["计算 outer_size / axis_size / inner_size"]
    ComputeSlices["计算 total_slices = outer_size * inner_size"]
    Schedule["核间调度（Block/Thread Scheduling）"]
    ForEachSlice["遍历当前核负责的每个切片"]
    LoadData["从 GM 加载 y_slice 和 gy_slice 到 L1"]
    ComputeSoftmax["计算 softmax_slice = exp(y_slice)"]
    ComputeG["计算 G = reduce_sum(gy_slice)"]
    ComputeGx["计算 gx_slice = gy_slice - softmax_slice * G"]
    StoreData["将 gx_slice 从 L1 写回 GM"]
    NextSlice["是否还有下一切片？"]
    End["结束"]

    Start --> ParseAttrs
    ParseAttrs --> CheckDtype
    CheckDtype --> ComputeSize
    ComputeSize --> ComputeSlices
    ComputeSlices --> Schedule
    Schedule --> ForEachSlice
    ForEachSlice --> LoadData
    LoadData --> ComputeSoftmax
    ComputeSoftmax --> ComputeG
    ComputeG --> ComputeGx
    ComputeGx --> StoreData
    StoreData --> NextSlice
    NextSlice -->|是| ForEachSlice
    NextSlice -->|否| End

```

如果你的 Markdown 环境不支持 Mermaid，也可以把这段当作“流程图伪代码”放进设计文档中。

---

## 5. Tiling 与并行策略设计

### 5.1 维度展开与片划分

设原始 shape 为：

```text
[s0, s1, ..., s(axis), ..., s(k-1)]
```

统一按 `axis` 进行展开：

```text
outer_size = s0 * s1 * ... * s(axis-1)
axis_size  = s(axis)
inner_size = s(axis+1) * ... * s(k-1)
total_slices = outer_size * inner_size
```

* 每一个「slice」可以视为 `axis_size` 长度的 1D 向量；
* 所有 slice 独立，可完全并行。

### 5.2 核间并行

* 使用 `blockIdx` 或 `coreIdx` 对 `total_slices` 做均匀划分；
* 每个核处理一个连续区间 `[slice_begin, slice_end)`；
* 确保：

  * 负载尽量均衡；
  * 切分方式便于地址连续访问（提升带宽利用率）。

### 5.3 核内向量化

在每个 slice 内部：

1. 使用向量 `exp` 实现 `softmax_slice = exp(y_slice)`；
2. 使用向量 `add` / `reduce_sum` 实现 `G = sum(gy_slice)`；
3. 使用向量 `mul` / `sub` 实现 `gx_slice = gy_slice - softmax_slice * G`；
4. 结合 L0/L1 缓冲区做分块处理，当 `axis_size` 很大时，按 tile 分段计算并累加 `G`。

注意事项：

* 避免多次重复访问 GM；尽量在 L1 内完成一个 slice 的全部计算；
* 对 tile 内使用流水线 overlap：Load -> Compute -> Store。

---

## 6. 内存与数据搬运设计

### 6.1 内存层次

* **GM（全局内存）**：存放输入 `y`、`gy`，输出 `gx`；
* **L1 缓存**：存放当前处理的 `y_slice`、`gy_slice`、中间 `softmax_slice`、`gx_slice`；
* **L0 buffer**：（如使用）配合向量指令和 DMA 提升带宽。

### 6.2 搬运策略

* 对每个 slice，按 `axis_size` 长度读取连续数据，充分发挥带宽；

* 当单个 slice 无法一次装入 L1 时，按 `tile_size` 分段搬运，例如：

  ```text
  tile_size = min(axis_size, L1_capacity / (per_element_bytes * buffers))
  ```

* 对每个 tile：

  1. 搬运 `y_tile`、`gy_tile`；
  2. 计算部分 `G_partial = sum(gy_tile)`；
  3. 汇总所有 tile 之后得到 `G`；
  4. 再次遍历 tile，计算 `gx_tile = gy_tile - exp(y_tile) * G`。

> 若 L1 足够大，可直接“单 pass”完成（读 y/gy -> 计算 softmax / G / gx -> 写回），避免二次遍历。

---

## 7. 精度与数值稳定性设计

### 7.1 数值稳定性

本算子基于前向输出 $y = \log \text{softmax}(x)$ 来计算 softmax，因此无需直接处理极大或极小的 $x$，在数值上相对稳定：

* $\exp(y_i)$ 的值天然在 $(0, 1]$ 范围内，避免溢出；
* `reduce_sum` 的值 $G$ 与上游梯度相关，在通常训练场景下不会极端大。

对 `float16` / `bfloat16` 的处理策略：

* 可在 L1 内部使用 `float32` 进行中间累加：

  * 将 `gy` 和 `y` 在计算时 cast 至 `float32`；
  * 完成 `exp`、`sum`、`mul`、`sub`；
  * 最后再 cast 回原始精度写回 GM。
* 以满足精度要求：

  * `float`: 误差 $\leq 1e-4$
  * `float16`: 误差 $\leq 1e-3$
  * `bfloat16`: 误差 $\leq 1e-3$ 

### 7.2 特殊场景考虑

* 如果 `axis_size == 1`，则：

  * $\exp(y_0) = 1$，$G = g_y(0)$，则：
  * $g_x(0) = g_y(0) - 1 \cdot g_y(0) = 0$
* 当 `axis_size` 极大时，需保证 `G` 求和过程不溢出，可用 `float32` 累加。

---

## 8. 测试用例设计

### 8.1 功能正确性测试

#### 8.1.1 基础功能用例

* 不同形状：

  * 1D：`[N]`
  * 2D：`[N, C]`
  * 4D：`[N, C, H, W]`
* 不同 axis：

  * `axis = -1`（默认）
  * `axis = 1`（按通道维度归约）
* 值测试：

  * 随机均匀分布（[-10, 10]）
  * 大小混合（含较大/较小值）


#### 8.1.2 数据类型覆盖

* `float32` / `float16` / `bfloat16` 均需覆盖；
* 固定随机种子，比较误差是否满足：

  * `float32`: `abs_diff < 1e-4`;
  * `float16`/`bfloat16`: `abs_diff < 1e-3`。

### 8.2 边界与异常用例

* `axis_size = 1`；
* 维度为 2 的最小张量，如 `[1, 2]`；
* 大 shape，如 `[32, 1024, 1024]` 或等价总元素数；
* 无效参数用例（由上层框架拦截即可，在算子内假设输入合法）。

### 8.3 性能测试

* 在 A2 训练系列产品上，使用指定 CANN 版本；
* 使用与 TBE 算子相同的输入规模和类型；
* 测试指标：

  * 平均算子执行时间；
  * 利用官方脚本或 profiling 工具记录算子执行时间；
* 验收标准：

  * 在使用全部核的配置下，Ascend C 实现的 LogSoftmaxGrad 算子性能不低于 TBE 实现的 95%。
