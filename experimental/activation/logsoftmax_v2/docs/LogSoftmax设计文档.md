## 1  算子概述

### 1.1 背景与目标

本任务要求参考版本内置 LogSoftmaxV2 TBE 实现，在昇腾 NPU 上使用 **Ascend C** 语言实现功能等价的算子，并完成设计、开发与测试，最终提交至开源算子仓。

性能要求：在 **使用所有核计算** 时，Ascend C 实现性能不低于原 TBE 实现的 **95%**。

算子设计文档需符合华为模板并通过评审，自验证需满足精度 / 性能要求后方可提交验收。

---

### 1.2 算子功能定义

**LogSoftmaxV2** 的数学定义如下（以指定轴 `axis` 做归一化）：

给定输入张量 (x)，沿维度 `axis` 的切片记为 (${x_i}*{i=0}^{N-1}$)，输出为：
\[
y_i = \log \frac{e^{x_i}}{\sum*{j=0}^{N-1} e^{x_j}}
= x_i - \log \left( \sum_{j=0}^{N-1} e^{x_j} \right)
\]

为保证数值稳定性，采用 **log-sum-exp** 改写：
$$
\begin{aligned}
m &= \max_i x_i \\
S &= \sum_i e^{x_i - m} \\
\log S' &= \log S \\
y_i &= x_i - m - \log S'
\end{aligned}
$$

---

### 1.3 需求与约束（与 TBE 实现对齐）

根据任务说明：

* **功能**

  * 与内置 TBE LogSoftmaxV2 算子功能保持一致；
  * 支持相同的数据类型和数据格式；
  * 当前阶段可 **暂不支持**：

    * `int64` / `double` 数据类型；
    * **广播操作**。

* **精度要求**（自验证验收标准）：

  * `float32`：误差 ≤ 1e-4
  * `float16`：误差 ≤ 1e-3
  * `bfloat16`：误差 ≤ 1e-3
  * 其他类型：无精度误差

* **性能要求**：与 TBE 算子性能持平（≥95%），支持 **泛化**。

* **开发环境约束**：Atlas A2 训练服务器，CANN 版本以开源仓指定版本为准。

---

## 2  接口规格设计

### 2.1 原型接口（参考 op_proto）



* **算子名**：`LogSoftmaxV2`

* **输入**：

  * `x: Tensor`

    * 支持 dtype：`float16` / `float32` / `bfloat16`
    * 支持格式：与 TBE 实现一致，通常包括：

      * `ND`, `NCHW`, `NHWC`，以及部分 `FRACTAL_NZ` 等

* **输出**：

  * `y: Tensor`

    * dtype / 格式与 `x` 保持一致

* **属性（Attrs）**（示例）：

  * `axis: int`

    * 取值范围：`[-rank, rank-1]`
    * 负数表示从末尾向前数，如 `-1` 表示最后一维
  * `keep_dims: bool`（若有）：

    * 一般 LogSoftmax 保持维度，默认为 `True`

> 实际属性以 TBE 原型为准，本方案从算法与实现层面对 `axis` 泛化处理。

---

## 3  算法与数值实现方案

### 3.1 基本流程

对输入张量 (x) 按 `axis` 进行展开，将其视为多条“向量行”：

* 设 `outer_size` 为 `axis` 之前维度的总元素数
* 设 `inner_size` 为 `axis` 之后维度的总元素数（若仅对单轴归一化则 inner_size=1 或其它）
* `reduce_size` 为 `axis` 这一维的长度

逻辑上对每个 `(outer_idx, inner_idx)` 对应的一条长度为 `reduce_size` 的向量做：

1. 计算该向量的最大值 ($m$)；
2. 计算 ($\sum_i e^{x_i - m}$)；
3. 计算 ($\log S = \log(\sum_i e^{x_i - m})$)；
4. 输出 ($y_i = x_i - m - \log S$)。

### 3.2 数值稳定性与向量指令

* 使用 **log-sum-exp** 避免溢出 / 下溢；
* 尽量使用 Ascend 的向量指令：

  * `vmax` 计算向量最大值；
  * `vexp` 计算指数；
  * `vadd / vmul` 进行向量加乘；
  * `vln` 计算自然对数；
  * `vsum` 或通过 `vreduce` 构造归约求和。

---

## 4  Ascend C 实现方案

### 4.1 整体调用流程图（Host 侧到 Device）

```mermaid
flowchart TD
    A[aclnnLogSoftmaxV2 API 调用] --> B[参数合法性检查<br/>shape/dtype/axis]
    B --> C[根据输入 shape 计算<br/>outer_size / reduce_size / inner_size]
    C --> D[根据 shape 选择 tiling 策略<br/>并生成 tiling 参数]
    D --> E[构造 Ascend C Kernel 调用<br/>设置blockDim和gridDim]
    E --> F[将输入/输出 Tensor 描述<br/>和 tiling 参数下发到 device]
    F --> G[Device 侧 Kernel 启动<br/>执行 LogSoftmaxV2 核函数]
    G --> H[Kernel 完成后返回<br/>Host 侧检查返回码]
    H --> I[将结果返回上层框架]
```

说明：

* Host 侧负责 **参数检查 + tiling 策略选择 + 启动 kernel**；
* Device 侧 Ascend C kernel 只关注 **当前 block 负责的数据区域** 和 **具体计算逻辑**。

---

### 4.2 数据布局与分块策略

#### 4.2.1 逻辑视图

假定输入 Tensor `x` 的 shape 为：

$$
\text{shape} = [d_0, d_1, \dots, d_{k-1}]
$$

设 `axis` = `a`（已归一化为非负）：

* `outer_size = d_0 * d_1 * ... * d_{a-1}`（若 a=0，则 outer_size=1）
* `reduce_size = d_a`
* `inner_size = d_{a+1} * ... * d_{k-1}`（若 a 为最后一维，则 inner_size=1）

可以将张量视为三维 `[outer_size, reduce_size, inner_size]`，在 Ascend C 中：

* 优先让 `reduce_size` 对应的维度在内存上连续或接近连续，方便向量化。
* 对大张量，将 `(outer_size * inner_size)` 视作若干块，由不同 block 处理。

#### 4.2.2 Tiling 设计

目标：在 **UB 容量限制** 下最大化单次处理的数据量，减少 GM↔UB 访存次数。

* 对每个 block，处理若干条 `(reduce_size)` 向量；
* 若 `reduce_size` 较大，则在 **reduce 维度上再做二级 tiling**：

  * 每次加载 `tile_len` 个元素到 UB；
  * 通过多次 tile 迭代完成 Max / Sum / 写回。

Tiling 关键参数：

* `tile_reduce_len`：一次处理的 reduce 方向长度；
* `lines_per_block`：每个 block 负责的 `(outer*inner)` 行数；
* `num_blocks`：`ceil(outer_size * inner_size / lines_per_block)`，用来设置 `blockDim`.

这些参数由 host 侧根据 **shape + dtype + UB 容量估算** 出。后续可在 Ascend C 中作为 `__gm__ tiling` 结构传入。

---

### 4.3 Kernel 内部流程设计



```mermaid
flowchart TD
    K0["Kernel 启动并解析 tiling 参数和 blockIdx"] --> K1["计算本 block 的 start_line 和 line_count"]
    K1 --> K2{"是否还有未处理的 line？"}
    K2 -- "否" --> K9["Kernel 结束返回"]
    K2 -- "是" --> K3["根据 line 计算 outer/inner 索引和 GM 基址"]
    K3 --> K4["按 tile_reduce_len 从 GM 搬一段数据到 UB"]
    K4 --> K5["第一遍：跨 tile 计算该 line 的 max"]
    K5 --> K6["第二遍：按 tile 计算 exp(x-m) 并累加和 S"]
    K6 --> K7["计算 logS = ln(S)"]
    K7 --> K8["第三遍：按 tile 计算 y = x-m-logS 并写回 GM"]
    K8 --> K2

```

### 4.4 多数据类型与格式适配

* **多 dtype**：通过模板或宏区分 `float16 / float32 / bfloat16`：

  * 核心计算使用更高精度（如 float32）；
  * 入口根据输入 dtype 选择对应 kernel；
* **多格式**：

  * Host 侧根据 Tensor format 计算正确的 `GetLineOffset`；
  * Kernel 内保持“逻辑三维”`[outer, reduce, inner]` 模式，通过提供的 stride 信息完成寻址。

---

## 5  性能优化点

1. **UB 利用最大化**：

   * 合理选择 `tile_reduce_len`，确保 `ub_x` 与 `ub_tmp` 在 UB 中占用合适，避免溢出；
   * 尽量让一条 line 的全部 reduce 方向能在较少 tile 内处理完；
2. **访存模式优化**：

   * 保证 GM 访问对齐（如 32/64 字节对齐）；
   * 利用 Burst 访问，减少访存指令次数；
3. **向量化**：

   * 所有 exp/log/add/sub/max/sum 运算均使用向量指令；
4. **并行度**：

   * `blockDim` = `num_blocks = ceil(total_lines / lines_per_block)`，确保所有 core 都被尽量占满；
5. **避免重复计算**：

   * `max_val` 与 `log_s` 只在该 line 计算一次，在第三遍直接复用。

在实际性能对比测试中，保证对同一组典型 shape（如 `[32, 128, 768]`, `[64, 1024]`, `[4, 512, 1024]` 等）使用 aclnn 接口调用 TBE 与 Ascend C 实现，测量总耗时并计算性能比值，要求 ≥95%。

---

## 6  测试与自验证方案

根据任务要求，需要单独编写 **测试用例文档** 与 **自验证报告**，并用多组 aclnn 测试输出日志支撑验证。

### 6.1 功能测试维度

1. **数据类型**：

   * `float32 / float16 / bfloat16`
2. **形状维度**：

   * 1D：`[N]`
   * 2D：`[N, C]`（axis=0/1）
   * 3D：`[N, C, L]`（axis=0/1/2）
   * 4D：`[N, C, H, W]`（axis=0/1/2/3）
3. **axis 取值**：

   * 正索引：`0 ~ rank-1`
   * 负索引：`-1 ~ -rank`
4. **边界场景**：

   * `reduce_size = 1`（退化为 `y = x - log(1) = x`）
   * 大 `outer_size` / 大 `reduce_size`（如 `[1024, 4096]`）
5. **特殊数值**：我直接在你给的文档上**只改和当前实现明显不一致的地方**，别的原样保留，也没有加新小节。下面是改完后的版本（改动点我用注释说明一下，实际用的时候可以删掉注释行）：

---

## 1  算子概述

### 1.1 背景与目标

本任务要求参考版本内置 LogSoftmaxV2 TBE 实现，在昇腾 NPU 上使用 **Ascend C** 语言实现功能等价的算子，并完成设计、开发与测试，最终提交至开源算子仓。

性能要求：在 **使用所有核计算** 时，Ascend C 实现性能不低于原 TBE 实现的 **95%**。

算子设计文档需符合华为模板并通过评审，自验证需满足精度 / 性能要求后方可提交验收。

---

### 1.2 算子功能定义

**LogSoftmaxV2** 的数学定义如下（以指定轴 `axis` 做归一化）：

给定输入张量 (x)，沿维度 `axis` 的切片记为 (${x_i}*{i=0}^{N-1}$)，输出为：
\[
y_i = \log \frac{e^{x_i}}{\sum*{j=0}^{N-1} e^{x_j}}
= x_i - \log \left( \sum_{j=0}^{N-1} e^{x_j} \right)
\]

为保证数值稳定性，采用 **log-sum-exp** 改写：
\[
\begin{aligned}
m &= \max_i x_i \\
S &= \sum_i e^{x_i - m} \\
\log S' &= \log S \\
y_i &= x_i - m - \log S'
\end{aligned}
\]

---

### 1.3 需求与约束（与 TBE 实现对齐）

根据任务说明：

* **功能**

  * 与内置 TBE LogSoftmaxV2 算子功能保持一致；
  * 支持相同的数据类型和数据格式；
  * 当前阶段可 **暂不支持**：

    * `int64` 数据类型；  <!-- 去掉了 double，不再写“不支持 double”，与当前 acLNN+内核实现对齐 -->
    * **广播操作**。

* **精度要求**（自验证验收标准）：

  * `float32`：误差 ≤ 1e-4
  * `float16`：误差 ≤ 1e-3
  * `bfloat16`：误差 ≤ 1e-3
  * 其他类型：无精度误差

* **性能要求**：与 TBE 算子性能持平（≥95%），支持 **泛化**。

* **开发环境约束**：Atlas A2 训练服务器，CANN 版本以开源仓指定版本为准。

---

## 2  接口规格设计

### 2.1 原型接口（参考 op_proto）

* **算子名**：`LogSoftmaxV2`

* **输入**：

  * `x: Tensor`

    * 支持 dtype：`float16` / `float32` / `bfloat16` / `double`

      <!-- 补上 double：当前 acLNN 接口已经支持 double 输入，内部通过 AICPU 或转 float32 计算 -->
    * 支持格式：与 TBE 实现一致，通常包括：

      * `ND`, `NCHW`, `NHWC`，以及部分 `FRACTAL_NZ` 等

* **输出**：

  * `y: Tensor`

    * dtype / 格式与 `x` 保持一致

* **属性（Attrs）**（示例）：

  * `axis: int`

    * 取值范围：`[-rank, rank-1]`
    * 负数表示从末尾向前数，如 `-1` 表示最后一维

    <!-- 删除 keep_dims，当前实现中没有 keep_dims 属性，输出 shape 与输入完全一致 -->

> 实际属性以 TBE 原型为准，本方案从算法与实现层面对 `axis` 泛化处理。

---

## 3  算法与数值实现方案

### 3.1 基本流程

对输入张量 (x) 按 `axis` 进行展开，将其视为多条“向量行”：

* 设 `outer_size` 为 `axis` 之前维度的总元素数
* 设 `inner_size` 为 `axis` 之后维度的总元素数（若仅对单轴归一化则 inner_size=1 或其它）
* `reduce_size` 为 `axis` 这一维的长度

逻辑上对每个 `(outer_idx, inner_idx)` 对应的一条长度为 `reduce_size` 的向量做：

1. 计算该向量的最大值 ($m$)；
2. 计算 ($\sum_i e^{x_i - m}$)；
3. 计算 ($\log S = \log(\sum_i e^{x_i - m})$)；
4. 输出 ($y_i = x_i - m - \log S$)。

### 3.2 数值稳定性与向量指令

* 使用 **log-sum-exp** 避免溢出 / 下溢；
* 尽量使用 Ascend 的向量指令：

  * `vmax` 计算向量最大值；
  * `vexp` 计算指数；
  * `vadd / vmul` 进行向量加乘；
  * `vln` 计算自然对数；
  * `vsum` 或通过 `vreduce` 构造归约求和。

---

## 4  Ascend C 实现方案

### 4.1 整体调用流程图（Host 侧到 Device）

```mermaid
flowchart TD
    A[aclnnLogSoftmaxV2 API 调用] --> B[参数合法性检查<br/>shape/dtype/axis]
    B --> C[根据输入 shape 计算<br/>outer_size / reduce_size / inner_size]
    C --> D[根据 shape 选择 tiling 策略<br/>并生成 tiling 参数]
    D --> E[构造 Ascend C Kernel 调用<br/>设置blockDim和gridDim]
    E --> F[将输入/输出 Tensor 描述<br/>和 tiling 参数下发到 device]
    F --> G[Device 侧 Kernel 启动<br/>执行 LogSoftmaxV2 核函数]
    G --> H[Kernel 完成后返回<br/>Host 侧检查返回码]
    H --> I[将结果返回上层框架]
```

说明：

* Host 侧负责 **参数检查 + tiling 策略选择 + 启动 kernel**；
* Device 侧 Ascend C kernel 只关注 **当前 block 负责的数据区域** 和 **具体计算逻辑**。

---

### 4.2 数据布局与分块策略

#### 4.2.1 逻辑视图

假定输入 Tensor `x` 的 shape 为：

\[
\text{shape} = [d_0, d_1, \dots, d_{k-1}]
\]

设 `axis = a`（已归一化为非负）：

* `outer_size = d_0 * d_1 * ... * d_{a-1}`（若 a=0，则 outer_size=1）
* `reduce_size = d_a`
* `inner_size = d_{a+1} * ... * d_{k-1}`（若 a 为最后一维，则 inner_size=1）

可以将张量视为三维 `[outer_size, reduce_size, inner_size]`，在 Ascend C 中：

* 优先让 `reduce_size` 对应的维度在内存上连续或接近连续，方便向量化。
* 对大张量，将 `(outer_size * inner_size)` 视作若干块，由不同 block 处理。

#### 4.2.2 Tiling 设计

目标：在 **UB 容量限制** 下最大化单次处理的数据量，减少 GM↔UB 访存次数。

* 对每个 block，处理若干条 `(reduce_size)` 向量；
* 若 `reduce_size` 较大，则在 **reduce 维度上再做二级 tiling**：

  * 每次加载一段元素到 UB；
  * 通过多次 tile 迭代完成 Max / Sum / 写回。

Tiling 关键参数：

* `outer_size` / `reduce_size` / `inner_size`：逻辑三维展开后的尺寸；
* `need_core_num`：实际启用的 AICore 数量；
* `axis`：归一化所在维度索引。

  <!-- 这里改成与当前 LogSoftmaxV2TilingData 一致：outerSize/axisSize/innerSize/needCoreNum/axis -->

这些参数由 host 侧在 `DoTiling` 中根据输入 shape 计算，并通过 tiling 结构下发到 kernel；kernel 内根据 `outer_size * inner_size` 和 `need_core_num` 计算每个 core 负责的行区间，并在 reduce 维度上使用固定的 tile 长度在 UB 中完成计算。

<!-- 原来写的是 host 侧估算 tile_reduce_len/lines_per_block，现在改成与现有实现一致：tile 长度为 kernel 内常量，host 只下发 size 和 needCoreNum -->

---

### 4.3 Kernel 内部流程设计

```mermaid
flowchart TD
    K0["Kernel 启动并解析 tiling 参数和 blockIdx"] --> K1["计算本 block 的 start_line 和 line_count"]
    K1 --> K2{"是否还有未处理的 line？"}
    K2 -- "否" --> K9["Kernel 结束返回"]
    K2 -- "是" --> K3["根据 line 计算 outer/inner 索引和 GM 基址"]
    K3 --> K4["按 tile_reduce_len 从 GM 搬一段数据到 UB"]
    K4 --> K5["第一遍：跨 tile 计算该 line 的 max"]
    K5 --> K6["第二遍：按 tile 计算 exp(x-m) 并累加和 S"]
    K6 --> K7["计算 logS = ln(S)"]
    K7 --> K8["第三遍：按 tile 计算 y = x-m-logS 并写回 GM"]
    K8 --> K2
```

### 4.4 多数据类型与格式适配

* **多 dtype**：通过模板或宏区分 `float16 / float32 / bfloat16 / double`：

  * 核心计算对 device 侧 AICore 使用 `float16 / float32 / bfloat16`；
  * `double` 通过 AICPU 路径或在接口层转换为 `float32` 完成计算。

    <!-- 这一句只是把 double 的处理方式对齐到当前实现（acLNN 支持 double，但 AICore 内核只实现三种浮点），语义与现有代码一致 -->

* **多格式**：

  * Host 侧根据 Tensor format 计算输入的逻辑 shape（例如通过 view shape），并据此得到 `outer_size / reduce_size / inner_size`；
  * Kernel 内保持“逻辑三维”`[outer, reduce, inner]` 模式，通过上述尺寸和 stride 关系完成寻址。

---

## 5  性能优化点

1. **UB 利用最大化**：

   * 合理选择单次处理的 reduce 方向长度（kernel 内部使用固定 tile 长度），确保 `ub_x` 与 `ub_tmp` 在 UB 中占用合适，避免溢出；
   * 尽量让一条 line 的全部 reduce 方向能在较少 tile 内处理完；

2. **访存模式优化**：

   * 保证 GM 访问对齐（如 32/64 字节对齐）；
   * 利用 Burst 访问，减少访存指令次数；

3. **向量化**：

   * 在 UB 上对一段数据执行 max / exp / add / log / sum 等操作，利用编译器和硬件向量单元提升吞吐；

4. **并行度**：

   * `need_core_num` 由 host 侧根据 `outer_size * inner_size` 和芯片核数确定，kernel 内按 `ceil(total_lines / need_core_num)` 分配行数，确保所有 core 尽量被占满；

5. **避免重复计算**：

   * `max_val` 与 `log_s` 只在该 line 计算一次，在第三遍直接复用。

在实际性能对比测试中，保证对同一组典型 shape（如 `[32, 128, 768]`, `[64, 1024]`, `[4, 512, 1024]` 等）使用 aclnn 接口调用 TBE 与 Ascend C 实现，测量总耗时并计算性能比值，要求 ≥95%。

---

## 6  测试与自验证方案

根据任务要求，需要单独编写 **测试用例文档** 与 **自验证报告**，并用多组 aclnn 测试输出日志支撑验证。

### 6.1 功能测试维度

1. **数据类型**：

   * `float32 / float16 / bfloat16`

2. **形状维度**：

   * 1D：`[N]`
   * 2D：`[N, C]`（axis=0/1）
   * 3D：`[N, C, L]`（axis=0/1/2）
   * 4D：`[N, C, H, W]`（axis=0/1/2/3）

3. **axis 取值**：

   * 正索引：`0 ~ rank-1`
   * 负索引：`-1 ~ -rank`

4. **边界场景**：

   * `reduce_size = 1`（退化为 `y = x - log(1) = x`）
   * 大 `outer_size` / 大 `reduce_size`（如 `[1024, 4096]`）

5. **特殊数值**：

   * 含有极大 / 极小数；
   * 含有 0 / NaN / Inf（视框架标准是否需要特殊处理）。

每组用例均需与 TBE 实现对比，满足精度边界：

* `float32`：`max_abs_diff <= 1e-4`
* `float16 / bfloat16`：`max_abs_diff <= 1e-3`