
## 描述

【CANN 训练营第二季社区任务】LogSoftmaxV2 算子开发 —— 算子设计文档 & 接口文档完善

本 PR 主要工作：

1. 基于历史 TBE LogSoftmaxV2 实现，给出一套 **支持广播、任意轴 axes、三种 dtype（FP16/FP32/BF16）** 的 Ascend C 设计方案；
2. 完善 `aclnnLogSoftmaxV2` 的 API 文档与目录级 README，方便后续社区同学直接按文档实现或优化内核。

---

## 背景信息

- Softmax 反向算子在分类、注意力等训练场景中被高频使用，对性能与数值稳定性都有要求。
- 现有 TBE 版本 LogSoftmaxV2 已在产品中部署，功能包括：
  - 支持 `float16 / float32 / bfloat16`；
  - 支持对 `softmax` 与 `grad_softmax` 的广播，将形状对齐后再计算；
  - 采用数值稳定的 *log-sum-exp* 实现：  
$$\displaystyle m=\max(\text{x},\ \text{axes}),\quad S=\sum \exp(\text{x}-m),\quad \text{y}=\text{x}-m-\log S$$ :contentReference[oaicite:1]{index=1}  
- 为了更好地支持社区贡献与后续性能优化，本 PR 提供：
  - 一份完整的算子设计文档（Host 侧 + Ascend C 内核整体方案）；
  - 一份规范的 `aclnnLogSoftmaxV2` API 文档与 README 说明。

---

## TBE 源码分析（对齐能力）

通过对 LogSoftmaxV2 TBE 版本的功能分析，目前能力如下：

1. **数据类型**
   - `x` 输入：`float16 / float32 / bfloat16`
   - 输出 `y`：`float16 / float32 / bfloat16`

2. **广播能力**
   - （与 TBE 对齐）如支持则按 ND 右对齐广播；若不支持则在 Host 侧拦截。

3. **计算表达式**
   - 先计算稳定的 *log-sum-exp*：  
     $$m = \max(x,\ \text{axes}),\quad S = \sum \exp(x-m)$$  
   - 再输出：  
     $$y = x - m - \log S$$

我们本次 Ascend C 设计将 **保持上述功能完全对齐**，并在 Host 侧显式建模 ND + axes 语义。将 **保持上述功能完全对齐**，并在 Host 侧显式建模 ND + axes 语义，避免“视为一维向量、不考虑维度信息”带来的语义偏差。

**TBE源码算子实现逻辑图**

```mermaid
flowchart TD
    A0["输入：grad_softmax, softmax, axes, attrs(format, dtype)"] --> A1["解析参数与规格校验"]
    A1 --> A2["负轴归一化与去重<br/>axes ∈ [0, rank)"]
    A2 --> A3["右对齐广播<br/>Align(grad_softmax, softmax) → outShape"]
    A3 --> A4{"选择路径<br/>format ∈ {ND, NC1HWC0, FRACTAL_NZ}?"}
    
    A4 -->|ND| B0["ND 路径：生成二维视图<br/>N=∏_{i∉axes} d_i, D=∏_{i∈axes} d_i"]
    A4 -->|NC1HWC0/FRACTAL_NZ| B1["块格式路径：计算块参数<br/>(c0, hw 分块、对齐掩码)"]
    
    B0 --> C0["规划 tiling：rowsPerCore, tileSize, double buffer"]
    B1 --> C0
    
    %% Pass 1: reduce sum(dy * y) along axes
    C0 --> D0{"Pass 1：遍历负责的行/块"}
    D0 --> D1["GM→UB 载入 dy_tile, y_tile"]
    D1 --> D2{"dtype ∈ {FP16, BF16}?"}
    D2 -- 是 --> D3["Cast 到 FP32"]
    D2 -- 否 --> D4["保持 FP32"]
    D3 --> D5
    D4 --> D5
    D5["向量乘加 tmp = dy_tile * y_tile"] --> D6["分块归约<br/>s_partial += reduce(tmp)"]
    D6 --> D7{"是否还有 tile?"}
    D7 -- 是 --> D1
    D7 -- 否 --> D8["行/块级 s = sum(s_partial)"]
    
    %% Pass 2: dx = y * (dy - s)
    D8 --> E0{"Pass 2：再次遍历行/块"}
    E0 --> E1["GM→UB 载入 dy_tile, y_tile"]
    E1 --> E2{"dtype 仍需 FP32 计算？"}
    E2 -- 是 --> E3["Cast 到 FP32"]
    E2 -- 否 --> E4["保持 FP32"]
    E3 --> E5
    E4 --> E5
    E5["逐元素: out = y_tile * (dy_tile - s)"] --> E6{"是否需要回写原 dtype?"}
    E6 -- 需要 --> E7["Cast FP32 → 源 dtype"]
    E6 -- 否 --> E8["保持 FP32"]
    E7 --> E9["UB→GM 写回 dx_tile"]
    E8 --> E9
    
    %% Tail and mask handling
    E9 --> F0{"是否存在尾块/不对齐通道?"}
    F0 -- 是 --> F1["应用向量掩码/标量补偿<br/>处理 tail"]
    F0 -- 否 --> F2["结束当前核/块"]
    F1 --> F2
    F2 --> Z["完成：返回 grad_x"]

```



---

## 算子原型

### acLNN 层

- 算子名称：`aclnnLogSoftmaxV2`
- 两段式接口原型：

```cpp
// 第一段：获取 workspace 大小并创建执行器
aclnnStatus aclnnLogSoftmaxV2GetWorkspaceSize(
    const aclTensor   *grad_softmax,
    const aclTensor   *softmax,
    const aclIntArray *axes,
    const aclTensor   *grad_x,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor);

// 第二段：执行算子
aclnnStatus aclnnLogSoftmaxV2(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

### 规格概览

| 名称 | 角色 | dtype | format |
| ---- | -- | -------------------------- | ------------------------------------ |
| x    | 输入 | BFLOAT16 / FLOAT16 / FLOAT | NC1HWC0 / NDC1HWC0 / FRACTAL_NZ / ND |
| axes | 属性 | `aclIntArray`（含负轴）         | Host 侧                               |
| y    | 输出 | BFLOAT16 / FLOAT16 / FLOAT | 同上                                   |

* 维度上限：0 ~ 8 维  
* 广播规则：与 Numpy / PyTorch 右对齐广播一致（如 TBE 不支持则在 Host 端拦截）

* 维度上限：0 ~ 8 维
* 广播规则：与 Numpy / PyTorch 右对齐广播一致

---

## Host 侧设计方案

### 1. ND + axes 语义建模

* **不丢弃维度信息**，Host 明确按 ND 视图和 `axes` 列表建模：

  1. 对 `grad_softmax` 和 `softmax` 做广播，得到统一逻辑 shape `outShape`；
  2. 根据 `axes` 将广播后的 ND 张量重写为二维视图 `[N, D]`：

     * `D` 为被归约的维度长度（或多个轴展平后的乘积）；
     * `N` 为除 `axes` 外其它维度展平后的乘积。
* 这样保证与前向 Softmax 的 axis 语义完全一致，同时兼容广播场景。

```mermaid
flowchart LR
    S["广播后 ND 张量<br/>shape: [d0,d1,...,d_{k-1},d_k,...,d_{r-1}]"]
    A["axes: {k}"] 
    S --> M["展开为二维视图<br/>N = ∏_{i≠k} d_i<br/>D = d_k"]
    A --> M
    M --> O["连续缓冲区<br/>layout: [N, D] 行优先<br/>(每行一个 softmax 向量)"]
```

### 2. 任务均分与分核策略

* 根据 `N`（行数）和 `D`（每行长度）估算单核负载：

  * 按「优先满核」原则选取 `coreNum`；
  * 计算 `rowsPerCore = ceil(N / coreNum)`，为前若干核多分配 1 行，保证负载均衡。
* 将切分参数（每核起始行号、行数）封装在 `SoftmaxGradTilingData` 结构中下发给内核。

### 3. UB 内存与 tile 规划

* 通过 `GetCoreMemSize` 获取每核 UB 容量，结合：

  * `BLOCK_SIZE`、`BUFFER_NUM`；
  * 不同 dtype（FP16/BF16/FP32）的字节数；
  * 是否启用 double buffer；
* 计算每核可容纳的 `tileSize`（一次处理的元素数），并据此完成：

  * 输入数据按 tileSize 切分；
  * 计算每核 `tileBlockNum`、尾块大小等参数；
  * 将这些参数记录到 `SoftmaxGradTilingData` 中，供内核使用。

### 4. tilingkey 规划

* **需要 tilingkey 的场景：**

  * Host 需要根据 `D` 大小（比如是否很小）、是否启用 double buffer、dtype 等决定内核走不同分支。
* **不需要 tilingkey 的场景：**

  * Host 端处理完全通用，不影响 kernel 内部控制流。

---

## kernel 侧设计方案（Ascend C）

### 1. 整体流程

* 内核分为 `Init` 和 `Process` 两个阶段：

  * `Init`：拉取 `SoftmaxGradTilingData`，完成局部变量/UB buffer 初始化；
  * `Process`：按核负责的 `[rowStart, rowEnd)` 行范围循环执行：

    1. **CopyIn**：GM → UB（按 tile 加载 `grad_softmax` 与 `softmax`）；
    2. **Compute**：

       * 第一遍归约：`m = max(x)`；
       * 第二/第三遍：`S = sum(exp(x-m))`，`y = x - m - log(S)`；
    3. **CopyOut**：UB → GM（写回 `grad_x`）。
* 为了保证精度：

  * 对 `float16` / `bfloat16`，在 UB 中统一提升为 `float32` 做乘加与归约，最后再 cast 回原 dtype。

### 2. 数据分块与菱形块处理

* 针对块格式（如 `NC1HWC0`）：

  * 对 **满足菱形块对齐** 的场景，走纯向量路径，一次性 load/store，提高带宽利用率；
  * 对 **不满足菱形块** 的尾部数据，补充专门分支使用 mask 和 tail 处理，避免出现“只处理满足菱形块、不处理不满足情况”的逻辑缺口（这一点在已有 PR 评审中被指出过，本方案在设计上显式区分并覆盖两种情况）。

### 3. 精度与性能考虑

* 使用 FP32 中间精度可有效降低长向量归约误差；
* 通过：

  * 合理选择 `tileSize`；
  * 行合并策略（对小 D 场景一次加载多行）；
  * double buffer（隐藏 GM 访存延迟）；
    使得在典型大 shape 上性能可以对标甚至超过 TBE LogSoftmaxV2。

---

## 核心流程图

### Host 侧整体流程
```mermaid
flowchart TD
    K0["读取 LogSoftmaxV2TilingData<br/>(N,D,dtype,rowsPerCore,tileSize)"] --> K1["计算当前核负责的<br/>rowStart,rowEnd"]
    K1 --> K2{"row = rowStart..rowEnd-1"}
    K2 --> K3["初始化 m_row = -inf, S_row = 0"]
    K3 --> K4{"第一遍: col = 0..D-1<br/>步长 tileSize"}
    K4 --> K5["GM→UB 加载 x_tile"]
    K5 --> K6["根据 dtype 做 cast<br/>(FP16/BF16→FP32 可选)"]
    K6 --> K7["m_row = max(m_row, max(x_tile))"]
    K7 --> K4
    K4 --> K8["完成第一遍<br/>得到 m_row"]
    K8 --> K9{"第二遍: col = 0..D-1<br/>步长 tileSize"}
    K9 --> K10["GM→UB 加载 x_tile"]
    K10 --> K11["S_row += sum(exp(x_tile - m_row))"]
    K11 --> K9
    K9 --> K12["计算 logS = ln(S_row)"]
    K12 --> K13{"第三遍: col = 0..D-1<br/>步长 tileSize"}
    K13 --> K14["GM→UB 加载 x_tile"]
    K14 --> K15["y_tile = x_tile - m_row - logS"]
    K15 --> K16["按需 cast 回原 dtype"]
    K16 --> K17["UB→GM 写回 y_tile"]
    K17 --> K2
    K2 --> KEND["当前核处理完成<br/>等待 Runtime 汇总"]
```

### Ascend C 内核运算流程

```mermaid
flowchart TD
    K0["读取 LogSoftmaxV2TilingData<br/>(N,D,dtype,rowsPerCore,tileSize)"] --> K1["计算当前核负责的<br/>rowStart,rowEnd"]
    K1 --> K2{"row = rowStart..rowEnd-1"}
    K2 --> K3["初始化 m_row = -inf, S_row = 0"]
    K3 --> K4{"第一遍: col = 0..D-1<br/>步长 tileSize"}
    K4 --> K5["GM→UB 加载 x_tile"]
    K5 --> K6["根据 dtype 做 cast<br/>(FP16/BF16→FP32 可选)"]
    K6 --> K7["m_row = max(m_row, max(x_tile))"]
    K7 --> K4
    K4 --> K8["完成第一遍<br/>得到 m_row"]
    K8 --> K9{"第二遍: col = 0..D-1<br/>步长 tileSize"}
    K9 --> K10["GM→UB 加载 x_tile"]
    K10 --> K11["S_row += sum(exp(x_tile - m_row))"]
    K11 --> K9
    K9 --> K12["计算 logS = ln(S_row)"]
    K12 --> K13{"第三遍: col = 0..D-1<br/>步长 tileSize"}
    K13 --> K14["GM→UB 加载 x_tile"]
    K14 --> K15["y_tile = x_tile - m_row - logS"]
    K15 --> K16["按需 cast 回原 dtype"]
    K16 --> K17["UB→GM 写回 y_tile"]
    K17 --> K2
    K2 --> KEND["当前核处理完成<br/>等待 Runtime 汇总"]
```

---

## 测试方案

> 本 PR 主要提交设计文档与接口文档，内核实现将在后续 PR 中提交；测试计划在设计文档中同步给出，便于后续实现者直接复用。

1. **数值精度 UT 计划**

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
5. **特殊数值**：

   * 含有极大 / 极小数；
   * 含有 0 / NaN / Inf（视框架标准是否需要特殊处理）。

每组用例均需与 TBE 实现对比，满足精度边界：

* `float32`：`max_abs_diff <= 1e-4`
* `float16 / bfloat16`：`max_abs_diff <= 1e-3`

### 6.2 性能测试

* 固定若干典型 shape 集合；
* 使用相同环境、相同 CANN 版本，分别调用：

  * 内置 TBE LogSoftmaxV2；
  * 本次实现的 Ascend C LogSoftmaxV2；
* 分别执行多次（如 100 次）取平均耗时，统计性能比值；
* 将结果整理为表格，放入自验证报告。
