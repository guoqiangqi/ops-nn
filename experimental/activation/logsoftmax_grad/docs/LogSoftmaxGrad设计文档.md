
## 描述

【CANN 训练营第二季社区任务】LogSoftmaxGrad 算子开发 —— 算子设计文档 & 接口文档完善

本 PR 主要工作：

1. 基于历史 TBE LogSoftmaxGrad 实现，给出一套 **支持广播、任意轴 axes、三种 dtype（FP16/FP32/BF16）** 的 Ascend C 设计方案；
2. 完善 `aclnnLogSoftmaxGrad` 的 API 文档与目录级 README，方便后续社区同学直接按文档实现或优化内核。

---

## 背景信息

- LogSoftmax 反向算子在分类、注意力等训练场景中被高频使用，对性能与数值稳定性都有要求。
- 现有 TBE 版本 LogSoftmaxGrad 已在产品中部署，功能包括：
  - 支持 `float16 / float32 / bfloat16`；
  - 支持对 `logsoftmax` 与 `grad_logsoftmax` 的广播，将形状对齐后再计算；
  - 采用 `vmul + sum + vsub` 实现公式  
    \[
      grad\_x = logsoftmax * (grad\_logsoftmax - sum(grad\_logsoftmax * logsoftmax, axes))
    \] :contentReference[oaicite:1]{index=1}  
- 为了更好地支持社区贡献与后续性能优化，本 PR 提供：
  - 一份完整的算子设计文档（Host 侧 + Ascend C 内核整体方案）；
  - 一份规范的 `aclnnLogSoftmaxGrad` API 文档与 README 说明。

---

## TBE 源码分析（对齐能力）

通过对 LogSoftmaxGrad TBE 版本的功能分析，目前能力如下：:contentReference[oaicite:2]{index=2}  

1. **数据类型**
   - `logsoftmax` 输入：`float16 / float32 / bfloat16`
   - `grad_logsoftmax` 输入：`float16 / float32 / bfloat16`
   - 输出 `grad_x`：`float16 / float32 / bfloat16`

2. **广播能力**
   - 支持对 `logsoftmax` 与 `grad_logsoftmax` 做形状广播，将两者调整到统一的逻辑 shape 后再计算。

3. **计算表达式**
   - 对广播后的张量，先计算  
     \[
       s = \sum (grad\_logsoftmax * logsoftmax,\ axes)
     \]
   - 再计算  
     \[
       grad\_x = logsoftmax * (grad\_logsoftmax - s)
     \]

我们本次 Ascend C 设计将 **保持上述功能完全对齐**，并在 Host 侧显式建模 ND + axes 语义，避免“视为一维向量、不考虑维度信息”带来的语义偏差。

**TBE源码算子实现逻辑图**

```mermaid
flowchart TD
    A0["输入：grad_logsoftmax, logsoftmax, axes, attrs(format, dtype)"] --> A1["解析参数与规格校验"]
    A1 --> A2["负轴归一化与去重<br/>axes ∈ [0, rank)"]
    A2 --> A3["右对齐广播<br/>Align(grad_logsoftmax, logsoftmax) → outShape"]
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

- 算子名称：`aclnnLogSoftmaxGrad`
- 两段式接口原型：

```cpp
// 第一段：获取 workspace 大小并创建执行器
aclnnStatus aclnnLogSoftmaxGradGetWorkspaceSize(
    const aclTensor   *grad_logsoftmax,
    const aclTensor   *logsoftmax,
    const aclIntArray *axes,
    const aclTensor   *grad_x,
    uint64_t          *workspaceSize,
    aclOpExecutor    **executor);

// 第二段：执行算子
aclnnStatus aclnnLogSoftmaxGrad(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

### 规格概览

| 名称           | 角色 | dtype                      | format                               |
| ------------ | -- | -------------------------- | ------------------------------------ |
| grad_logsoftmax | 输入 | BFLOAT16 / FLOAT16 / FLOAT | NC1HWC0 / NDC1HWC0 / FRACTAL_NZ / ND |
| logsoftmax      | 输入 | BFLOAT16 / FLOAT16 / FLOAT | 同上                                   |
| axes         | 属性 | `aclIntArray`（含负轴）         | Host 侧                               |
| grad_x       | 输出 | BFLOAT16 / FLOAT16 / FLOAT | 同上                                   |

* 维度上限：0 ~ 8 维
* 广播规则：与 Numpy / PyTorch 右对齐广播一致

---

## Host 侧设计方案

### 1. ND + axes 语义建模

* **不丢弃维度信息**，Host 明确按 ND 视图和 `axes` 列表建模：

  1. 对 `grad_logsoftmax` 和 `logsoftmax` 做广播，得到统一逻辑 shape `outShape`；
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
    M --> O["连续缓冲区<br/>layout: [N, D] 行优先<br/>(每行一个 logsoftmax 向量)"]
```

### 2. 任务均分与分核策略

* 根据 `N`（行数）和 `D`（每行长度）估算单核负载：

  * 按「优先满核」原则选取 `coreNum`；
  * 计算 `rowsPerCore = ceil(N / coreNum)`，为前若干核多分配 1 行，保证负载均衡。
* 将切分参数（每核起始行号、行数）封装在 `LogSoftmaxGradTilingData` 结构中下发给内核。

### 3. UB 内存与 tile 规划

* 通过 `GetCoreMemSize` 获取每核 UB 容量，结合：

  * `BLOCK_SIZE`、`BUFFER_NUM`；
  * 不同 dtype（FP16/BF16/FP32）的字节数；
  * 是否启用 double buffer；
* 计算每核可容纳的 `tileSize`（一次处理的元素数），并据此完成：

  * 输入数据按 tileSize 切分；
  * 计算每核 `tileBlockNum`、尾块大小等参数；
  * 将这些参数记录到 `LogSoftmaxGradTilingData` 中，供内核使用。

### 4. tilingkey 规划

* **需要 tilingkey 的场景：**

  * Host 需要根据 `D` 大小（比如是否很小）、是否启用 double buffer、dtype 等决定内核走不同分支。
* **不需要 tilingkey 的场景：**

  * Host 端处理完全通用，不影响 kernel 内部控制流。

---

## kernel 侧设计方案（Ascend C）

### 1. 整体流程

* 内核分为 `Init` 和 `Process` 两个阶段：

  * `Init`：拉取 `LogSoftmaxGradTilingData`，完成局部变量/UB buffer 初始化；
  * `Process`：按核负责的 `[rowStart, rowEnd)` 行范围循环执行：

    1. **CopyIn**：GM → UB（按 tile 加载 `grad_logsoftmax` 与 `logsoftmax`）；
    2. **Compute**：

       * 第一遍归约：`G = sum(grad_logsoftmax)`；
       * 第二遍逐元素计算：`grad_x = grad_logsoftmax - exp(logsoftmax) * G`；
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
    使得在典型大 shape 上性能可以对标甚至超过 TBE LogSoftmaxGrad。

---

## 核心流程图

### Host 侧整体流程
```mermaid
flowchart TD
    K0["读取 LogLogSoftmaxGradTilingData<br/>(N,D,dtype,rowsPerCore,tileSize)"] --> K1["计算当前核负责的<br/>rowStart,rowEnd"]
    K1 --> K2{"row = rowStart..rowEnd-1"}
    K2 --> K3["初始化 G_row = 0"]
    K3 --> K4{"第一遍: col = 0..D-1<br/>步长 tileSize"}
    K4 --> K5["GM→UB 加载 gy_tile"]
    K5 --> K6["根据 dtype 做 cast<br/>(FP16/BF16→FP32 可选)"]
    K6 --> K7["G_row += sum(gy_tile)"]
    K7 --> K4
    K4 --> K8["完成第一遍归约<br/>得到 G_row"]
    K8 --> K9{"第二遍: col = 0..D-1<br/>步长 tileSize"}
    K9 --> K10["GM→UB 加载 y_tile, gy_tile<br/>并按需 cast 至 FP32"]
    K10 --> K11["逐元素计算<br/>dx_tile = gy_tile - exp(y_tile) * G_row"]
    K11 --> K12["按需 cast 回原 dtype"]
    K12 --> K13["UB→GM 写回 dx_tile"]
    K13 --> K9
    K9 --> K2
    K2 --> KEND["当前核处理完成<br/>等待 Runtime 汇总"]
```

### Ascend C 内核运算流程

```mermaid
flowchart TD
    K0["读取 LogLogSoftmaxGradTilingData<br/>(N,D,dtype,rowsPerCore,tileSize)"] --> K1["计算当前核负责的<br/>rowStart,rowEnd"]
    K1 --> K2{"row = rowStart..rowEnd-1"}
    K2 --> K3["初始化 G_row = 0"]
    K3 --> K4{"第一遍: col = 0..D-1<br/>步长 tileSize"}
    K4 --> K5["GM→UB 加载 gy_tile"]
    K5 --> K6["根据 dtype 做 cast<br/>(FP16/BF16→FP32 可选)"]
    K6 --> K7["G_row += sum(gy_tile)"]
    K7 --> K4
    K4 --> K8["完成第一遍归约<br/>得到 G_row"]
    K8 --> K9{"第二遍: col = 0..D-1<br/>步长 tileSize"}
    K9 --> K10["GM→UB 加载 y_tile, gy_tile<br/>并按需 cast 至 FP32"]
    K10 --> K11["逐元素计算<br/>dx_tile = gy_tile - exp(y_tile) * G_row"]
    K11 --> K12["按需 cast 回原 dtype"]
    K12 --> K13["UB→GM 写回 dx_tile"]
    K13 --> K9
    K9 --> K2
    K2 --> KEND["当前核处理完成<br/>等待 Runtime 汇总"]
```

---

## 测试方案

> 本 PR 主要提交设计文档与接口文档，内核实现将在后续 PR 中提交；测试计划在设计文档中同步给出，便于后续实现者直接复用。

1. **数值精度 UT 计划**

   * 覆盖 dtype：`FP16 / FP32 / BF16`；
   * 覆盖场景：

     * 小规模：`[2,3,4]`，多种 axes（0/1/2/-1）；
     * 中等：`[32,128]`, `[8,16,64]`；
     * 大规模：`[32,16,1024]`, `[16,32,2048]`, `[256,1000]`；
   * 验证指标：

     * FP32：`max_abs_err` 与参考实现对齐（≤ 1e-4）；
     * FP16/BF16：`max_abs_err` 控制在 `1e-3` 量级。

2. **广播与 axes 语义 UT 计划**

   * 特别case：`logsoftmax` shape `[2,1,4]`，`grad_logsoftmax` shape `[2,3,4]`，沿 axis=1 广播；
   * 多轴归约场景：如 axes = [1,2]。

3. **性能测试计划（内核 PR 中实现）**

   * 在 Atlas A2 / Atlas 800I A2 等产品上，对典型 Transformer / 分类场景进行性能对比：

     * 例如 `[batch, head, length] = [32,16,1024]` 等；
   * 目标：

     * all-core 模式下，Ascend C LogSoftmaxGrad 性能 ≥ TBE LogSoftmaxGrad 的 95%。

---

## 文档更新

本 PR 主要文档改动如下：

1. **新增/完善算子设计文档**

   * 补充 LogSoftmaxGrad TBE 分析、Host 侧设计方案、Ascend C 内核设计、tiling 策略、测试与性能计划等内容。

2. **更新 `docs/aclnnLogSoftmaxGrad.md`**

   * 修正 `axes` 参数类型与语义描述；
   * 梳理支持规格与返回码场景；
   * 更新 C++ 调用示例，使之更易编译与复用。

3. **更新 `softmaxgrad/README.md`**

   * 补充目录结构说明；
   * 简要说明算子功能和两段式接口调用方式；
   * 引导用户阅读 `docs/aclnnLogSoftmaxGrad.md` 获取完整说明。

---

## 类型标签

* [x] 新特性
* [x] 文档更新
* [ ] 性能优化
* [ ] Bug 修复
* [ ] 其他

