# 【社区任务】Softplus算子设计文档（Ascend C适配A2）

提交位置：昇腾开源仓 `ops-nn` 的 `experimental/activation/softplus` 目录（PR 形式提交）

---

# 一、需求背景

## 1.1 需求来源

通过社区任务完成 Softplus 算子从 TBE 到 Ascend C 的迁移开发，适配 Atlas A2（ascend910b）平台，满足昇腾生态对高性能算子的需求，提升算子在 A2 硬件上的执行效率与兼容性。

## 1.2 背景介绍

### 1.2.1 算子实现优化

原 Softplus 算子为 TBE（Tensor Boost Engine）实现，仅支持 A5 等平台；本次优化基于 Ascend C 语言重新实现，适配 A2 的 AI Core 架构，通过更贴近硬件的指令使用与显式流水线调度，提升算子在 A2 上的性能表现与可维护性。

### 1.2.2.1 TBE 算子支持的数据类型和数据格式

- **数据类型**：FP16、FP32

- **数据格式**：ND

- **不支持**：广播、int64、double 类型

- **源码路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/softplus.py`

- **算子信息库路径**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_info/ai_core/softplus.ini`

结合 aclnn 接口判断，上述文件为 TBE 版 Softplus 的参考实现与注册文件。

### 1.2.2.2 TBE 算子实现逻辑和实现方案

TBE 实现逻辑（为避免数值溢出，采用正负部分拆分 + ln2 修正）如下：

1. 将输入 `x` 拆分为正部分和负部分：
$$
\begin{aligned}
positive\_part &= \max(x, 0) \\
negative\_part &= \min(x, 0)
\end{aligned}
$$

2. 正部分计算：
$$
res\_positive = \log\left(e^{-positive\_part} + 1\right) + positive\_part
$$

3. 负部分计算：
$$
res\_negative = \log\left(e^{negative\_part} + 1\right)
$$

4. 合并结果并修正 ln2：
$$
final\_res = res\_positive + res\_negative - \ln 2
$$

**实现方案**：基于 TBE 的 Python DSL，通过自动调度生成 AI Core 指令，依赖 TBE 的内存管理与调度框架完成算子执行。

### 1.2.2.3 TBE 算子实现流程图

```mermaid
flowchart LR
    A[输入张量 x] --> B{类型校验?}
    B -->|FP16/FP32| C[正负部分拆分]
    C --> D[正部分计算]
    C --> E[负部分计算]
    D --> F[结果合并 + ln2 修正]
    E --> F
    F --> G[输出张量 y]
    B -->|其他类型| H[报错退出]
```

---

# 二、需求分析

## 2.1 外部组件依赖

1. **CANN 运行时库**：依赖 `acl_runtime`、`ascendc`、`aicore` 等库，提供算子注册、内存管理、核函数调度等能力。

2. **Ascend C 编译器**：`ascendc-compiler`，用于将 Ascend C 代码编译为适配 A2 的 AI Core 指令。

3. **A2 硬件接口**：依赖 A2 平台的 AI Core 指令集及 UB 内存管理接口。

4. **ops-nn 编译框架**：依赖开源仓 `ops-nn` 的 `build.sh` 脚本与 CMake 配置，完成算子编译与打包。

## 2.2 内部适配模块

- 适配 `ops-nn` 的算子注册框架、Tiling 切分模块、aclnn 接口适配模块；

- 无额外内部模块依赖，复用现有开源仓的基础设施。

## 2.3.1 AscendC 算子原型

- **算子原型**：`Softplus(x: tensor) -> tensor`

- **输入**：`x`（FP16/FP32，ND 格式，任意合法形状）

- **输出**：与输入形状、类型、格式完全一致的张量

- **属性**：无额外属性参数

## 2.3.2 AscendC 算子相关约束

除《Softplus 算子开发任务书》中明确不要求适配的部分外，其余与 TBE 算子保持对齐：

- 仅支持 FP16、FP32 数据类型；

- 仅支持 ND 数据格式；

- 不支持广播、int64、double 类型；

- 输入形状为任意合法 ND 形状，无额外特殊限制。

---

# 三、需求详细设计

## 3.1 使能方式

基于 aclnn 框架使能，通过 `aclnnSoftplus` 接口调用 Ascend C 实现的 Softplus 算子，支持静态 shape 与动态 shape 场景。接口定义与原 TBE 算子保持一致，可在业务侧做到无感知替换。

## 3.2.1 Host 侧设计

### 3.2.1.1 分核策略

Softplus 为逐元素算子，无维度间依赖，按输入张量总元素数在 A2 的可用 AI Core 核间进行均衡划分：

- 计算公式：`core_tile_num = total_elem / core_num`

- 若存在余数，则由最后一个核处理剩余元素，保证整体负载尽量均衡。

### 3.2.1.2 数据分块和内存优化策略

1. **分块规则**：根据 A2 AI Core 的单核可用 UB 内存（约 32KB）估算单块最大可处理元素数：  

    - FP16：`max_tile_elem = 32768 / 2 = 16384`

    - FP32：`max_tile_elem = 32768 / 4 = 8192`

2. **内存优化**：采用双缓冲（`BUFFER_NUM = 2`）策略，在 GM↔UB 数据搬运与计算之间形成流水线，既避免 UB 溢出，又提升整体流水线效率。

### 3.2.1.3 TilingKey 规划策略

TilingKey 仅按数据类型（FP16/FP32）进行区分，通过模板参数 `schMode` 进行映射：

- `schMode = 0`：对应 FP16 调度分支

- `schMode = 1`：对应 FP32 调度分支

不再引入额外调度模式分支，从而简化 Tiling 逻辑，降低调度复杂度。

## 3.2.2 Kernel 侧设计

### 3.2.2.1 kernel 侧实现描述

1. **数据搬移**：从 GM（全局内存）加载输入数据至 UB（本地缓冲区），使用双缓冲在 Load 与 Compute 之间交替，尽量隐藏内存访问延迟。  
2. **核心计算**：严格复刻 TBE 的“正负部分拆分 + ln2 修正”逻辑，调用 Ascend C 提供的数学函数（如 `exp` / `log` / `fmax` / `fmin` 等），保证数值结果与 TBE 版本在目标精度范围内对齐。  
3. **数据搬出**：将 UB 中的计算结果回写至 GM，同样结合双缓冲机制，实现计算与写回的并行化。  
4. **流水线组织**：通过 TPipe 等机制组织 CopyIn、Compute、CopyOut 的流水线执行，最大化提升 A2 AI Core 的计算与访存重叠度。

### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart LR
    A[核函数启动] --> B[获取 Tiling 参数]
    B --> C[双缓冲初始化]
    C --> D{是否还有待处理数据?}
    D -->|是| E[CopyIn: GM -> UB]
    E --> F[Compute: 正负拆分 + ln2 修正]
    F --> G[CopyOut: UB -> GM]
    G --> H[双缓冲切换]
    H --> D
    D -->|否| I[核函数退出]
```

### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点和原因

|差异点|TBE 实现|Ascend C 实现|原因说明|
|---|---|---|---|
|调度方式|Python DSL 自动调度|显式流水线调度（TPipe）|Ascend C 为原生 AI Core 编程语言，可进行更细粒度的性能调优|
|内存管理|TBE 内置内存接口|`aicore_malloc`/`aicore_free` 等接口|更贴近硬件，提供更灵活、可控的内存管理能力|
|语言层面|Python DSL|C++/Ascend C|编译链路更短，执行效率与可维护性更优|

## 3.3 支持硬件

仅支持 Atlas A2 训练系列（`soc_version = ascend910b`）。

## 3.4 算子约束限制

1. **数据类型**：仅支持 FP16、FP32；  
2. **数据格式**：仅支持 ND 格式；  
3. **不支持**：广播、int64、double 类型；  
4. **输入形状**：任意合法 ND 形状，无额外特殊限制。

---

# 四、特性交叉分析

```mermaid
flowchart TD
    A[Softplus 算子] --> B[aclnn 接口层]
    B --> C[ReLU 算子]
    B --> D[Sigmoid 算子]
    B --> E[Tanh 算子]
    C & D & E --> F[昇腾 AI Core 执行层]
    F --> G[A2 硬件]
```

与其他激活函数（如 ReLU、Sigmoid、Tanh）在调用方式上保持一致，均通过 aclnn 接口使能；与其他算子不存在特性交叉冲突，可在网络中自由组合使用。

---

# 五、可维可测分析

## 5.1 精度标准/性能标准

- **精度标准**：与 TBE 实现输出对齐，FP32 相对误差 ≤ 1e-5，FP16 相对误差 ≤ 1e-3（与 AscendOpTest 默认阈值保持一致或更严格）；  
- **性能标准**：全核参与计算场景下，吞吐率 ≥ TBE 算子的 95%。对于小 shape 若存在难以规避的差异（例如 10µs 以下场景相差约 3µs），需提供性能仿真数据与分析结论，说明 Ascend C 实现与 TBE 在本质上等价或更优。

## 5.2 兼容性分析

```mermaid
flowchart TD
    A[Softplus Ascend C 算子] --> B{兼容性维度}
    B -->|接口兼容| C[与 TBE aclnn 接口一致]
    B -->|环境兼容| D[CANN ≥ 6.0 + A2 硬件]
    B -->|部署兼容| E[标准算子包部署流程]
    C & D & E --> F[昇腾生态整体兼容]
```

1. **接口兼容**：与原 TBE Softplus 算子的 aclnn 调用接口保持完全一致，可在业务侧无缝替换；  
2. **环境兼容**：面向 A2 硬件，对应 CANN 版本要求为 ≥ 6.0，与现有昇腾软件栈兼容；  
3. **部署兼容**：编译生成的算子包按 ops-nn 标准流程打包与部署，可直接在 A2 环境加载使用，无需额外配置。