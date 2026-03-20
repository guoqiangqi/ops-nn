# Softplus算子设计文档



---

# 一、需求背景

## 1.1 需求来源

通过社区任务完成 Softplus 算子从 TBE 到 Ascend C 的迁移开发，适配 Atlas A2（ascend910b）平台，满足昇腾生态对高性能算子的需求，提升算子在 A2 硬件上的执行效率与兼容性。

## 1.2 背景介绍

### 1.2.1 算子实现优化

原 Softplus 算子为 TBE（Tensor Boost Engine）实现；本次优化基于 Ascend C 语言重新实现，适配 A2 的 AI Core 架构，通过更贴近硬件的指令使用与显式流水线调度，提升算子在 A2 上的性能表现与可维护性。

### 1.2.2.1 TBE 算子支持的数据类型和数据格式

- **数据类型**：BF16、FP16、FP32

- **数据格式**：ND

- **不支持**：广播、int64、double 类型

- **1、kernel实现**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/softplus.py`

- **2、算子原型**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/dynamic/softplus.py`

- **3、算子信息库**：`/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b`



### 1.2.2.2 TBE 算子实现逻辑和实现方案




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
flowchart TD
    A[算子入口 softplus] --> B[check_op_params校验输入输出和kernel_name]
    B --> C[读取x的dtype并转小写]
    C --> D{dtype是否属于bfloat16、float16、float32}
    D -->|否| Z[check_dtype报错]
    D -->|是| E[按ELEWISE模式对x分类]
    E --> F[初始化schedules和tensors]
    F --> G[遍历每个分类后的输入]
    G --> H[进入tbe.compute上下文]
    H --> I[获取variable shape]
    I --> J[创建placeholder input_data dtype为x_dtype]
    J --> K[进入softplus_compute]
    K --> L[读取input_x.dtype到dtype]
    L --> M{dtype是否为float16且支持float32 vexp}
    M -->|是| N[input_x先cast到float32]
    M -->|否| O[保持input_x不变]
    N --> P[vmaxs得到positive_part]
    O --> P
    P --> Q[vmins得到negative_part]
    P --> R[vmuls得到pos_to_neg]
    Q --> S{原始dtype是否为float32且平台不支持float32 vexp}
    R --> S
    S -->|是| T[positive_part cast到float16]
    T --> U[pos_to_neg cast到float16]
    U --> V[negative_part cast到float16]
    V --> W[vexp计算exp_pos]
    W --> X[vadds得到exp_add_one]
    X --> Y[vlog得到log_pos]
    Y --> Z1[vadd得到res_positive]
    V --> Z2[vexp计算exp_neg]
    Z2 --> Z3[vadds得到add_one]
    Z3 --> Z4[vlog得到res_negative]
    S -->|否| AA[vexp计算exp_pos]
    AA --> AB[vadds得到exp_add_one]
    AB --> AC[vlog得到log_pos]
    AC --> AD[vadd得到res_positive]
    Q --> AE[vexp计算exp_neg]
    AE --> AF[vadds得到add_one]
    AF --> AG[vlog得到res_negative]
    Z1 --> AH[res_positive和res_negative cast到float32]
    AD --> AH
    Z4 --> AH[res_negative cast到float32]
    AG --> AH
    AH --> AL[vadd得到res_tmp]
    AL --> AN[vadds加上NEG_LN_2得到res]
    AN --> AO{原始dtype是否为float16}
    AO -->|是| AP[res cast到float16]
    AO -->|否| AQ[保持res不变]
    AP --> AR[返回res]
    AQ --> AR
    AR --> AX[将input_data和res加入tensors]
    AX --> AY[退出tbe.compute上下文]
    AY --> AZ[进入tvm.target.cce上下文]
    AZ --> BA[auto_schedule得到sch]
    BA --> BB[加入schedules]
    BB --> BC{是否还有分类输入}
    BC -->|是| G
    BC -->|否| BD[汇总config name和tensor_list并调用tbe.build]
```

---

# 二、需求分析

## 2.1 外部组件依赖

1. **CANN 运行时库**：依赖 `acl_runtime`、`ascendc`、`aicore` 等库，提供算子注册、内存管理、核函数调度等能力。

2. **Ascend C 编译器**：`ascendc-compiler`，用于将 Ascend C 代码编译为适配 A2 的 AI Core 指令。

3. **A2 硬件接口**：依赖 A2 平台的 AI Core 指令集及 UB 内存管理接口。

4. **ops-nn 编译框架**：依赖开源仓 `ops-nn` 的 `build.sh` 脚本与 CMake 配置，完成算子编译与打包。

## 2.2 内部组件依赖

- 适配 `ops-nn` 的算子注册框架、Tiling 切分模块、aclnn 接口适配模块；

- 无额外内部模块依赖，复用现有开源仓的基础设施。

（一）功能实现要求
1、与原 TBE 算子核心功能完全对齐，支持原算子对应的所有数据类型、数据格式；暂无需支持 int64、double 数据类型，暂无需支持广播操作。
2、必须实现算子泛化功能，满足各类合法输入场景的计算需求，验收阶段将采用泛化数据进行验收。
（二）性能要求
1.算子整体性能需与原 TBE 实现算子持平；
2.暂仅要求所有核参与计算场景下，性能不低于原 TBE 算子的 95%。
3.如小shape无法达标（10us以下场景相差3us），提供性能仿真图和分析结论证明Ascend C实现与TBE完全一致或优于TBE实现。
（三）精度要求
算子计算精度需满足AscendOpTest工具默认阈值


## 2.3.1 AscendC 算子原型

### 2.3.1.1 接口原型

`Softplus(x, y, kernel_name="softplus")`

其中 AscendC 版本对外表现与 TBE/信息库保持一致，为单输入、单输出、无额外属性的逐元素算子。

### 2.3.1.2 原型设计

|名称|类别|是否必选|dtype|format|shape|说明|
|---|---|---|---|---|---|---|
|x|输入|是|bfloat16 / float16 / float32|ND|all|输入张量，支持静态shape、动态shape和动态rank|
|y|输出|是|bfloat16 / float16 / float32|ND|与x一致|输出张量，shape、dtype、format与输入保持一致|
|kernel_name|属性|否|string|N/A|标量|默认值为`softplus`，仅用于编译产物命名，不参与数值计算|

### 2.3.1.3 原型约束

- 算子语义：`y = log(exp(x) + 1)`；
- 为增强数值稳定性，实际实现采用分段等价公式：

$$
\begin{aligned}
positive\_part &= \max(x, 0) \\
negative\_part &= \min(x, 0) \\
y &= \log(1 + e^{-positive\_part}) + positive\_part + \log(1 + e^{negative\_part}) - \ln 2
\end{aligned}
$$

- 输出张量与输入张量一一对应，不涉及广播和跨元素归约；
- 根据算子信息库，需支持 `dynamicCompileStatic`、`dynamicShapeSupport` 和 `dynamicRankSupport`。


---

# 三、需求详细设计

## 3.1 使能方式

基于 aclnn 框架使能，通过 `aclnnSoftplus` 接口调用 Ascend C 实现的 Softplus 算子，支持静态 shape 与动态 shape 场景。接口定义与原 TBE 算子保持一致，可在业务侧做到无感知替换。

## 3.2.1 Host 侧设计

### 3.2.1.1 分核策略

Softplus 为逐元素算子，无维度间依赖，Host 侧将输入展平后按总元素数进行分核和切块：

- 先根据输入 `shape` 和 `dtype` 计算总数据量 `totalLength` 与单元素字节数；
- 再结合平台 `coreNum`、UB 大小、`BUFFER_NUM` 和 block 对齐要求计算单核建议处理长度；
- 若 `totalLength` 可被核数整除，则所有核按等长数据块处理；
- 若不可整除，则按照“大核 + 小核”模式，将余数块优先分配给前若干个核，避免最后一个核负载过高；
- 每个核内部继续按 tile 拆分，形成 `tileNum`、`tileLength`、`lastTileLength` 等参数，供 kernel 侧循环处理。

### 3.2.1.2 数据分块和内存优化策略

1. **分块规则**：Host 侧根据平台可用 UB 空间估算单次可搬运的数据量，并预留输入、输出及临时计算空间。Softplus 计算中需要保留正负分段结果、指数结果、对数结果等中间值，因此单 tile 的理论上限不能直接按“UB / 单输入字节数”估算，而是要结合临时张量个数折算。

2. **对齐原则**：tile 长度按 block 大小对齐，保证 GM 拷贝、向量计算和回写都满足硬件对齐要求，减少尾块分支。

3. **双缓冲策略**：采用 `BUFFER_NUM = 2` 的双缓冲，将当前 tile 的 `CopyIn`、上一 tile 的 `Compute`、再上一 tile 的 `CopyOut` 进行重叠，提高访存与计算并行度。

4. **尾块处理**：当最后一个 tile 数据量不足一个完整 block 时，通过 `lastTileLength` 或 `tailTileLength` 单独描述，kernel 侧按尾块分支处理，保证动态 shape 下也能完整覆盖全部元素。

### 3.2.1.3 TilingKey 规划策略

TilingKey 按数据类型和实现分支进行规划：

- `schMode = 0`：`float16` 路径；
- `schMode = 1`：`float32` 路径；
- `schMode = 2`：`bfloat16` 路径。

其中 `float16/bfloat16` 可根据硬件能力转为 `float32` 做中间计算后再回写，`float32` 路径直接进行向量计算。若目标硬件缺失关键 `exp/log/cast` 能力，则在 Host 侧提前报错退出，避免进入 kernel 后失败。

## 3.2.2 Kernel 侧设计

### 3.2.2.1 kernel 侧实现描述

1. **初始化阶段**：kernel 根据 Host 下发的 tiling 数据完成全局地址初始化、核内偏移计算、队列与 TPipe 初始化，并确定当前核负责的数据范围。  
2. **CopyIn 阶段**：从 GM 将本核当前 tile 的输入数据搬入 UB；若开启双缓冲，则在队列中申请下一块输入缓存。  
3. **Compute 阶段**：在 UB 中执行与 TBE 对齐的数值稳定公式。典型步骤包括 `max/min` 分离正负区间、取反、`Exp`、加常数 1、`Log`、结果相加以及减去 `ln2`。  
4. **精度转换阶段**：对 `float16`、`bfloat16` 输入，可先提升到 `float32` 完成主要数学运算，再转换回原始类型输出，以降低指数和对数运算带来的累计误差。  
5. **CopyOut 阶段**：将 UB 中的结果按照原布局回写到 GM 的输出地址。  
6. **循环推进阶段**：重复执行 `CopyIn -> Compute -> CopyOut`，直到本核 `tileNum` 个数据块全部处理完成。

### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
  A[Kernel入口] --> B[读取tiling参数]
    B --> C[计算本核偏移和长度]
    C --> D[初始化流水线和双缓冲]
    D --> E{是否还有tile}
    E -->|否| Z[Kernel退出]
    E -->|是| F[CopyIn搬运输入]
    F --> G[读取输入dtype]
    G --> H{是否为float16且支持float32 exp}
    H -->|是| I[输入先Cast到FP32]
    H -->|否| J[保持当前输入dtype]
    I --> K[Max得到positive_part]
    J --> K
    K --> L[Min得到negative_part]
    L --> M[Mul得到pos_to_neg]
    M --> N{是否为float32且不支持float32 exp}
    N -->|是| O[将positive_part、pos_to_neg、negative_part转为FP16]
    O --> P[Exp计算exp_pos]
    P --> Q[Add得到exp_add_one]
    Q --> R[Log得到log_pos]
    R --> S[Add得到res_positive]
    O --> T[Exp计算exp_neg]
    T --> U[Add得到add_one]
    U --> V[Log得到res_negative]
    N -->|否| W[按当前计算dtype继续]
    W --> X[Exp计算exp_pos]
    X --> Y[Add得到exp_add_one]
    Y --> AA[Log得到log_pos]
    AA --> AB[Add得到res_positive]
    W --> AC[Exp计算exp_neg]
    AC --> AD[Add得到add_one]
    AD --> AE[Log得到res_negative]
    S --> AF[res_positive Cast到FP32]
    AB --> AF
    V --> AG[res_negative Cast到FP32]
    AE --> AG
    AF --> AH[Add得到res_tmp]
    AG --> AH
    AH --> AI[Add减去ln2修正]
    AI --> AJ{原始dtype是否为float16}
    AJ -->|是| AK[Cast回FP16]
    AJ -->|否| AL[保持当前结果dtype]
    AK --> AM[CopyOut回写输出]
    AL --> AM[CopyOut回写输出]
    AM --> AN[处理下一tile]
    AN --> E
```


## 3.3 支持硬件

适配硬件：Atlas A2 训练系列产品

## 3.4 算子约束限制

1. **数据类型**：支持 BF16、FP16、FP32；  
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
