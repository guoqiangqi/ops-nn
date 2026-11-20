## 2. 架构设计

> **架构总基线**（承接 DESIGN_PREP §1.5 路线结论，技术路径论证详见 §3.1）：单一 kernel 入口，内部三段编排（省显存模式 fwdGemm prologue → Vector 链 → 双反向 GEMM）；GEMM 段由标准 `AscendC::Matmul` 高阶 API（CANN 9.0.1，DAV_3510 KFC 路径）承载全部 3 个 GEMM，Vector 段由经典 MemBase 兼容 API（Exp/Div/Mul/Sub/DataCopy 族）承载非 GEMM 链路；host 侧 `matmul_tiling::MatmulApiTiling` + 自研 vector tiling 组合。Blaze/tensor_api 经容器与构建系统实测不可达，不采纳（仅作背景说明）；直调 MMAD 为后备性能升级路线，均不覆盖最终路线。

### 2.1 逻辑视图

**分层职责与核心文件**：

| 层 | 职责 | 核心文件 | A5 侧处置 |
| --- | --- | --- | --- |
| op_api（aclnn 通用层） | aclnn 两段式接口（GetWorkspaceSize/Run）、输入参数校验、错误码（161001 null_input / 161002 参数非法）、workspace 尺寸申请与 executor 构造 | `op_host/op_api/aclnn_fused_linear_cross_entropy_loss_grad.h/.cpp`、`op_host/op_api/fused_linear_cross_entropy_loss_grad.h/.cpp`（共 4 文件） | **零改动复用**：op_api 层与 soc 无关，ascend950 能力自动继承，接口一致性由此保证 |
| op_host（host 侧） | ① def 算子注册（IO/属性声明 + per-soc `AddConfig`）；② tiling 计算：A5 侧 `MatmulApiTiling` 逐 GEMM 计算（fwd/dgrad/wgrad 共 3 份）+ 自研 vector/编排 tiling + workspace 动态计算；③ 已注册 tiling 入口的运行期 soc 分发 | `op_host/fused_linear_cross_entropy_loss_grad_def.cpp`、`op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp/.h`（A2/3 既有）；**新增** `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.h/.cpp`（A5 tiling 全部实现） | def 仅新增 ascend950 注册块（最小注册修改）；tiling.cpp 仅加 3 行运行期分发桩（决策点 D-1 推荐方案，待 CP 评审确认）；A5 tiling 逻辑全部物理隔离于 `arch35/` 新目录 |
| op_kernel（device 侧） | 单一 kernel 入口 `__global__ __aicore__ void fused_linear_cross_entropy_loss_grad(...)`，内部三段编排（fwdGemm prologue → Vector 链 → dgradGemm/wgradGemm），段间全核同步 | A2/3 kernel 根目录文件（5 个，不动）；**新增** `op_kernel/arch35/`：kernel 入口 + TilingKey/模板参数声明 + plain struct tiling 数据 + 三段实现头文件（拆分粒度见 §3.5） | **全新设计、物理隔离**：与 A2/3 文件零共享、零 `#ifdef`；不参考/复制仓内既有实现 |
| op_graph | 不交付：基线 aclnn 文档未提供独立 IR 定义，无独立 IR 需求（REQUIREMENTS §6）；GE 图模式随 registry 注册默认支持 | — | — |

**ACLNN 接口参数**（数量与名称与 spec.yaml 一致；C 原型以基线文档 `docs/aclnnFusedLinearCrossEntropyLossGrad.md` 为唯一权威）：

- 必填输入（5）：`grad`（`[BT]`，FP32）、`input`（spec 键名 `input_`，`[BT,H]`，FP16/BF16）、`weight`（`[V,H]`，FP16/BF16）、`targetMask`（`[MASK_BYTES]`，UINT8 位图）、`maskedTarget`（`[BT]`，INT64/INT32）
- host 标量属性（1）：`labelSmoothing`（FP32，仅支持取值 0，非 0 报 161002）
- 可选输入（3）：`logitsMaxOptional`（`[BT]`，FP32）、`sumExpLogitsOptional`（`[BT]`，FP32）、`softmaxOptional`（`[BT,V]`，FP32）
- 输出（2）：`inputGradOut`（`[BT,H]`，dtype 与 input 相同）、`weightGradOut`（`[V,H]`，dtype 与 input 相同）

**模式判定与分层分发**：

1. **op_api 层**：校验三可选输入组合——`softmaxOptional` 非空 → 高性能模式（logitsMax/sumExp 被忽略）；`softmaxOptional` 为空 → 省显存模式，此时 `logitsMaxOptional` 与 `sumExpLogitsOptional` 必须同时有效，否则报 161001；`V < 128`、`labelSmoothing ≠ 0` 报 161002。dtype/shape 校验按 spec.yaml 约束执行。
2. **op_host tiling 层**：已注册 tiling 入口按运行期平台架构分发（`GetPlatformInfo` 判定 DAV_3510 → 进入 A5 tiling）；A5 tiling 按 `softmaxOptional` 空与否走高性能/省显存两条 tiling 计算路径（模板参数选择与 tiling 数据结构详见 §3.2/§3.3/§3.4）。
3. **op_kernel 层**：单入口内部三段编排，高性能模式裁剪 fwdGemm prologue 段；两模式共享 Vector 链与双反向 GEMM。

**ACLNN 接口生成路径**：

- **ACLNNTYPE = `aclnn_exclude`**：手写 L2（op_api 两段式）+ L0（op_kernel）交付。本算子基线即为该形态，`op_host/op_api/` 下 4 个文件均为基线已手写交付物，A5 零改动复用；不采用 `aclnn` 自动生成模式（该模式下 L2 由构建系统自动生成、L0 由框架运行时处理，无需交付 op_api）。

### 2.2 开发视图

目标架构为 **arch35（DAV_3510，Ascend 950PR/950DT）**；A2/3（DAV_2201，简称 arch22）kernel 为 `op_kernel/` 根目录默认源，A5 通过构建系统 soc 分发机制（`add_kernel_sources` / `TILING_DIR`）路由至 `arch35/` 目录，实现物理隔离。目录结构与 A5 改动三类边界标注如下：

```text
operators/fused_linear_cross_entropy_loss_grad/
├── CMakeLists.txt                                             # 【不动】算子级构建入口
├── README.md                                                  # 【不动】
├── docs/                                                      # aclnn 基线文档 / REQUIREMENTS / spec.yaml / DESIGN_PREP
├── examples/
│   └── test_aclnn_fused_linear_cross_entropy_loss_grad.cpp    # 【不动】A2/3 aclnn 调用样例
├── op_host/
│   ├── CMakeLists.txt                                         # 【最小修改】新增 TILING_DIR 配对：910b/910_93→""；ascend950→arch35
│   ├── fused_linear_cross_entropy_loss_grad_def.cpp           # 【最小修改】仅新增 OpAICoreConfig aic950 块 + AddConfig("ascend950")，
│   │                                                          #   含 950 先例所需 ExtendCfgInfo（opFile.value / softsync.flag 二选一，POC P-2 定稿）；
│   │                                                          #   不触碰既有 910b/910_93 注册与任何 IO/Attr 声明
│   ├── fused_linear_cross_entropy_loss_grad_tiling.cpp       # 【最小修改】仅在已注册 tiling 入口开头加 3 行运行期 soc 分发
│   │                                                          #   （非 #ifdef；决策点 D-1 推荐方案，待 CP 评审确认）
│   ├── fused_linear_cross_entropy_loss_grad_tiling.h         # 【不动】A2/3 tiling 结构
│   ├── op_api/                                                # 【不动】aclnn 两段式 + 参数校验 + 错误码（通用层，4 文件）
│   ├── config/
│   │   ├── ascend910b/fused_linear_cross_entropy_loss_grad_binary.json      # 【不动】A2/3 既有
│   │   ├── ascend910_93/fused_linear_cross_entropy_loss_grad_binary.json   # 【不动】A2/3 既有
│   │   └── ascend950/fused_linear_cross_entropy_loss_grad_binary.json      # 【新增】950 构建产物入库
│   └── arch35/                                                # 【新增】A5 host tiling（全新实现）
│       ├── fused_linear_cross_entropy_loss_grad_tiling_arch35.h
│       └── fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp
├── op_kernel/
│   ├── CMakeLists.txt                                         # 【新增文件】两块 add_kernel_sources：
│   │                                                          #   ① 910b/910_93 → 根目录默认源（缺省参数与现状严格一致）；
│   │                                                          #   ② ascend950 → arch35 源（选项对齐仓内 950 GEMM 先例）
│   ├── fused_linear_cross_entropy_loss_grad.cpp               # 【不动】A2/3 kernel（根目录默认源）
│   ├── fused_linear_cross_entropy_loss_grad_config.h          # 【不动】
│   ├── fused_linear_cross_entropy_loss_grad_high_perf.h       # 【不动】
│   ├── fused_linear_cross_entropy_loss_grad_mem_friendly.h    # 【不动】
│   ├── fused_linear_cross_entropy_loss_grad_tiling_data_def.h # 【不动】
│   └── arch35/                                                # 【新增】A5 kernel（全新设计，物理隔离）
│       ├── fused_linear_cross_entropy_loss_grad.cpp           #   kernel 入口 + 模板实例化
│       ├── flceg_tiling_key.h                                 #   TilingKey / 模板参数声明
│       ├── flceg_tiling_data.h                                #   plain struct tiling 数据结构（含 3 份 GEMM tiling 组合引用）
│       └── flceg_stage_*.h                                    #   三段实现（fwd_gemm / vector / dgrad_wgrad，拆分粒度 §3.5 定稿）
├── op_graph/                                                   # 不交付（无独立 IR 需求，GE 随注册默认支持）
└── tests/
    ├── CMakeLists.txt                                         # 【不动】
    └── ut/                                                    # op_host / op_kernel 既有 A2/3 UT【不动】；
                                                               #   A5 arch35 tiling/kernel UT【新增，测试阶段规划】
```

**三类改动边界**（代码隔离硬性要求的落地，REQUIREMENTS §9）：

| 边界类别 | 范围 | 说明 |
| --- | --- | --- |
| 新增独立（A5 全新） | `op_kernel/arch35/` 全部、`op_host/arch35/` 全部、`op_host/config/ascend950/`、A5 UT | 独立文件 + 独立 `config/ascend950` 目录；禁止参考/复制仓内既有 op_kernel/op_host 实现 |
| 最小注册修改（共享文件，非实现逻辑） | `op_host/*_def.cpp`（AddConfig 950 块）、`op_host/*_tiling.cpp`（3 行运行期分发桩）、`op_host/CMakeLists.txt`、`op_kernel/CMakeLists.txt`（新建） | 框架 tiling 注册为全局单点（无 per-soc 注册 API），运行期分发桩是 A5 tiling 可被调用的唯一确定性机制，A2/3 路径零逻辑改动；950 构建会同时编译根目录与 arch35 的 tiling 源（构建机制），运行期分发保证实际执行 A5 实现 |
| 完全不动 | `op_host/op_api/*`、`op_host/*_tiling.h`、`op_kernel/` 根目录 A2/3 文件、`op_host/config/ascend910b|ascend910_93/*`、`examples/*`、A2/3 UT | 对外能力一致性由共享 op_api 通用层保证；隔离验收以 910b/910_93 双 soc 回归构建 + kernel 二进制/binary.json diff 为空为准 |

### 2.3 运行视图

**Host 侧调用流程**：

1. 调用 `aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize`：op_api 层完成参数校验（模式组合 / `V ≥ 128` / `labelSmoothing = 0` / dtype / shape）后调用注册的 tiling 入口；
2. tiling 入口按运行期平台架构（DAV_3510）分发至 A5 tiling：`MatmulApiTiling` 逐 GEMM 计算（fwd/dgrad/wgrad 共 3 份）+ 自研 vector/编排 tiling + workspace 动态计算，下发 tiling 数据与核数（运行期动态获取，禁止硬编码）；
3. 按 workspaceSize 申请 workspace，调用 `aclnnFusedLinearCrossEntropyLossGradRun`，框架将 kernel 下发至 NPU stream 执行。

**Kernel 数据流——高性能模式**（`softmaxOptional` 非空）：

| 步骤 | 数据流 | 说明 |
| --- | --- | --- |
| 1. Vector 段 | GM `softmax[BT,V]`（FP32）→ UB（按 `[BT_tile, V_tile]` 分块、双缓冲）；GM `grad[BT]`、`targetMask`（位图，仅读前 BT 个 bit）、`maskedTarget[BT]` → UB 行向量/标量辅助 buffer | UB 内完成：行广播乘 grad（`grad[i]` 广播至整行）→ one-hot 行散射减（`targetMask` bit=0 范围内样本：在 `maskedTarget[i]` 位置减 1；bit=1 越界样本：不减） |
| 2. U 物化 | UB U tile（FP16/BF16，双缓冲）→ GM workspace `U[BT,V]` | U dtype = input dtype；全量物化一次，供双反向 GEMM 共用，避免 `[BT,V]` 二次物化 |
| 3. dgradGemm（Cube） | GM `U[BT,V]` × GM `weight[V,H]`（K=V）→ L0C FP32 累加 → FP32→FP16/BF16 单次舍入 → GM `inputGradOut[BT,H]` | GEMM 由 `AscendC::Matmul` 承载（KFC 路径，用法组合 POC 待验证） |
| 4. wgradGemm（Cube） | GM `U^T[V,BT]`（`SetTensorA(U, isTransposeA=true)` 直接表达转置，零额外转置搬运）× GM `input[BT,H]`（K=BT 大 K 规约）→ L0C FP32 固定序累加 → 单次舍入 → GM `weightGradOut[V,H]` | K 维不跨核切分、禁用原子归约，满足确定性要求 |

**Kernel 数据流——省显存模式**（`softmaxOptional` 为空，在上述步骤 1 之前增加 prologue）：

| 步骤 | 数据流 | 说明 |
| --- | --- | --- |
| 0a. fwdGemm prologue（Cube） | GM `input[BT,H]` × GM `weight^T[H,V]` → logits tile `[BT_tile, V]`（FP32）→ GM workspace tile 双缓冲 | 按 BT-tile 分块产出，**不物化全量 logits**；与 Vector 段 tile 级流水衔接 |
| 0b. Vector 段前半 | workspace logits tile → UB → 减 `logitsMaxOptional[i]`（行广播）→ `Exp` → 除 `sumExpLogitsOptional[i]`（行广播） | softmax 重建为逐元素 + 行广播（max/sum 由上游 all-reduce 给定，禁止本地重算）；此后接行广播乘 grad → one-hot 散射减 → U 物化 → 双反向 GEMM（同高性能模式步骤 1~4） |

**段间编排**：三段之间全核同步（softsync/SyncAll 类机制，具体形式由 §3 结合 POC P-3 定稿）；fwdGemm→Vector 按 BT-tile 流水。

**片上内存与 workspace 使用**：

| 存储层 | 容量（运行期动态获取，禁止硬编码） | 用途 |
| --- | --- | --- |
| UB | 248KB/核 | softmax/logits tile FP32 双缓冲（inUB）、U tile FP16/BF16 双缓冲（outUB）、行向量辅助（grad/logitsMax/sumExp/targetMask/maskedTarget + one-hot 标量修正），示意预算约 104KB，tile 可扩满（逐项核算见 §3.10） |
| L0C | 256KB/核 | 3 个 GEMM 的 C 面 FP32 累加（单 tile 内 K 循环固定序） |
| L1 | matmul tiling 自管（depthA1/depthB1） | GEMM A/B 分量缓存 |
| GM workspace | host GetWorkspaceSize 动态计算 | U 全量 `2·BT·V` 字节 + 省显存模式 logits tile 双缓冲 + 少量辅助；典型形态 BT=8192、V=16384 时 U ≈ 256MB |

**GM 输出写回**：`inputGradOut[BT,H]`（dgradGemm 直出）、`weightGradOut[V,H]`（wgradGemm 直出）。

**边界处理（数据流层面）**：BT=0 空 tensor——GEMM/Vector 计算跳过，`weightGradOut[V,H]` 直写全 0（对 0 行求和的数学结果），`inputGradOut` 为 `[0,H]` 空输出；BT 非 8 的倍数——位图仅读前 BT 个 bit，尾部 padding bit 不参与计算。

### 2.4 用户视图

**调用方式矩阵**（承接 REQUIREMENTS §3，不得引入未承诺入口）：

| 调用方式 | 是否支持 | 说明 |
| --- | --- | --- |
| ACLNN 调用（两段式） | ✅ | 基线唯一文档化调用方式，A5 与 A2/3 完全一致 |
| GE 图模式-静态 shape | 默认支持 | 随算子 registry 注册默认支持（默认口径，非本次开发验收项） |
| GE 图模式-动态 shape | 默认支持 | 同上 |
| torch_npu 单算子 | ❌ | 基线未提供，无需求 |
| torch.compile 入图 | ❌ | 基线未提供，无需求 |

**ACLNN 两段式调用**：

- 接口名遵循 aclnn 两段式通用形态：`aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize`（返回 workspaceSize 与 executor）+ `aclnnFusedLinearCrossEntropyLossGradRun`（workspace + executor + stream 异步执行）；**C 原型与参数顺序以 `docs/aclnnFusedLinearCrossEntropyLossGrad.md` 为唯一权威**，本设计不重复抄录。
- 参数组成见 §2.1：5 必填输入 + `labelSmoothing`（host 标量，传 0）+ 3 可选输入 + 2 输出。
- 模式组合规则：高性能模式传有效 `softmaxOptional`（`logitsMaxOptional`/`sumExpLogitsOptional` 可为空指针）；省显存模式 `softmaxOptional` 传空指针，必须同时传有效 `logitsMaxOptional`、`sumExpLogitsOptional`，组合不满足报 161001。
- 调用伪代码（仅示意两段式流程）：

```cpp
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
// ① 获取 workspace 大小与 executor（参数顺序以基线 aclnn 文档原型为唯一权威）
aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize(
    grad, input, weight, targetMask, maskedTarget,
    labelSmoothing /* 传 0.0f */,
    logitsMaxOptional, sumExpLogitsOptional, softmaxOptional,
    inputGradOut, weightGradOut,
    &workspaceSize, &executor);
// ② 按 workspaceSize 申请 workspace 后，异步执行
aclnnFusedLinearCrossEntropyLossGradRun(workspace, workspaceSize, executor, stream);
```

- 调用样例：`examples/test_aclnn_fused_linear_cross_entropy_loss_grad.cpp`（A2/3 既有交付，A5 侧不修改；op_api 层零改动保证其对 A5 实现同样适用）。

**GE 图模式**：随 def 的 registry 注册默认支持静态/动态 shape；本次开发不交付独立 `op_graph/` 与 IR 定义（REQUIREMENTS §6）。
