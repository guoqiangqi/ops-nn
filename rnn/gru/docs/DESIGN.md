# gru 设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
| --- | --- |
| 算子名称 | gru（aclnnGRU 两段式接口） |
| 算子类别 | Recurrence |
| 支持数据类型 | float32、float16 |
| 目标芯片 | Ascend910B（A2）、Ascend910_93（A3）、Ascend950PR/950DT（A5） |
| 目标架构 | DAV_2201（ascend910b / ascend910_93）、DAV_3510（ascend950） |
| 编程框架 | Ascend C（传统高阶 API，MIX 单 Kernel） |
| 单代码路径 | 三平台共用同一份 tiling/kernel 源文件，无平台分支 |

### 1.2 算子功能

门控循环单元（GRU）前向，语义与 torch.nn.GRU 对齐。L2 接口 `aclnnGRU` 支持多层堆叠（numLayers≥1）、双向（bidirection）、定长/不定长（PackedSequence）序列、有/无偏置、可选初始隐状态 hx；train 模式额外输出 r/z/n/n_h/h 五路门控中间量供反向传播使用；dropout 为占位参数。多层/双向由 L2 逐层×方向循环编排。

计算公式：

$$r_t = \sigma(W_{ir} x_t + b_{ir} + W_{hr} h_{t-1} + b_{hr})$$
$$z_t = \sigma(W_{iz} x_t + b_{iz} + W_{hz} h_{t-1} + b_{hz})$$
$$n_t = \tanh(W_{in} x_t + b_{in} + r_t \odot (W_{hn} h_{t-1} + b_{hn}))$$
$$h_t = (1-z_t) \odot n_t + z_t \odot h_{t-1}$$

### 1.3 数学公式（真值源）

见 spec.yaml `math_semantics.formula`（python_block，时序递推为本质串行依赖）。多层/双向/不定长组织方式：

- 多层：layer l+1 以 layer l 输出为输入（cur_input_size = D·H），层间串行；
- 双向：正/反两方向独立推进（反向 t = T-1..0），各层输出沿特征维拼接为 D·H；
- 不定长：t 时刻仅前 batchSizes[t] 个 batch 行有效（反向自尾部截取）。

### 1.4 spec.yaml 一致性映射

| spec 字段 | 设计承接位置 | 状态 |
| --- | --- | --- |
| `dtype_policy` | §1.1、§3.2 模板划分、§3.5 Kernel 计算方案 | 已承接 |
| `shape_constraints` | §3.4 Host 侧 Tiling | 已承接 |
| `math_semantics` | §1.2、§1.3、§3.5 | 已承接 |
| `semantic_cases`（train/inference、packed/fixed、zero_init_hidden） | §3.4 模式标志字段、§3.5 边界 case | 已承接 |
| `boundary_conditions` | §3.5 边界 case | 已承接 |
| `numerical_tolerance` | §5 精度与验收 | 已承接 |

## 2. 架构设计

### 2.1 逻辑视图

gru 按四层组织（当前代码位于 `ops-nn/rnn/gru/`）：

| 层 | 核心文件 | 职责 |
| --- | --- | --- |
| L2（ACLNN 两段式） | `op_api/aclnn_gru.h/.cpp` | `aclnnGRUGetWorkspaceSize`/`aclnnGRU`；入参校验（161001 空指针 / 161002 非法参数）；input 空 Tensor 短路（输出/门控回填 0 直接成功，不进入 GRU kernel）；非连续转连续（Contiguous）、batchFirst 转置、层×方向循环编排（Transpose/ConcatD/Slice/ViewCopy）、5 路 train 中间量输出组织；workspace 尺寸申报 |
| L0（算子封装） | `op_api/gru.h/.cpp` | `l0op::Gru`：单层单向 Gru 的 L0 封装，`ADD_TO_LAUNCHER_LIST_AICORE` 下发；SocVersion 白名单（ASCEND910B / ASCEND910_93 / ASCEND950） |
| Host（定义 + Tiling） | `op_host/gru_def.cpp`、`gru_tiling.h/.cpp` | Gru OpDef 注册（x/wi/wh/bi/bh/batch_sizes/init_h 输入，y/output_h/r/z/n/n_h 输出，direction/is_training 属性；动态 shape/rank/format flag；三平台 AddConfig）；Tiling：shape/属性解析、inputMM/hiddenMM 两路 matmul tiling、Vector 多核与 UB 切分、workspace 计算、SetBlockDim |
| Kernel | `op_kernel/gru.cpp`、`gru_fp32.h`、`gru_tiling_data.h`、`gru_tiling_key.h` | MIX 单 Kernel `GruFP32<T>`（T ∈ {half, float}）：Cube 段双路 matmul（C 恒 float）+ Vector 段 FP32 门控链 + 时间步 SyncAll 串行推进 |

**L2 → L0 → Kernel 参数传递链**：

| aclnnGRU（外部契约） | L0 Gru（单层单向） | Kernel（GM_ADDR 形参） |
| --- | --- | --- |
| input（当前层输入） | x | x |
| params 元素 w_ih/w_hh/b_ih/b_hh（逐组取出并 Transpose） | wi/wh/bi/bh | wi/wh/bi/bh |
| batchSizes | batch_sizes | batch_sizes |
| hx（按层×方向 Slice 出当前 h₀） | init_h | init_h |
| output ← 末层 y（双向 ConcatD 特征维拼接） | y | y |
| hy ← 各层方向 output_h 末时刻切片 Concat | output_h | output_h |
| rOut/zOut/nOut/hnOut ← r/z/n/n_h | r/z/n/n_h | r/z/n/n_h |
| hOut ← output_h（全时间步 h） | output_h | — |
| —（内部） | — | workspace、gruTiling |

### 2.2 开发视图

```text
operators/gru/                      # managed 工程（参考实现 rnn/gru 迁入 + A5 使能）
├── CMakeLists.txt / build.sh       # 三芯片注册（ascend910b/ascend910_93/ascend950）
├── README.md                       # 产品支持矩阵（A2/A3/950 √；310b/310p/910 ×）
├── docs/                           # aclnnGRU.md 接口文档 + spec/DESIGN/TEST 等交付文档
├── op_api/
│   ├── aclnn_gru.h/.cpp            # L2 两段式（定长/不定长编排 + 校验 + train 输出组织）
│   └── gru.h/.cpp                  # L0 封装 l0op::Gru
├── op_host/
│   ├── gru_def.cpp                 # Gru OpDef + 三平台 AddConfig + ExtendCfgInfo
│   └── gru_tiling.h/.cpp           # Tiling（三平台单份源文件）
├── op_kernel/
│   ├── gru.cpp                     # Kernel 入口（模板 mmSplit 分派 GruFP32<half>/<float>）
│   ├── gru_fp32.h                  # GruFP32<T> MIX Kernel 主体
│   ├── gru_tiling_data.h           # GruTilingData（含两路 TCubeTiling）
│   └── gru_tiling_key.h            # ASCENDC_TPL 模板参数化 TilingKey
├── examples/test_aclnn_gru.cpp     # aclnn 调用示例
├── tests/ut/                       # UT（op_host tiling / op_api）
└── tests/st/                       # ST（714 条 + ttk cross_check 精度验收）
```

arch 目录说明：**不设 arch22/arch35 分目录**——单代码路径三平台，架构差异（Cube 核数 32 vs 24、UB 248KB vs 192KB）经 tiling 运行时动态获取（`GetCoreNumByType("AiCore")` / `GetLocalMemSize(UB)`）自动生效。

### 2.3 运行视图

**Host 侧流程（TilingFunc，`IMPL_OP_OPTILING(Gru)`）**：

1. `SetScheduleMode(1)`：MIX 调度；读取 input dtype（FP16_BYTES=2 / FP32_BYTES=4）。
2. shape 推导：rank(x)==3 定长（T,B,I，totalSteps=T·B）；rank(x)==2 不定长（isSeqLength=1，totalSteps=x.dim(0)，T=batchSizes 元素个数，B=output_h.dim(0)）；H = wh.shape[1]/3（L2 已转置为 [H,3H]）。
3. 模式标志：isBias / isInith（init_h 空则 h₀=0）/ isSeqLength / direction（0 正向 1 反向）/ isTraining。
4. Vector 切分：singleCoreM=CeilDiv(B, 核数)；B 小于核数时对 H 二次切分（mCnt/nCnt 核网格）；激活函数临时空间预留（GetSigmoidMaxMinTmpSize/GetTanhMaxMinTmpSize，fp16 口径）。
5. UB 预算：ubSplit = (fp16 ? 6 : 5) + multiple；baseN = min(singleCoreN, partUb)；baseM = min(partUb/baseN, singleCoreM)（32B 对齐）。
6. MM tiling：`MultiCoreMatmulTiling` 生成 inputMMParam（M=totalSteps, N=3H, K=inputSize）与 hiddenMMParam（M=batch, N=3H, K=hiddenSize）。
7. TilingKey：dtype 为 fp16 → `GET_TPL_TILING_KEY(GRU_TPL_MM_FP16_SPLIT)`，否则 FP32_SPLIT。
8. workspace = inputMMWorkspaceSize + hiddenMMWorkspaceSize + sysWorkspace；`SetBlockDim(launchCore)`。

**Device 侧流程（MIX 单 Kernel，`GruFP32<T>::Process()`）**：

1. `PrefillInitHGmOut`：output_h 首时间步预填 h₀。
2. `ProcessInputMM`：一次性 inputMM —— [totalSteps, I]×[I, 3H] → FP32 workspace（唯一大 GEMM，跨全部时间步）。
3. `SyncAll()`；isInith==0 时 `ProcessInitHZero`（h₀=0 路径）。
4. 时间步循环 tIdx（正向 0..T-1 / 反向 T-1..0）：
   - `ProcessHiddenMM(tIdx)`：[B, H]×[H, 3H] → FP32 workspace（逐步小 GEMM）；
   - `SyncAll()`；
   - `ProcessVector(tIdx)`：UB 上 FP32 门控链（r/z/n sigmoid/tanh 激活 → h_t 凸组合更新 → fp16 输出 Cast CAST_RINT），按 mCnt/nCnt 核网格分块搬运（DataCopyPad strided 2D）；
   - `SyncAll()`。
5. 核内 Cube↔Vector 由 7 类 HardEvent `SetFlag/WaitFlag` 同步（SyncM2toV / SyncVtoM3 等）。

## 3. 实现方案

### 3.1 技术路径决策

**MIX 单 Kernel（传统 Ascend C 高阶 API）**：单一 Kernel 内 Cube matmul 段（`matmul::Matmul` GM/ND，C 恒 float）+ Vector 门控段（Sigmoid/Tanh/Add/Mul/Cast），`SetScheduleMode(1)` 混排调度。选型理由：

- GRU 主体为 Recurrence 时序递推（h_{t-1}→h_t 串行依赖），matmul 为内层步骤；Blaze/tensor_api 为 MatMul 吞吐框架（且要求 CANN ≥ 9.1.0，本机 9.0.0-beta.2 无官方头文件），递推依赖使收益无法兑现，否决；
- RegBase 仅适用 DAV_3510 vector 类算子，GRU 为 MIX 结构，不适用；
- 传统 `matmul::Matmul`（C=GM/ND/float）在 950PR/DT 有官方支持矩阵，单代码路径覆盖三平台。

### 3.2 模板划分

| 模板 ID | dtype | 触发条件 | 说明 |
| --- | --- | --- | --- |
| GRU_TPL_MM_FP16_SPLIT（mmSplit=0） | float16 | input dtype == float16 | A/B=half、C=float；门控激活/h_t 更新在 float UB 计算，输出 Cast CAST_RINT 回 fp16（FP32 中间路径，AP-007）；ubSplit=6（含 half 中转 buffer） |
| GRU_TPL_MM_FP32_SPLIT（mmSplit=1） | float32 | input dtype == float32 | 全程 FP32；ubSplit=5，无 Cast 中转 |

TilingKey 分发采用 **ASCENDC_TPL 新范式**（`ASCENDC_TPL_ARGS_DECL` + `GET_TPL_TILING_KEY` + kernel 侧 `if constexpr`，禁用废弃宏 TILING_KEY_IS/BEGIN_TILING_DATA_DEF）。模式维度（定长/不定长、双向、有/无偏置、有/无 hx、train/inference）全部为 TilingData 运行时字段（kernel 内普通分支），不进入 TilingKey。

### 3.3 TilingData 结构体

```cpp
struct GruTilingData {
    int64_t tilingKey, usedCoreNum;
    // shape：timeStep/batch/inputSize/hiddenSize/totalSteps（定长 T·B / 不定长 sum(batch_size)）
    // 模式标志：isBias/isInith/isSeqLength/direction/isTraining
    // Vector tile：singleCoreM/MTail、singleCoreN/NTail、baseN/baseM、mCnt/nCnt
    TCubeTiling inputMMParam;    // M=totalSteps, N=3H, K=I
    TCubeTiling hiddenMMParam;   // M=batch, N=3H, K=H
};
```

字段与 spec 契约对应：isBias↔hasBias、isInith=0↔hx 空指针（h₀=0）、isSeqLength↔PackedSequence、direction↔bidirection、isTraining↔train 门控输出写回。

### 3.4 Host 侧 Tiling 方案

见 §2.3 Host 侧流程。要点：H 以 w_hh 列维为 canonical（L2 已转置）；UB 预算按 dtype 区分 ubSplit（6/5 + 激活临时空间倍数）；`usedCoreNum = AiCore 核数`——MM 分块上限（双路 matmul `SetDim`）、启动 block 数（`SetBlockDim`）与向量网格上界（`mCnt×nCnt ≤ usedCoreNum`，nCnt 按 `usedCore/mCnt` 整除切分）三者一致。加固（2026-11-12）：原 `usedCoreNum = AiCore×2` 而 `SetBlockDim(AiCore)` 使 MM 分块最高 2×AiCore 而仅启动 AiCore 个 block，超出分块永不计算（实测 43.7% kernel 执行存在 MM 分块丢失）；向量 nCnt 向上取整同样可致网格越界。修复后三者统一收敛于 AiCore 核数并增加网格越界兜底校验；平台参数（核数/UB/L1）使用前显式校验为正，分母为 0 与轴乘积溢出（上界 2^44）受控拒绝，各轴值限 int32 域（MM tiling M/N/K 字段）。

**已修复缺陷（2026-08-31，wave1 B）**：不定长 + hx 空指针组合在 `GruDataGetWorkspaceSize` 内未判空直接 `Contiguous` → SIGSEGV；已做最小修复（3 行判空）并增量重建 vendor 安装，ST L0_005（396 万元素）实测 maxAbs=0 通过。

**P0 已知风险（已实施钳制，2026-11-12 加固）**：DAV_3510 上 2D strided `DataCopyPad` 搬运 blockCount 存在 ~29-32 行隐式上限，超限行静默丢零；A5 UB 变大（248KB）使 baseM 可触限（fp16 H=256 时 A2≈27 vs A5≈35）。tiling 已在 UB 预算钳制之外增加 `baseM ≤ 32` 显式钳制（MAX_BASE_M_BLOCK_COUNT）；建议以 H=128/256/1024 fp16 用例回归验证触限场景。

### 3.5 Kernel 侧计算方案

**两段 matmul + 门控 Vector 链**：

| 步骤 | 计算 | 形状 | 调度 |
| --- | --- | --- | --- |
| inputMM（一次） | x·w_ih^T + b_ih | [totalSteps, I]×[I, 3H] | Cube 多核，C=float 写 workspace |
| hiddenMM（逐步） | h_{t-1}·w_hh^T + b_hh | [B, H]×[H, 3H] | Cube 逐步，C=float 写 workspace |
| Vector（逐步） | r/z/n 激活 + h_t 更新 + train 中间量写回 | [B, H] 分块 | Vector FP32，baseM×baseN UB 分块 |

**边界 case**：

| 场景 | Kernel 行为 |
| --- | --- |
| input 空 Tensor | L2 GetWorkspaceSize 短路（output/hy 及 train 门控输出回填 0、返回成功，不 launch GRU kernel；workspaceSize 取执行器申报值） |
| hx 空指针 | isInith=0 → ProcessInitHZero（h₀=0），output_h 首步写零 |
| hasBias=false | isBias=0，bi/bh 不参与计算（公式置零） |
| 不定长（PackedSequence） | isSeqLength=1，t 时刻仅前 batchSizes[t] 行有效 |
| 双向 | direction=1 反向推进（tIdx 自 T-1 递减） |
| train=false | 门控输出（r/z/n/n_h）不写回 |
| fp16 | 中间计算全 FP32（matmul C=float + Vector float UB），输出 Cast 回 fp16 |

### 3.6 API 映射

| 计算步骤 | Ascend C API |
| --- | --- |
| GEMM | `matmul::Matmul`（GM/ND，C 恒 float；REGIST_MATMUL_OBJ 注册 inputMM/hiddenMM） |
| Sigmoid/Tanh | 高阶 API `Sigmoid`/`Tanh`（fp32 UB） |
| 门控算术 | `Add/Sub/Mul/Muls/Adds` |
| 精度转换 | `Cast`（CAST_RINT，fp32→fp16 输出） |
| GM↔UB | `DataCopyPad`（strided 2D，含 P0 隐式上限风险） |
| 核间同步 | `SyncAll`（MIX 模式 4，时间步/段间） |
| 核内同步 | `SetFlag/WaitFlag`（MTE2_V/V_MTE3/MTE3_V/MTE3_MTE2/MTE2_MTE3 等 HardEvent 对） |

### 3.7 数据流设计

```text
GM x/w_ih ──inputMM──> L0C(fp32) ──> GM workspace(gi: [TS,3H] fp32)
GM h_{t-1}/w_hh ──hiddenMM(逐步)──> GM workspace(gh: [B,3H] fp32)
workspace gi/gh ──DataCopyPad──> UB(float) 门控链: sigmoid/sigmoid/tanh → h_t 凸组合
UB h_t ──Cast──> UB(half) ──DataCopyPad──> GM y/output_h(当前步)
                       └──> GM r/z/n/n_h（train 模式）
```

### 3.8 内存管理

**UB 划分（tiling 自适应）**：`ubSplit = (fp16?6:5) + multiple`（multiple = ceil(激活 tmp 需求/8KB)，典型 1）；`partUb = align32(ubSize/ubSplit)/4`（float 元素，再向下对齐 calBlockSize：fp16→16、fp32→8）；`baseN = min(align(singleCoreN), partUb)`，`baseM = min(partUb/baseN, singleCoreM)`。

| 块 | 数量 | 大小 | 用途 |
| --- | --- | --- | --- |
| buf1（ubLocal1） | 1 | baseM×align(baseN,calBlockSize)×4B | 输入侧门值（gi_r/z/n 读入）→ 复用为 h_t 输出 |
| buf2（ubLocal2） | 1 | 同上 | hidden 侧门值（gh_r/z/n）→ 复用为临时 |
| buf3（ubLocal3） | 1 | 同上 | r 门结果 → 复用为 h_prev |
| buf4（ubLocal4） | 1 | 同上 | z 门结果 |
| buf5（ubLocal5） | 1 | 同上 | n 门结果 |
| buf6（ubFp16，仅 fp16） | 1 | 上述的 1/2 | half↔float Cast 中转（GM 搬入/搬出） |
| 激活 tmp（隐式） | multiple 份分区 | 每份 ubSize/ubSplit | Sigmoid/Tanh API 内部从 TPipe 剩余空间分配 |

fp16 计 5+1 块（buf6 仅占半分区）、fp32 计 5 块；块间按 mCnt/nCnt 核网格分块搬运（DataCopyPad strided 2D）。已知贴边点：激活 tmp 预留按 fp16 口径估算（GetSigmoid/GetTanhMaxMinTmpSize 传 FP16_BYTES），而实际 Sigmoid/Tanh 作用于 float 张量，fp32 路径打满 partUb 时余量极小，靠分区取整 slack 兜底。

| GM workspace | 大小 | 说明 |
| --- | --- | --- |
| gi workspace | totalSteps×3H×4B（fp32） | inputMM C 恒 DT_FLOAT 直写 |
| gh workspace | T·B×3H×4B（fp32） | hiddenMM 逐步各占 [B,3H] 槽位 |
| 系统空间 | sysWorkspaceByteSize | matmul 系统空间 |

## 4. 性能优化

### 4.1 并行策略

- **核间**：inputMM 跨 totalSteps 行多核切分；hiddenMM/Vector 按时间步串行，步内 B×H 按 mCnt/nCnt 核网格切分（B 小于核数时对 H 二次切分）。
- **核内**：Cube 与 Vector 按 1:2 配对（usedCoreNum = AiCore×2），HardEvent 事件对同步。
- **时间步串行**：h_{t-1}→h_t 递归依赖，不可跨步并行（spec determinism 约束）。

### 4.2 流水线设计

inputMM 一次性前置（唯一大 GEMM 与时间步解耦）；时间步循环内 hiddenMM→Vector 交替，SyncAll 串行；A5 性能红利（Cube 32 核、UB 248KB）经 tiling 动态获取自动生效。

### 4.3 性能数据（950PR 实测，2026-08-25）

| 指标 | min | median | max |
| --- | --- | --- | --- |
| NPU op_us | 63.2 | 193.2 | 743.0 |
| 耗时比 npu_op/gpu（A100） | 0.526 | 1.581 | 3.841 |

瓶颈：递归主循环逐步小 GEMM（[B,H]×[H,3H]）+ 时间步 SyncAll 串行，无跨步融合。P2 候选优化（hiddenMM C=VECIN 直通 UB、DataCopyPad Compact，均 950 独有）留待 profiling 后决策。详见 `测试报告/性能报告/performance.md`。

## 5. 精度与验收

精度验证方式：**ttk 三方交叉校验 cross_check 2.1 标准 L2**（REQUIREMENTS §4.4）—— NPU vs GPU（torch）相对 CPU golden 的误差比值 mare/mere/rmse ≤ 10/2/2，small 值域计数比 ≤ 2。

### 5.1 验收结果（ttk kernel 通路，2026-08-25）

100/100 PASS（fp32 50 + fp16 50）。fp32 三项比值中位 2e-3 量级（NPU 误差远小于三方）；fp16 mare/mere 中位 1.15/0.91（与三方同为 fp16 递推水平）。详见 `测试报告/精度报告（三方）/precision_report.md`。

### 5.2 精度路径约束

FP16 输入时两路 matmul 累加输出（C 恒 float）、门控激活（sigmoid/tanh）与 h_t 更新全程 FP32，最终 Cast 回 FP16 输出（spec `numerical_stability.fp32_intermediate_for_fp16`，anti_pattern AP-007）——fp16 上溢边界 65504 用例（ST E03）验证该路径不溢出。

### 5.3 Golden 参考

golden = CPU 纯 torch 参考（fp32 用例 fp64 中间精度独立递推；fp16 用例 output/hy 与门控走带 sim_fp16 往返的小算子递推——h_prev 跨步 fp32→fp16→fp32 模拟 NPU fp16 实例 outHGm 跨步存储精度链，交付方决策保留；不借用竞品黑盒 torch._VF.gru 作为 golden）；third_party = GPU 竞品通路 `torch._VF.gru`/`nn.GRU`（原始 dtype 直调）。定义见本目录 `golden文件/gru.py`（独立参考加固版）。

## 6. 接口与数学顺序对比（torch.nn.GRU / aten::gru / aclnnGRU）及 Kernel 数据流图

### 6.1 接口参数对比（nn.GRU ↔ aten::gru ↔ aclnnGRU）

`aten::gru(input, hx, params[], has_bias, num_layers, dropout, training, bidirectional, batch_first) -> (output, h_n)`；nn.GRU 为其薄封装（模块参数按层/方向收集为 params、batch_first 在调用侧转置、h_0 默认零初始化）。

| 参数 | torch.nn.GRU | GPU（aten::gru） | aclnnGRU | 一致性 |
| --- | --- | --- | --- | --- |
| input | (T,B,I)，batch_first 时 (B,T,I)；PackedSequence | (T,B,I) 单一张量 | input：定长 (T,B,I)（batchFirst 属性改排布）/ 不定长 (sum(bs),I) | ✓ |
| 初始隐态 | h_0 可 None → 零初始化 | hx 必传 | hx 可选，空指针 = 零初始化 | ✓ 等价 |
| params | 层主序、层内先正后反、[w_ih,w_hh,(b_ih,b_hh)]，行块 [0:H)=r/[H:2H)=z/[2H:3H)=n | 同左 | 同左（L2 逐组取出并 Transpose 为 [·,3H] 供 L0） | ✓ 排布一致 |
| has_bias / num_layers / bidirectional | bool / ≥1 / bool | 同左 | hasBias / numLayers / bidirection | ✓ |
| batch_first | (B,T,·) 排布（packed 下不参与） | 同左 | batchFirst（仅定长生效；packed 下同样不参与） | ✓ |
| dropout | 层间实现，training 生效 | cuDNN 原生层间 dropout | 占位不实现 | ✗（>0 且 training 结果不同） |
| training | self.training；ForwardTraining 产出 reserve（不透明） | 同左 | train 额外输出 5 组门控中间量（r/z/n/n_h） | ⚠ 语义超集 |
| 返回 | output (T,B,D·H) + h_n (L·D,B,H) | 同左 | output + hy 同形同排布；train 模式追加 5 组门控输出 | ✓ |

### 6.2 支持场景对比

| 场景 | torch.nn.GRU | GPU（aten::gru） | aclnnGRU | 一致性 |
| --- | --- | --- | --- | --- |
| 定长 / batch_first / 双向 / 多层 / 无 bias | ✓ | ✓ | ✓ | ✓ |
| PackedSequence | ✓ | ✓（aten::gru.data + batch_sizes） | ✓（batchSizes 不定长模式） | ✓ |
| dtype | fp32 / fp16 / bf16（+TF32） | 同左 | fp32 / fp16 | ✗ bf16 |
| 非连续输入 | 内部处理 | — | 内部转连续（Contiguous） | ✓ |
| dropout>0 多层训练 | ✓ | ✓ | ×（占位） | ✗ |

### 6.3 数据处理顺序对比

门控公式、权重行块顺序（[0:H)=r、[H:2H)=z、[2H:3H)=n）、两路相加顺序（先 ih 后 hh）、凸组合、递推方向、packed 不活跃行语义——与 torch/cuDNN **逐项一致**。唯一实质差异：**gi 计算时机**——GPU（cuDNN）每时间步 [x;h] 拼接单次 fused GEMM，本实现全部时间步 gi 一次性前置（[TS,I]×[I,3H] 大 GEMM）+ 时间步内仅 hiddenMM；数学恒等（仅浮点累积顺序不同）。

### 6.4 中间数据类型对比

| 环节 | GPU（cuDNN） | 本实现 | 一致性 |
| --- | --- | --- | --- |
| fp16 GEMM 累加 | fp32 | fp32 | ✓ |
| 中间 workspace | — | gi/gh 恒 fp32（C=DT_FLOAT） | ✓ |
| 门控链计算 | fp32 累加口径 | UB 内全 FP32 | ✓ |
| 状态/输出存储 | fp16 | CAST_RINT 回 fp16 | ✓（实测 mere_ratio≈1） |

fp16 路径同构（fp16 存储 + fp32 计算），中间类型一致；fp32 全程 fp32。

### 6.5 Kernel 数据流图（GruFP32，标注 shape/dtype；fp16 路径为主线，fp32 路径同形无 Cast）

```mermaid
flowchart TD
    classDef gm fill:#E8F0FE,stroke:#1a73e8
    classDef aic fill:#FCE8E6,stroke:#d93025
    classDef aiv fill:#E6F4EA,stroke:#188038
    classDef ws fill:#FEF7E0,stroke:#f9ab00
    X["x\n定长[T,B,I]/紧凑[TS,I]\nfp16|fp32"]:::gm --> M1["① inputMM(AIC)\nfp32累加"]:::aic
    WI["wi[I,3H]\nfp16|fp32"]:::gm --> M1
    BI["bi[3H]\nfp16|fp32"]:::gm --> M1
    M1 -->|"gi[TS,3H] fp32"| W1[("workspace gi")]:::ws
    W1 -->|"逐行[calcM,3H] fp32\nDataCopyPad 2D"| V["③ Vector(AIV,FP32)\nr=σ(gi_r+gh_r)\nz=σ(gi_z+gh_z)\nn=tanh(gi_n+r⊙hn)\nh_t=(1−z)n+z·h_prev"]:::aiv
    M2["② hiddenMM(AIC,逐步t)\nfp32累加"]:::aic -->|"gh[B,3H] fp32"| W2[("workspace gh")]:::ws
    WH["wh[H,3H]\nfp16|fp32"]:::gm --> M2
    BH["bh[3H]"]:::gm --> M2
    W2 -->|"gh[calcM,3H] fp32"| V
    HP["h_prev[B,H]\nfp16→Cast fp32"]:::gm --> V
    BS["batchSizes[T] int64"]:::gm -.->|"每步行裁剪/前缀和偏移"| V
    V -->|"h_t[B,H] fp32"| C["Cast(CAST_RINT)"]:::aiv
    C -->|"y[t][B,H] fp16"| O1["y\n定长[T,B,H]/紧凑"]:::gm
    C -->|"output_h[t][B,H] fp16"| O2["output_h\n定长[T,B,H]/紧凑[B,H]"]:::gm
    C -.->|"train:r/z/hn/n[B,H] fp16×4"| O3["门控中间量"]:::gm
    C -.->|"h_prev(t+1)[B,H] fp16"| HP
```

时间步节奏：`hiddenMM → SyncAll → Vector → SyncAll`（MIX 调度，AIC=GEMM、AIV=门控链，HardEvent 核内同步）。
