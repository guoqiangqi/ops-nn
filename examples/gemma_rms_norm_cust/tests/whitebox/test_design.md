# GemmaRmsNormCust 白盒测试设计

> 平台：Ascend950PR / DAV_3510 / arch35 / regbase，64 核，UB 可用 240KB（245760B）。
> 算子族：broadcast + reduce 复合（RMSNorm over R 轴，gamma 广播）。
> 上游：Agent A（path_list.json 26 路径）+ Agent B（interface_space.json）+ Agent C（low_configs.json 25 网络 shape）。
> 用户固定用例分布：130 = small 10 + medium 70 + large 20 + disputed_main 20 + error_cases 5 + epsilon_sweep 5。
> （Step-4 闸门后用户追加：error_cases 4→5 新增 D2 reject probe；新增 epsilon_sweep 组 5 例。基线 124 + 6 = 130。）

## 1. 输入概览

| 输入类别 | 是否提供 | 说明 |
|----------|----------|------|
| torch 接口 | 是 | interface_space.json（Agent B）：x/gamma REQUIRED，epsilon OPTIONAL |
| tiling 代码 | 是 | path_list.json source_constraints C1–C27（Agent A 结构化） |
| kernel 代码 | 是 | path_list.json branch_tree + paths P1–P26（Agent A 结构化） |
| 资料描述 | 是 | aclnnGemmaRmsNormCust.md / REQUIREMENTS.md（Agent B citation） |

## 2. 事实摘要

| 项目 | 结论 | 来源类别 | 类型 |
|------|------|----------|------|
| dtype 合法集 | {FP32, FP16, BF16} | interface | 枚举 |
| rstd dtype | 恒 FP32（与 x 无关） | C7 | 硬约束 |
| y dtype | == x.dtype | C6 | 硬约束 |
| gamma dtype | == x.dtype | C5 | 硬约束 |
| gamma.shape | == x.shape[n:]，n=x.rank-gamma.rank | C4 | 硬约束 |
| x.rank / gamma.rank | [1,8]，gamma.rank<=x.rank | C1/C2/C3 | 范围 |
| TilingKey | RANK∈{4,8} × isTailR∈{0,1} 仅此两维 | C23/C24 | 派生 |
| core-split 轴 | A = prod(x.shape[:n])；usedCoreNum=min(64,aTotal) | C15 | 派生 |
| UB-tile 轴 | R = prod(x.shape[n:])；rChunk=6784(fp32)/5568(b16) | C16 | 派生 |
| 指令对齐 | VL_FP32=64；ReduceSum srcInner BLOCK_ELEM_FP32=8 | C18/C19/C20/C21 | 派生 |
| epsilon | OPTIONAL，默认 1e-6，无 range guard，不驱动分支；epsilon_sweep 组专扫特殊值 | interface | 映射（仅 epsilon_sweep）/ 其余默认 |

## 3. 代码路径全景

```
gemma_rms_norm_cust (Ascend950PR / DAV_3510 / arch35 / regbase)
├── [host] RANK 模板分派 (C23)
│   ├── x.rank<=4 → TilingData4 + RANK_4 binary ... P1 (group medium)
│   └── x.rank∈[5,8] → TilingData8 + RANK_8 binary ... P2 (group disputed_main)
├── [host] isTailR 主路径
│   ├── isTailR=1 → Pattern::Reduce::AR ... P3 (group medium) [主路径]
│   └── isTailR=0 → Pattern::Reduce::RA ... P4 [DISPUTED/unreachable, C24]
├── [host] dtype 分派
│   ├── FP32 → 无 Cast, rChunk=6784 ... P5 (medium)
│   ├── FP16 → Cast NONE/RINT, rChunk=5568 ... P6 (medium)
│   └── BF16 → Cast NONE/RINT, rChunk=5568 ... P7 (medium)
├── [核切分] A 轴 usedCoreNum=min(64,aTotal) (C15)
│   ├── usedCoreNum<=1 → single core ... P8 (small)
│   ├── usedCoreNum>1 → multi core ... P9 (medium)
│   ├── aTotal%usedCoreNum!=0 → tail cores ... P10 (medium)
│   └── aTotal%usedCoreNum==0 → no tail ... P11 (large)
├── [UB 切分] R 轴 rChunk (C16/C17)
│   ├── rTotal<=rChunk → 单 chunk, BUCKET=0 ... P12 (small)
│   ├── rTotal>rChunk & %==0 → 多 chunk 无尾 ... P13 (large)
│   ├── rTotal>rChunk & %!=0 → 多 chunk 有尾 ClearChunkExtension ... P14 (large)
│   ├── rChunk<rTotal<=4*rChunk → BUCKET=1 cacheCount 2..3 ... P15 (medium)
│   ├── 4*rChunk<rTotal<=16*rChunk → BUCKET=2 cacheCount<=5 ... P16 (large)
│   └── rTotal>16*rChunk → BUCKET=3 kErrCacheCountOverflow ... P17 [DISPUTED/host-reject → error_cases rtotalbucket3_overflow probe]
├── [host gate] aChunkAlign*cacheCount*4>16384 → kTilingFail ... P18 [dead/reject]
├── [空张量] DetectEmpty
│   ├── aTotal==0 → EMPTY_A 快速返回 ... P19 (disputed_main)
│   └── rTotal==0 → EMPTY_R rstd=NaN y=NaN ... P20 (disputed_main)
├── [指令对齐] R innermost
│   ├── rLen%64==0 → 对齐 full mask ... P21 (medium)
│   ├── rLen%64!=0 → UpdateMask 尾 partial ... P22 (medium)
│   └── rValid%8!=0 → ReduceSum srcInner pad ... P23 (medium)
├── [reduce 树] rLoopCntTotal>=2 → bisection Phase A pair + Phase B single ... P24 (large)
├── [数据相关] IsInf(x) → y=x passthrough, else y=x*rstd*gamma ... P25 (disputed_main)
└── [广播搬运] kRank>5 → NDDMA MultiCopyParams 预计算 ND=5 cap + 外层 C++ fold；运行期广播经 DataCopyPad/stride 拷贝路径实现（非 NDDMA 硬件广播）... P26 (disputed_main, RANK_8)
```

共 26 条路径，分为 6 个 group（small/medium/large/disputed_main/error_cases/epsilon_sweep）。
其中 reachable=23，disputed=2（P4, P17），dead=1（P18）。

## 4. 关键派生变量

| 变量 | 公式 | 依赖项 | 是否参与分支 | 来源 |
|------|------|--------|--------------|------|
| aTotal | prod(x.shape[:n]) | x.shape, n | 是（核切分） | C15 |
| rTotal | prod(x.shape[n:]) == prod(gamma.shape) | x.shape, gamma.shape | 是（UB切分） | C16 |
| n | x.rank - gamma.rank | x.rank, gamma.rank | 是（A/R 切点） | C4 |
| usedCoreNum | min(64, aTotal) | aTotal, coreNum=64 | 是（P8/P9） | C15 |
| rChunk | PerBufElems(dtype) = 6784(fp32)/5568(b16) | dtype | 是（UB loop） | C16 |
| rLoopCntTotal | CeilDiv(rTotal, rChunk) | rTotal, rChunk | 是（P12/P13/P24） | C17 |
| rTotalBucket | 0/1/2/3 按 rChunk/4x/16x 分桶 | rTotal, rChunk | 是（TilingKey） | tiling.h:300-305 |
| cacheCount | ceil(log2(rLoopCntTotal))+1（host） | rLoopCntTotal | 是（gate C12） | tiling.h:249-253 |
| bisectionPos_ | FindNearestPower2(rLoopCntTotal)（**kernel**） | rLoopCntTotal | 是（reduce 树几何） | impl.h:375（见 X1） |
| isTailR | host 恒置 1 | — | 否（恒定） | C24 |

> ⚠ X1：bisectionPos host(rLoopCntTotal/2) 与 kernel(FindNearestPower2) 公式不一致，期望几何用 **kernel** 公式。
> ⚠ X3：coreNum 生产路径用 64（GetCoreNumAiv），tiling.h 默认 24 仅 host-UT。核切分阈值用 64。

## 5. 测试关注点（groups）

### 5.1 small（目标 10 例）
**路由条件**：A*R < 200K 元素；多落 usedCoreNum<=1（P8）+ rTotal<=rChunk 单 UB chunk（P12, BUCKET=0）。
**约束**：gamma.shape==x.shape[n:]（C4）；rstd FP32（C7）；A*R<200000。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float32 / float16 / bfloat16 | attr | interface |
| ndim | 1 / 2 / 3 | attr | C1 |
| A | branch_split 64 (×2) → 63/64/65/128 | core_split | C15 tiling.cpp:395 |
| R | alignment 64 + branch_split 6784 | ub_tile / instruction_align | C16/C18 |
| data_range | normal/zero/negative/tiny_pos | attr | 模板指引 |

**预估组合数**：~10（受 <200K 上限与单核窗口收窄）

### 5.2 medium（目标 70 例）
**路由条件**：1M < A*R < 20M 元素；多核满载 + 尾核（P9/P10）；R 落 BUCKET=1（P15）；AR 主路径（P3）；三 dtype 全覆盖；指令对齐/非对齐 + ReduceSum srcInner pad（P21/P22/P23）。
**约束**：A*R∈(1M,20M)；fp16/bf16 时 R<=16*5568=89088，fp32 时 R<=16*6784=108544（C12 cacheCount<=5）。

> ⚠ WARN-1 枚举强制要求（R 必须驱动进 bucket1）：medium 的 _kernel_focus 与 _routes_paths 声称聚焦 BUCKET=1（P15 多 UB-loop），但若枚举器仅从 R<=rChunk 的种子 shape 上采样，70 例会大量落在 BUCKET=0（R<=rChunk=6784 fp32 / 5568 b16，即 P12 单 chunk），P15/P21/P22/P23 多 UB-loop 与指令对齐路径将欠覆盖、整组退化为 small 行为。**枚举器 MUST 把 R 驱动进 (rChunk, 4*rChunk]**，即 R>6784(fp32)/5568(b16)，使 **>=约 25 / 70** 的 medium 用例命中 bucket1（rLoopCntTotal>=2，cacheCount 2..3）。param_def 中 medium 的 R.thresholds 已新增 rChunk 与 4*rChunk（per-dtype）两个阈值锚点，枚举器须在两阈值之间取样而非只在 rChunk 以下取样；不得违反 medium 元素门（A*R∈(1M,20M)）。可用 bucket1 R 样例：fp32 {8192,13568,20480,27136}、b16 {8192,11008,13568,22272}。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float32 / float16 / bfloat16 | attr | interface |
| ndim | 2 / 3 | attr | C1 |
| A | branch_split 64 (×2,4) + divisor 64 → 64/65/128/256 | core_split | C15/P10 |
| R | branch_split 6784 (×2) + align 64 + align 8 | ub_tile / instruction_align | C16/C20/C21 |
| data_range | normal/zero/negative/extreme/tiny_pos/all_ones | attr | 模板指引 |

**预估组合数**：~70（最大组，dtype×A×R×data_range 笛卡尔后由引擎采样上采到 70）

### 5.3 large（目标 20 例）
**路由条件**：20M < A*R < 50M 元素；多核满载无尾（P11）；R 落 BUCKET=2（P16, cacheCount<=5）；多 UB R-loop 有/无尾（P13/P14）；bisection Phase A+B（P24, rLoopCntTotal>=2）；RANK_8 模板（P2，经 3D/4D shape）。
**约束**：A*R∈(20M,50M)；R∈(4*rChunk, 16*rChunk]。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float32 / float16 / bfloat16 | attr | interface |
| ndim | 2 / 3 / 4 | attr | C1 |
| A | branch_split 64 (×2,4) + divisor 64 | core_split | C15/P11 |
| R | branch_split 27136 (×2) + divisor 6784 + align 64 | ub_tile | C16/C12 |
| data_range | normal/zero/negative/extreme | attr | 模板指引 |

**预估组合数**：~20

### 5.4 disputed_main（目标 20 例）
**路由条件**：退化/边界场景（对标 lamb 参考）。按 disputed_scenario 编码场景分类法。
**约束**：按场景 if-then（见 param_def constraints）。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float32 / float16 / bfloat16 | attr | interface |
| disputed_scenario | all_scalar_degenerate / partial_axis_bcast / special_shape_combo / empty_A / empty_R / inf_nan_boundary | scenario | P19/P20/P25/P26 |
| ndim | 1 / 2 / 4 / 5 / 6 / 8 | attr | C1/C23 |
| data_range | normal/zero/with_inf/with_nan/all_ones | attr | P25/boundary_semantics |

场景→路径映射：
- all_scalar_degenerate → 全单元素 shape=(1,)/(1,1,…) → P8/P12 退化
- partial_axis_bcast → gamma.rank < x.rank（n>0），gamma 覆盖更少维 → C4
- special_shape_combo → rank=4/5/6/8 极端，RANK_8 NDDMA MultiCopyParams 预计算 + ND=5 fold；gamma 广播经 DataCopyPad/stride 拷贝路径实现（WARN-3：非 NDDMA 硬件广播，partial_axis_bcast 用例应断言 gamma-broadcast-over-A 语义而非 NDDMA 专属行为） → P2/P26
- empty_A → 某 x.shape[:n]==0 → aTotal=0 快速返回 → P19
- empty_R → 某 x.shape[n:]==0 → rTotal=0, rstd=NaN, y=NaN → P20
- inf_nan_boundary → with_inf（Inf passthrough P25）/with_nan（NaN 传播）

**预估组合数**：~20（6 场景 × dtype 抽样）

### 5.5 error_cases（目标 5 例）
**路由条件**：host/infershape 拒绝；expect_failure=true，跳过 kernel；断言 aclnn-API 边界返回码。

| error_scenario | 触发条件 | expected_err_code | 来源 |
|----------------|---------|-------------------|------|
| dtype_rejected | x.dtype=DOUBLE（未注册） | 161002（aclnn-layer contract） | def.cpp:23 |
| dtype_mismatch | gamma.dtype != x.dtype | 161002（aclnn-layer contract） | C5 |
| main_shape_mismatch | gamma.shape != x.shape[n:] | 561002 INNER_TILING（aclnn-layer contract） | C4 |
| rank_overflow | x.rank=9 > 8 | 561002（aclnn-layer contract） | C1/C11 |
| rtotalbucket3_overflow | R>16*rChunk（fp32 R=131072>108544），cacheCount=CeilLog2(rLoopCnt)+1>5 → host kErrCacheCountOverflow | 561002 INNER_TILING（aclnn-layer contract） | D2/P17 C12 |

> **D2 probe（用户追加，第 5 例 rtotalbucket3_overflow）**：来自 disputed 路径 P17（rTotalBucket=3，未确认项 #2）。触发条件为 R 足够大使 cacheCount(=CeilLog2(rLoopCnt)+1)>5，即 R>16×rChunk；fp32 rChunk≈6784 → R>~108544。低配取 x=[4,131072]（R=131072 巨大、aTotal=4 极小），host 在 kernel 前返回 kErrCacheCountOverflow（C12）。期望：GetWorkspaceSize 返回非 ACL_SUCCESS（host reject）；expected_err_code 文档化为 561002 INNER_TILING（aclnn-layer contract，断言点 `aclnnGemmaRmsNormCustGetWorkspaceSize` 边界，与 WARN-2 一致）。本例将未确认项 #2 的 D2 建议落地为显式 reject 断言。

> ⚠ WARN-2 错误码契约层归属（aclnn-layer contract，断言边界修正）：字面量 161002（ACLNN_ERR_PARAM_INVALID）/ 561002（ACLNN_ERR_INNER_TILING_ERROR）**仅存在于 aclnn 接口层**（aclnn_doc:50-52）。op_host 源码并不发射这些整数：tiling.cpp ValidateInputShapes 返回 TilingStatus 枚举（kErrDtypeMismatch=13 / kErrShapeMismatch=12 / kErrRankOutOfRange=15，tiling.h:89-94），op_host tiling.cpp:149-154 把所有非 OK 状态**统一塌缩为 ge::GRAPH_FAILED**——故在 host-tiling 层 dtype_mismatch 与 rank_overflow 表现为同一个 GRAPH_FAILED，161002-vs-561002 的区分由未提供的 aclnn wrapper / op_api 层做出。因此 161002 dtype / 561002 shape+rank 的拆分是一条 **aclnn-layer contract（假设，不可从 op_host 源验证）**。**pytest MUST 在 `aclnnGemmaRmsNormCustGetWorkspaceSize` 边界断言返回码（非 ACL_SUCCESS）**，而非在 GetWorkspaceSize/tiling 内部断 GRAPH_FAILED；对标 lamb 参考的同类注记。另注：dtype_rejected（DOUBLE）实为 aclnn/OpDef DataType 检查层在 tiling 前拒绝（与 161002 一致但机制不同于其余 dtype 检查）。

**预估组合数**：5（固定；含 D2 reject probe）

### 5.6 epsilon_sweep（目标 5 例）
**路由条件**：epsilon 特殊值扫描（其余 5 组 epsilon 恒为默认 1e-6，此组专扫）。固定在一个代表性 MEDIUM fp32 shape 上（x=[1024,1024]，gamma=[1024]，elem≈1.05M，落 1M–20M 元素带），每个 epsilon 值恰好产生 1 例 → 5 例。dtype=fp32。属**有效输出用例（非错误）**，但 golden 必须按 epsilon 值分别处理。
**约束**：A*R∈(1M,20M)（代表 shape elem=1048576）；gamma.shape==x.shape[n:]（C4）；rstd FP32（C7）。

| 维度 | 值或边界 | 轴角色 | 来源 |
|------|---------|--------|------|
| dtype | float32 | attr | interface |
| epsilon | 0.0 / -1.0 / inf / nan / 1e-7 | attr（扫描） | 用户追加 |
| data_range | normal | attr | 固定 |

每个 epsilon 值的期望 golden 行为：

| epsilon | 期望语义 | golden 处理 |
|---------|---------|------------|
| 0.0 | rstd = 1/sqrt(mean(x^2))（无 eps 平滑） | 直接 1/sqrt(mean(x^2))，正常 normal 数据下有限 |
| -1.0 | mean(x^2)+eps 可能为负 → sqrt(负)=NaN | 文档化 NaN 传播：当 mean(x^2)<1 时 rstd=NaN，y=NaN |
| inf | mean(x^2)+inf=inf → rstd=1/sqrt(inf)→0 → y→0 | y 全 0 |
| nan | mean(x^2)+nan=nan → rstd=NaN → y=NaN | NaN 传播 |
| 1e-7 | 精度边界微小 eps（默认 1e-6 的 1/10） | 接近 eps=0 但保留极小平滑，精度边界 |

> 说明：epsilon 的 inf/nan/字符串值由枚举引擎按 list 值原样枚举（不做解析），param_def 中以 `[0.0, -1.0, "inf", "nan", 1e-7]` 表达。desc_rules 使每例自描述。本组将未确认项 #4（epsilon 特殊值扫描）落地。

**预估组合数**：5（固定；epsilon 5 值 × 单一 shape/dtype）

## 6. 执行模式分析

### 轴映射
| 执行层级 | 映射轴 | 控制变量 | 来源 |
|---------|--------|---------|------|
| 分核 | A = prod(x.shape[:n]) | usedCoreNum=min(64, aTotal) | C15 tiling.cpp:395 |
| UB 切分 | R = prod(x.shape[n:]) | rLoopCntTotal=CeilDiv(rTotal, rChunk) | C16/C17 |
| 指令对齐 | R innermost | repeatTimes=CeilDiv(rLen, VL_FP32=64) | C18/C19 |
| ReduceSum srcInner | R innermost | rAlign=CeilAlign(rValid, BLOCK_ELEM_FP32=8) | C20/C21 |

### 三层覆盖策略
| 层级 | 模式 | 触发条件 | 对应维度取值 |
|------|------|---------|-------------|
| 分核 | 未开满核 | aTotal < 64 | A=1, A=63（small） |
| 分核 | 开满核无尾核（单倍） | aTotal == 64 | A=64 |
| 分核 | 开满核无尾核（多倍） | aTotal == k*64 | A=128, A=256（medium/large） |
| 分核 | 开满核有尾核 | aTotal % 64 != 0 | A=65（medium P10） |
| UB | 单 pass | rTotal <= rChunk | R<=6784（small P12, BUCKET=0） |
| UB | 多 pass 无尾 | rTotal>rChunk 且整除 | R=2*6784（large P13） |
| UB | 多 pass + 尾块 | rTotal>rChunk 且不整除 | R=6785, R=13569（large P14） |
| 指令 | 对齐 | rLen % 64 == 0 | R=4096, R=2048（P21） |
| 指令 | 非对齐 | rLen % 64 != 0 | R=k*64-1（P22） |
| ReduceSum | srcInner pad | rValid % 8 != 0 | R=k*8±1（P23） |

> Bucket 边界（fp32）：rChunk=6784，4x=27136，16x=108544。
> Bucket 边界（b16）：rChunk=5568，4x=22272，16x=89088。

## 7. 未确认项

以下内容无法从当前输入中确认，**需要用户决定**：

| # | 问题 | 原因 | 建议处理 |
|---|------|------|---------|
| 1 | D1/P4：ARA fallback（isTailR=0）binary 已注册且 kernel 实现 Pattern::Reduce::RA，但 host TilingFuncImpl 恒置 td.isTailR=1（C24），当前接口/tiling **无法到达**该 binary | host 不下发 isTailR=0，无合法输入能触发 | 标记 disputed/unreachable；**建议忽略**（不纳入 124 用例）。如需覆盖须改 host tiling 或直调 kernel——需用户确认是否额外补测 |
| 2 | D2/P17：rTotalBucket=3（rTotal>16*rChunk）host 返回 kErrCacheCountOverflow（C12），TilingKey schema 保留 bucket=3 但无 kernel binary 处理 | host 在 kernel 前拒绝；属 reject 路径而非可运行路径 | **已采纳（用户 Step-4 后确认）**：新增 error_cases 第 5 例 `rtotalbucket3_overflow`（x=[4,131072] fp32，R>108544），显式断言 host reject（非 ACL_SUCCESS，561002 契约）。error_cases 4→5。见 §5.5。 |
| 3 | D3/P26：rank 1-3 pad 到 RANK_4 模板，rank 5-7 pad 到 RANK_8 模板；NDDMA ND=5 cap 仅在 RANK_8 binary 上 engage | OpDef DynamicRankSupportFlag(true) 声明 rank 1-8，但只有 {4,8} 两个 binary，其余 rank 走模板 padding | **已解析为 reachable**（仅模板填充，非真争议）。已在 disputed_main special_shape_combo 覆盖 rank 5/6/8。无需用户额外决策，仅告知 |
| 4 | epsilon 特殊值是否扫描 | epsilon OPTIONAL 默认 1e-6，无 range guard，无 tiling/kernel 分支 keys on eps | **已采纳（用户 Step-4 后确认）**：新增 epsilon_sweep 组 5 例，在 x=[1024,1024] fp32 上扫 epsilon∈{0.0,-1.0,inf,nan,1e-7}；attribute_diff epsilon 由 excluded 改 mapped，其余 5 组仍默认 1e-6。见 §5.6。 |

> Step 2 完成后，将此表展示给用户，等用户逐条确认或补充后再继续（Step 4 闸门）。

## 8. 设计估算

| 项目 | 值 | 说明 |
|------|----|------|
| 总用例数 | 130 | small10 + medium70 + large20 + disputed20 + error5 + epsilon_sweep5 |
| reachable 路径 | 23 / 26 | 见 path_list.json reachability |
| disputed 路径 | 2（P4, P17） | 未确认项 1、2 |
| dead 路径 | 1（P18） | host TILING_FAIL，不枚举 |
| dtype 覆盖 | FP32 / FP16 / BF16 | 三 dtype 全覆盖 |
| 核切分模式 | 未满核 / 满核单倍 / 满核多倍 / 满核尾核 | A 轴 64 阈值 + 倍数 |
| UB 模式 | 单 chunk / 多 chunk 无尾 / 多 chunk 尾 / bucket 0-2 | R 轴 rChunk 分桶 |
| 指令模式 | 对齐 / 非对齐 / srcInner pad | VL_FP32=64 / BLOCK_ELEM_FP32=8 |
| 错误码覆盖 | 161002 / 561002（aclnn-layer contract） | dtype_rejected/mismatch + shape_mismatch/rank_overflow + rtotalbucket3_overflow（D2/P17）；断言点为 aclnnGemmaRmsNormCustGetWorkspaceSize 边界（WARN-2） |
| epsilon 覆盖 | 0.0 / -1.0 / inf / nan / 1e-7（其余组默认 1e-6） | epsilon_sweep 组在 x=[1024,1024] fp32 上专扫 5 特殊值；attribute_diff 由 excluded 改 mapped |

## 9. 验证结论 (Step 3 Verification Conclusions)

> 独立交叉验证（test-design-checker 角色）结果：**4 pass / 4 warn / 0 fail**，verdict = pass_with_warnings / READY。
> 报告：`tests/whitebox/verification_report.json`。无 fail 级阻断；所有可达性判定（P4/P17/P18/P26）已独立对源确认。
> 本节记录每条 warn 的处置，并落地两处可执行设计修正（WARN-1 medium R 桶、WARN-2 错误码契约层）。验证时 group 目标数为基线 124（small10 + medium70 + large20 + disputed20 + error4）；Step-4 闸门后用户追加 error_cases 第 5 例（D2 probe）+ epsilon_sweep 5 例，现 group 目标数为 small10 + medium70 + large20 + disputed20 + error5 + epsilon_sweep5 = 130。

| # | warn | 严重度 | 处置 | 落点 |
|---|------|--------|------|------|
| WARN-1 | medium 低配 R 多落 R_TOTAL_BUCKET=0（R<=rChunk），未命中所声称的 bucket1（P15 多 UB-loop） | medium | **已修**：§5.2 新增枚举强制要求——R 必须驱动进 (rChunk,4*rChunk]，>=约 25/70 命中 bucket1；param_def medium R.thresholds 新增 rChunk 与 4*rChunk（per-dtype）锚点 + `_warn1_bucket1_drive` 说明，强制枚举器在两阈值间取样。不破坏 medium 元素门 (1M,20M)。 | test_design.md §5.2；param_def.json medium.params.R |
| WARN-2 | 错误码 161002/561002 仅存在于 aclnn 层，op_host 把所有非 OK 状态塌缩为 GRAPH_FAILED | medium | **已修**：§5.5 将 161002 dtype / 561002 shape+rank 标注为 **aclnn-layer contract（假设）**；pytest MUST 在 `aclnnGemmaRmsNormCustGetWorkspaceSize` 边界断言非 ACL_SUCCESS（对标 lamb 参考），不在 host-tiling 内部断 GRAPH_FAILED。param_def error_cases 每条 expected_err_code 补 `_layer` 注记。 | test_design.md §5.5；param_def.json error_cases |
| WARN-3 | P26 NDDMA「硬件广播」过度声称，impl.h 运行期实为 DataCopyPad/stride 拷贝 | low | **已修（仅措辞，覆盖不变）**：路径全景 §3 与 §5.4 special_shape_combo 改为「广播经 DataCopyPad/stride 拷贝路径实现（非 NDDMA 硬件广播）」；partial_axis_bcast 用例应断言 gamma-broadcast-over-A 语义。无用例增删。 | test_design.md §3、§5.4 |
| WARN-4 | reduce/broadcast 复合覆盖软点（与 WARN-3 同源，每分支 >=1 用例，不阻断） | low | 同 WARN-3 处置；每条 reduce/broadcast 分支均有 >=1 用例，无零覆盖，无需增删。 | — |

### X1 矛盾解析（已记录，影响 large-group P24 golden 几何）
- **X1（bisectionPos host vs kernel）**：host `tiling.cpp:604 td.bisectionPos=rLoopCntTotal/2`，kernel `impl.h:375 bisectionPos_=FindNearestPower2(rLoopCntTotal)`，**kernel 忽略并重算 td.bisectionPos**。结论：large-group P24 golden 的 reduce-tree 几何 **MUST 用 kernel 的 FindNearestPower2 公式**，**不得**用 host td.bisectionPos。
- **X2（cacheCount host vs kernel）**：host `CeilLog2(rLoopCntTotal)+1` 驱动 kCacheCountMax=5 reject 与 rTotalBucket；kernel `CalLog2(FindNearestPower2(rLoopCntTotal))+1`（impl.h:378）确定 cache 树尺寸。非 2 幂 rLoopCntTotal 时二者可差 1——不改可达性/分桶，但影响 P24 cache 树 golden。结论：large-group P24 cache 树 golden 同样 **用 kernel 的 FindNearestPower2/CalLog2 二分公式**，非 host td.bisectionPos。
- **X3（coreNum 64 vs 24）**：生产 GetCoreNumAiv()=64；tiling.h:47 默认 24 仅 host-UT。pytest 不得继承 24，A 轴 branch_split 阈值用 64。

> 综合 verdict：READY for case enumeration。WARN-1/WARN-2 为可执行修正（已落地于本文件与 param_def.json），WARN-3/WARN-4 为措辞修正（不改覆盖）。X1/X2 为 large-group P24 golden 生成约束（已记录）。
