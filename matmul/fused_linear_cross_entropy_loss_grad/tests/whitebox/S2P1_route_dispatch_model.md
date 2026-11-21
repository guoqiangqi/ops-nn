# S2P1 Route Dispatch Model — fused_linear_cross_entropy_loss_grad（A5 / DAV_3510）

> 生成阶段：Step 2 Phase 1 Task A Step 1。
> 分析对象：A5 arch35 实现（op_host/fused_linear_cross_entropy_loss_grad_tiling.cpp 分发桩 + op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp tiling 入口 + op_kernel/arch35/fused_linear_cross_entropy_loss_grad.cpp kernel dispatch 入口）。
> 平台上下文：npu_arch=DAV_3510（arch35），soc_version=ASCEND950，chip_model=Ascend950PR，core_count=64（AIV，AIC=32，AIC:AIV=1:2），ub_size=248KB（253952B，ASCEND950 无预留：GetCoreMemSize(UB)=ini_ub_size=253952B），CANN 9.0.1。

## P2 最小片段例外记录

- 读取文件：`op_kernel/arch35/flceg_tiling_key.h`（source scope 标记 P2）。
- 读取理由：必填产物字段 `tiling_key_formula` 与 kernel 模板分支目录依赖常量 `FLCEG_MODE_HIGH_PERF / FLCEG_MODE_MEM_SAVE / FLCEG_T_IN_FP16 / FLCEG_T_IN_BF16 / FLCEG_T_IDX_INT64 / FLCEG_T_IDX_INT32` 的定义值，P0/P1 源码（tiling 分发桩、arch35 tiling、kernel dispatch 入口）只引用不定义，无法获得。
- 读取范围：仅常量定义与 TPL 声明宏（flceg_tiling_key.h:34-66），未展开 kernel 模板实现，未跟随 include。
- 源码证据：flceg_tiling_key.h:34-39（常量值）、:41-42（KEY 公式 `KEY = mode*4 + inDtype*2 + idxDtype`，声明顺序 T_IDX(bit0)→T_IN(bit1)→MODE(bit2)）、:58-66（8 组合全实例化 `FLCEG_TPL_ALL_KEY_SEL`）。

## 1. Case Values 字段集合与语义

### case_values_scope

- 纳入标准：字段必须（a）参与或控制 tiling 侧路径判断，（b）表达独立的输入构造自由度。字段集合对所有 route case 固定，不按分支裁剪。
- 排除规则：可由 `case_values` 或平台上下文机械推导的变量（模板编码值、tilingKey、blockDim 等）不进入 `case_values`；与代表字段表达同一自由度的等价变量不进入；不参与 route 判断、仅影响 tiling data 的变量（v、cb、stripe 计数等）不进入；接口层构造字段（完整 materialized shape、rank、output shape）不进入。
- 命名规则：`case_values` 变量名与 tiling 侧源码变量名保持一致。

### case_values_fields

| 字段 | 类型 | 来源（tiling 源码变量） | 语义 |
|---|---|---|---|
| `memSave` | bool | `const bool memSave = (softmaxTensor == nullptr)`（arch35 tiling:166） | 模式开关：softmaxOptional（index 7）是否缺省。true=省显存模式（softmax 缺省，logitsMax/sumExp 必填），false=高性能模式（softmax 提供） |
| `inDtype` | enum {DT_FLOAT16, DT_BF16} | `const ge::DataType inDtype = context->GetInputTensor(FLCEG_INPUT_IDX)->GetDataType()`（arch35 tiling:169） | input/grad/weight/softmax 等 T_IN 面 dtype，参与 dtype 防御分支与 TilingKey bit1 |
| `idxDtype` | enum {DT_INT64, DT_INT32} | `const ge::DataType idxDtype = context->GetInputTensor(FLCEG_TARGET_IDX)->GetDataType()`（arch35 tiling:170） | masked_target dtype，参与 dtype 防御分支与 TilingKey bit0 |
| `bt` | int ≥ 0 | `const uint64_t bt = inputShape.GetDim(0)`（arch35 tiling:160） | input.shape[0]（token 数）。参与短路分支（bt==0）与 GEMM M/K 面 |
| `h` | int ≥ 0 | `const uint64_t h = inputShape.GetDim(1)`（arch35 tiling:161） | input.shape[1]（hidden 维）。参与短路分支（h==0）与 GEMM N 面 |

### field_semantics

- `memSave`：输入构造语义＝是否向算子提供可选输入 softmax（INDEX_7）。route 作用＝决定 MODE 模板维度（FLCEG_MODE_MEM_SAVE=1 / FLCEG_MODE_HIGH_PERF=0）、tiling 内 fwd/stripe 子分支是否执行、kernel 主线走 wave 编排还是更新链编排。Step 5 映射＝softmax 可选输入提供与否 + memSave 时 logitsMax/sumExp 必填组合。
- `inDtype`：输入构造语义＝input（及 dtype 同步面）tensor 的 dtype 选择。route 作用＝dtype 防御分支 + TilingKey bit1（T_IN）。Step 5 映射＝input/grad/weight/softmax 的 dtype 构造（fp16/bf16 全 2B）。
- `idxDtype`：输入构造语义＝masked_target dtype 选择。route 作用＝dtype 防御分支 + TilingKey bit0（T_IDX）。Step 5 映射＝masked_target 以 int64/int32 构造（kernel 侧统一 cast int64，两 dtype 共用后续代码）。
- `bt`：输入构造语义＝input/grad/targetMask/maskedTarget/softmax 行维。route 作用＝bt==0 触发 tiling 短路分支与 kernel 短路清零路径；bt≥1 走主线。Step 5 映射＝各 2D 输入 shape[0]=bt。
- `h`：输入构造语义＝input/weight/两个输出的列维。route 作用＝h==0 触发 tiling 短路分支与 kernel 直接 return 路径；h≥1 走主线。Step 5 映射＝input.shape[1]=weight.shape[1]=h，inputGradOut [bt,h]、weightGradOut [v,h]。

### equivalent_or_derived_variables

| 变量 | 类别 | 与代表字段/平台上下文的关系 | 参与的 route 判断 |
|---|---|---|---|
| `softmaxTensor` | equivalent variable（memSave 的来源） | `memSave ⇔ softmaxTensor == nullptr`（arch35 tiling:165-166） | 模式判定条件本身 |
| `idxTplV / inTplV / modeTplV` | derived route variable | `idxTplV = (idxDtype==DT_INT32)?1:0`；`inTplV = (inDtype==DT_BF16)?1:0`；`modeTplV = memSave?1:0`（arch35 tiling:187-189） | TilingKey 编码 |
| `tilingKey` | derived route variable | `= modeTplV*4 + inTplV*2 + idxTplV`（arch35 tiling:198） | kernel 模板实例选择（ASCENDC_TPL 编译期 if constexpr） |
| `arch35EntryResolved` | platform context | 弱符号在 ascend950 构建（TILING_DIR=arch35）时解析非空；A2/3 构建为空指针（tiling.cpp:582-583） | P0 分发桩第一分支 |
| `curNpuArch` | platform context | 运行期 `GetCurNpuArch()`；目标平台恒为 `NpuArch::DAV_3510`（tiling.cpp:590） | P0 分发桩第一分支 |
| `aicNum / aivNum / blockDim` | platform context | `aicNum=GetCoreNumAic()=32`，`aivNum=GetCoreNumAiv()=64`，`blockDim=min(aicNum,aivNum)=32`（MIX_AIC_1_2 核组数；arch35 tiling:182-184） | SetBlockDim，不构成 route 分支 |
| `stripeRows/stripeCnt/waveCnt/cb/rb` 等 tiling data 变量 | internal audit only | 由 bt/v 与常量推导，仅影响 tiling data 与 performance，不参与 route 判断 | 无 |

## 2. 分支范围与条件

### coverage_goals

| # | 目标 | 类型 |
|---|---|---|
| G1 | P0 分发桩 A5 arch35 入口命中（arch35Resolved && DAV_3510） | tiling dispatch（目标平台恒真，作 evidence 记录） |
| G2 | dtype 防御分支通过（fp16/bf16 × int64/int32 合法组合） | tiling branch |
| G3 | tiling 短路分支（bt==0 || h==0 早退） | tiling branch |
| G4 | tiling 主线 memSave 子分支（fwd/stripe/wave tiling 执行） | tiling branch |
| G5 | tiling 主线 highPerf 子分支（fwd/stripe 字段置 0） | tiling branch |
| G6 | kernel TPL 8 组合 dispatch（KEY 0~7） | kernel dispatch |
| G7 | kernel 短路路径 h==0 return | kernel path |
| G8 | kernel 短路路径 bt==0 AIV 清零 weightGradOut | kernel path |
| G9 | kernel 主线 MODE=HIGH_PERF（更新链 + U 物化 + 双 GEMM） | kernel path |
| G10 | kernel 主线 MODE=MEM_SAVE（wave 双缓冲 fwd + softmax 重建 + 双 GEMM） | kernel path |

### tiling_branch_families

- F1 P0 分发：`FusedLinearCrossEntropyLossGradTilingFunc`（tiling.cpp:585）→ A5 分支（:593-596）/ A2/3 回退分支（:597-604，目标平台不可达，见 unsupported_sources）。
- F2 dtype 防御（arch35 tiling:171-178）。
- F3 短路（arch35 tiling:202-212）。
- F4 主线（arch35 tiling:214-333）内含 mode 子分支：F4a memSave（:261-276），F4b highPerf（:277-284）。

### branch_priority

1. F1 P0 分发：`arch35EntryResolved && curNpuArch==DAV_3510` 为最高优先；目标平台下 A2/3 的 MemFriendly/HighPerf 分支（tiling.cpp:597-604）不可达。
2. F2 dtype 防御先于 F3/F4（arch35 tiling 代码顺序：dtype 检查 :171 在短路 :202 之前）。合法白盒域内不触发失败分支；触发即归类 unsupported。
3. F3 与 F4 互斥（if/else 关系，arch35 tiling:202/隐式 else）。短路内部 `bt==0 || h==0` 为单分支（不区分子条件，但 kernel 侧区分子路径）。
4. F4a 与 F4b 互斥（memSave 布尔二值）。

### branch_conditions

| 分支 | 成立条件 | 前置排除条件 | witness 字段 | 非约束字段合法域 |
|---|---|---|---|---|
| F1-A5（arch35 入口） | 平台上下文：弱符号解析且 GetCurNpuArch()==DAV_3510 | 目标平台无排除 | 无（平台恒真，evidence 记录） | 全部字段取任意合法值 |
| F2 通过 | inDtype ∈ {DT_FLOAT16, DT_BF16} 且 idxDtype ∈ {DT_INT64, DT_INT32} | — | inDtype, idxDtype | memSave 任意、bt≥0、h≥0 |
| F3 短路 | bt==0 或 h==0 | F2 已通过 | bt（bt==0 子情形）或 h（h==0 子情形） | memSave/inDtype/idxDtype 任意合法值；另一 shape 字段 ≥0 |
| F4a memSave 主线 | memSave==true 且 bt≥1 且 h≥1 | F3 不成立（bt≥1 && h≥1） | memSave | inDtype/idxDtype 枚举、bt/h 数值域内取值 |
| F4b highPerf 主线 | memSave==false 且 bt≥1 且 h≥1 | F3 不成立 | memSave | 同上 |

### case_value_domains

- `memSave`：{true, false}。
- `inDtype`：{DT_FLOAT16, DT_BF16}（tiling 防御分支经 FLCEG_DTYPE_MAP 与 T_IN 二值映射；fp32 仅防御映射残留，op_api 层拦截，不入白盒域）。
- `idxDtype`：{DT_INT64, DT_INT32}。
- `bt`：[0, +∞) 整数；全量输入元素总字节 < 1GiB 全局上限约束采样（见 Step 2 generator）；实际网络域常见 1~8192。
- `h`：[0, +∞) 整数；同受 1GiB 全局上限；常见 256~16384。
- 平台内存量（分支阈值计算）：ASCEND950 无预留，`GetCoreMemSize(UB) = ini_ub_size = 253952B`（248KB）。

### branch_value_constraints

- F3 短路：`bt == 0 ∨ h == 0`；bt==0 子情形建议 h≥1 以与 h==0 子情形区分（两子情形 kernel 行为不同）；h==0 子情形 bt≥1。
- F4 主线：`bt ≥ 1 ∧ h ≥ 1`；memSave=true → F4a，memSave=false → F4b。
- 跨字段约束：无（memSave/inDtype/idxDtype/bt/h 相互独立，可自由组合）。输入构造层的跨参数约束（v≥128、targetMask/maskedTarget/softmax 形状跟随 bt 等）由 Step 5 Mapper 按 glossary `route_shape_constraints` 承接，不属于 route 分支约束。

### equivalent_or_derived_conditions

- 模式判定依赖 `softmaxTensor == nullptr`（等价变量 softmaxTensor），由代表字段 `memSave` 直接表达。
- TilingKey 依赖 `idxTplV/inTplV/modeTplV`（推导变量），由 `idxDtype/inDtype/memSave` 机械推导：`modeTplV = memSave?1:0`、`inTplV = (inDtype==DT_BF16)?1:0`、`idxTplV = (idxDtype==DT_INT32)?1:0`。
- kernel 短路判断依赖 `tilingData.bt / tilingData.h`（tiling data 镜像），由代表字段 `bt / h` 镜像写入（arch35 tiling:195-197）。

### kernel_dispatch_scope

- 机制：`ASCENDC_TPL` 编译期模板分发（`if constexpr`），kernel 入口 0 条显式 TilingKey 分支（pattern=C_constexpr）。
- 模板：`template <uint64_t T_IDX, uint64_t T_IN, uint64_t MODE>`（kernel arch35:93），8 组合全实例化（flceg_tiling_key.h:58-66）：KEY = mode*4 + in*2 + idx ∈ [0,7]。
- KEY 位布局（声明顺序低位在前）：T_IDX=bit0（0=INT64, 1=INT32）、T_IN=bit1（0=FP16, 1=BF16）、MODE=bit2（0=HIGH_PERF, 1=MEM_SAVE）。
- 核配比：`KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2)`（kernel arch35:99），1 AIC + 2 AIV；op.Init 可达模板：`flceg::FlcegGemmStage`、`flceg::FlcegVectorStage`。
- 运行期路径（模板内）：h==0 return（:107-109）→ bt==0 清零 return（:110-115）→ MODE==HIGH_PERF 主线（:117-140） / MODE==MEM_SAVE 主线（:141-170）。

## 3. Evaluator 翻译规则

### tiling_key_formula

`tilingKey = modeTplV * 4 + inTplV * 2 + idxTplV`，其中 `modeTplV = memSave ? 1 : 0`、`inTplV = (inDtype == DT_BF16) ? 1 : 0`、`idxTplV = (idxDtype == DT_INT32) ? 1 : 0`。取值域 {0..7}。证据：arch35 tiling:187-198；flceg_tiling_key.h:41-42。

### tiling_eval_rules

`eval_tiling_route(case)`：
1. 平台上下文固定：`arch35EntryResolved=true`、`curNpuArch=DAV_3510` → dispatch 目标 `FusedLinearCrossEntropyLossGradTilingArch35`；evidence=tiling.cpp:589-596。目标平台下此分支恒真，不产生 unsupported。
2. dtype 防御：`inDtype ∈ {DT_FLOAT16,DT_BF16}` 且 `idxDtype ∈ {DT_INT64,DT_INT32}` 否则返回 `unsupported`（evidence=arch35 tiling:171-178；正常白盒域内不触发）。
3. 从 `case["case_values"]` 读取 `memSave/inDtype/idxDtype/bt/h`；推导 `idxTplV/inTplV/modeTplV/tilingKey`（动态区推导，不写回 case_values）。
4. 分支判定：`bt==0 || h==0` → `branch="short_circuit"`（fwd/stripe/vec GEMM tiling 不执行，wsU=0，evidence=arch35 tiling:202-212）；否则 `branch = memSave ? "mem_save_mainline" : "high_perf_mainline"`（evidence=arch35 tiling:261-284）。
5. 返回 facts：`{dispatch:"arch35_tiling", mode, tiling_key, branch, short_circuit:bool, dtype_combo, evidence[]}`。

### kernel_eval_rules

`eval_kernel_route(case, tiling)`：
1. kernel 模板实例：由 tiling facts 的 `tiling_key` 映射 (T_IDX, T_IN, MODE) 8 组合之一（编译期 if constexpr，无显式 key 分支；evidence=kernel arch35:93-99 + flceg_tiling_key.h:58-66）。
2. 运行期路径（优先级自上而下）：
   - `h == 0` → `kernel_path="short_h_return"`（两输出无元素直接 return；evidence=kernel arch35:107-109）
   - `bt == 0` → `kernel_path="short_bt_zero_wgrad"`（AIV 协作分块清零 weightGradOut [v,h] 后 return，GEMM/Vector 段跳过；evidence=kernel arch35:110-115, 60-88）
   - 否则 `MODE==0(HIGH_PERF)` → `kernel_path="high_perf_main"`（GemmStage Init + REGIST dgrad/wgrad → AIV VectorStage ProcessHighPerf 更新链+U 物化 → SyncAll → ProcessDualGemm；evidence=kernel arch35:117-140）；`MODE==1(MEM_SAVE)` → `kernel_path="mem_save_main"`（REGIST fwd/dgrad/wgrad → wave 循环 ProcessFwdWave/ProcessMemSaveWave + 双 SyncAll → EndFwd → ProcessDualGemm；evidence=kernel arch35:141-170）。
3. 返回 facts：`{kernel_template:{T_IDX,T_IN,MODE,tiling_key}, kernel_path, evidence[]}`。

### kernel_branch_catalog

8 个 TPL 组合（KEY 0~7）× 3 个运行期路径（short_h_return / short_bt_zero_wgrad / main{high_perf|mem_save}）。其中 main 路径由 MODE 决定：KEY 0-3 → high_perf_main，KEY 4-7 → mem_save_main。目录条目命名：`TPL{key}_{path}`（如 `TPL0_high_perf_main`、`TPL4_mem_save_main`、`TPL0_short_h_return`）。共 8×3=24 条目。

### argument_binding_rules

kernel 形参（kernel arch35:94-97）：`grad, input, weight, targetMask, maskedTarget, logitsMaxOptional, sumExpLogitsOptional, softmaxOptional, inputGradOut, weightGradOut, workspace, tiling`。绑定：inputs INDEX_0..7 按 `_def.cpp` 声明顺序对应 grad/input/weight/target_mask/masked_target/logits_max/sum_exp_logits/softmax；outputs 为 input_grad/weight_grad；workspace/tiling 由框架绑定。softmaxOptional 空指针绑定 ⇔ memSave=true。

### platform_or_arch_rules

- 目标平台 DAV_3510：P0 分发桩第一分支恒命中（弱符号在 ascend950 构建时解析）；A2/3 回退分支（MemFriendly/HighPerf）不可达。
- kernel 编译目标仅为 arch35（op_kernel/arch35）；A2/3 根目录 kernel 实现不在本分析范围（platform excluded）。
- `KERNEL_TYPE_MIX_AIC_1_2`：AIC:AIV=1:2，blockDim=min(aicNum,aivNum)=32（核组数）；平台上下文固定，不构成 case 字段。

## 4. 覆盖与归类规则

### unsupported_sources

- dtype 防御分支失败（inDtype ∉ {fp16,bf16} 或 idxDtype ∉ {int64,int32}）→ `unsupported`（op_api 层应已拦截；evidence=arch35 tiling:171-178）。
- 平台排除：A2/3 回退 tiling 分支（MemFriendlyTilingFunc/HighPerfTilingFunc，tiling.cpp:597-604）与 A2/3 根目录 kernel 实现在 DAV_3510 目标下不可达 → 归类 `unsupported(platform_excluded)`，不生成 case，不进 catalog witness。

### unresolved_sources

- 无法以 case_values + 平台上下文判定的路径（本算子无此情形；若出现按 unresolved 记录并 review）。

### tiling_only_rules

- tiling 可生成但无可达 kernel dispatch 的情形：本算子 tiling 与 kernel 8 组合全对齐，无 tiling-only 分支；若 evaluator 判定 tiling 成功而 kernel 模板缺失，保留 `tiling_only` 标记。

### kernel_orphan_rules

- catalog 24 条目中未被任何 route case 命中的条目标记 `orphan`，保留在 catalog 中供审计；不得伪造 case 覆盖。短路路径按 bt/h 边界值可全覆盖，预期无 orphan。

### dedup_rules

- tiling fact 去重 key：`branch + mode + dtype_combo + short_circuit`。
- kernel fact 去重 key：`kernel_template.tiling_key + kernel_path`。
- path 去重 key：`tiling_branch -> kernel_template + kernel_path`。

### evidence_rules

- 每条 route fact 绑定 evidence 列表：`文件:行号` + 必要源码摘要（如 `op_host/arch35/fused_linear_cross_entropy_loss_grad_tiling_arch35.cpp:166 memSave=(softmaxTensor==nullptr)`）。P2 最小片段读取（flceg_tiling_key.h）须在本文件「P2 最小片段例外记录」节留痕。
