# lp_norm_reduce 设计准备结论（DESIGN_PREP）

> **状态**：design-prepare 产出（只做设计准备，不写算子代码）
> **输入**：`docs/REQUIREMENTS.md`（v1.0）+ `docs/spec.yaml`（L0 数学契约）+ 用户已批准的 `方案设计.md`（路线基线）
> **验证范围**：ops-nn 仓（lp_norm_v2 / lp_norm_update 同族先例）、canndev 仓（TBE 参考实现）、CANN 包 `Ascend/cann-9.2.0/`（atvoss 头文件白盒核实，所有引用含真实路径+行号）
> **日期**：2026-09-04

---

## 1. 路线决策

| 项 | 结论 |
|---|---|
| 目标芯片 | Ascend950PR / Ascend950DT（REQUIREMENTS §2 运行环境） |
| 编译宏架构 | `DAV_3510`（arch35，`__NPU_ARCH__ == 3510`）；经 `npu-arch` skill 归一化为 arch35 |
| 算子类型 / 主计算形态 | Reduction（spec.yaml `op.paradigms: [Reduction]`）；vector 类多轴归约 |
| 触发条件 | DAV_3510 + vector 类 Reduction → 走 arch35 向量模板路线 |
| **最终路线** | **复用 atvoss `ReduceSch` 归约模板框架（lp_norm_v2 同款，用户已批准）** |
| 未选择路线 | 手写 RegBase 单算子 kernel（不采用，仅作说明）：atvoss 框架在 DAV_3510 上的 kernel 侧实现本就经 MicroAPI/Reg 指令层生成（证据：`atvoss/reduce/reduce_operator.h` L435 起 `ReduceMaxOp/ReduceMinOp/ReduceSumOp` 的 Compute 实现全部使用 `AscendC::MicroAPI::*` 与 `Reg::*` intrinsics；`asc/impl/basic_api/dav_3510/*.h` 为 `__simd_vf__` 实现），即框架上层模板 + 底层 RegBase 代码生成，与"DAV_3510 vector 优先 RegBase 能力"的默认路线一致，无需另起手写分支 |

**选择依据**（全部为已验证事实）：

1. 同仓同族 `norm/lp_norm_v2` 已用该框架在 950 落地：`op_kernel/lp_norm_v2_apt.cpp`（99 行完整 kernel）+ `op_kernel/arch35/{lp_norm_v2_dag.h, lp_norm_v2_tiling_key.h, lp_norm_v2_tiling_struct.h}` + `op_host/arch35/lp_norm_v2_tiling_arch35.{h,cpp}`，且 `op_host/config/ascend950/lp_norm_v2_binary.json` 含 bfloat16/float16/float32 已编译 binary 条目。
2. 本算子 DAG = V2 各分支去掉开根（Sqrt/Power-recp）与 epsilon 夹紧（Maxs）尾节点的**前缀子集**，全部计算原语（CopyIn/Cast/Abs/Mul/Compare/Duplicate/Select/Power/ReduceSumOp/ReduceMaxOp/ReduceMinOp/CopyOut）均为 V2 DAG 已用原语（`lp_norm_v2_dag.h` L48-189 逐一比对），无新增原语。
3. `ReduceSch` 模板签名已核实：`atvoss/reduce/reduce_sch.h` L40-42 `template <bool isContiguous, bool batchInvariant, uint32_t PatternID, uint32_t LoopARCount, uint32_t LoopInnerARCount, class OpDag> class ReduceSch`；构造 `ReduceSch(const ReduceOpTilingData*)`（L178）、`Init(TPipe*, Args...)`（L181）、`Process(Args...)`（L288）、`SetVar<U, index>(U value)`（L568-569）。
4. 调用形态与 V1 兄弟算子 LpNormUpdate 对齐：仅 GEIR 图模式、无 aclnn（REQUIREMENTS §3；工程结构照 `norm/lp_norm_update/` 的 op_graph + examples 形态）。

**路线红线**（相对 V2 的差异，详见 §7）：

- 不做 `ChechReduceAxisIsOne→P1` 捷径（V2 tiling L227-239 该优化依赖"结果开 1/p 根"，V1 输出 Σ|x|^p ≠ |x|，照抄会算错）。
- 不做 epsilon Maxs 夹紧、不做 1/p 根（tiling data 删 recp/epsilon 字段）。
- p 为 Int 属性：整数比较分派（INT_MAX/INT_MIN/0/1/2/3/其他），无需 V2 的 Isclose 浮点比较。
- 负 p 统一进 P_OTHER（`Vec::Power` 路径，数学正确；用户已批准，证据链见 REQUIREMENTS §4.5）。

---

## 2. Kernel 模板选型

### 2.1 范式命中与模板

- **命中 paradigm**：`Reduction`（spec.yaml L27 `paradigms: [Reduction]`；无 `paradigm_groups` combination 条目，单一范式）。
- **范式方法论**：`ascendc-tiling-design/references/reduction/patterns.md`（经 `spec-to-design/references/paradigm-refs.yaml` → `routes.yaml` 路由）——合轴（A/R 标记、消除冗余维、合并相邻同类型轴）→ AR/ARA/ARAR 场景判定 → FullLoad/ColSplit/RowSplit。**该方法论由 atvoss 框架 `ReduceOpTiling::DoReduceTiling` 内建实现**（pattern 常量见 `atvoss/reduce/reduce_tiling_key_decl.h` L45-52：`AR_PATTERN=11, ARA_PATTERN=20, ARAR_PATTERN=31, ARARARAR_PATTERN=71, ARARARARA_PATTERN=80`），算子侧只需调 `GetInputParam` + `Tiling4ReduceOp<Dag>` 传入 axes，不需要手工合轴。
- **所选模板**：`ReduceSch<REDUCE_TPL_VALUE, {Op}Dag<T, PromoteT, OutT>::OpDag>` × 7 个 TemplateNum，DAG 结构 = V2 对应分支删尾节点（详见 §7.1）。

### 2.2 TilingKey 划分基线

**TilingKey 组成**（照抄 V2 `lp_norm_v2_tiling_key.h` L19-58）：

| 维度 | 位宽 | 取值 | 来源 |
|---|---|---|---|
| IsContiguous | 1 bit | 1 | `REDUCE_TPL_KEY_DECL_BATCH_INVARIANT()`（`reduce_tiling_key_decl_batch_invariant.h` L21-25） |
| BatchInvariant | 1 bit | 0/1（确定性 level==3 时为 1，V2 tiling L245 先例） | 同上 |
| PatternID | 8 bit | 0/11/20/31/71/80（Empty/A/AR/ARA/ARAR/ARARARAR/ARARARARA，框架 DoReduceTiling 决定） | SEL 宏 11 组组合（normal+group） |
| LoopARCount / LoopInnerARCount | 8+8 bit | 框架按 shape 决定 | 同上 |
| **TemplateNum** | **4 bit** | **0..6（P0/P1/P2/P3/P_NINF/P_INF/P_OTHER，编号照抄 V2 `lp_norm_v2_dag.h` L29-35）** | `ASCENDC_TPL_UINT_DECL(TemplateNum, 4, ASCENDC_TPL_UI_RANGE, 1, 0, 6)` |

- **dtype 不进 TilingKey**：reduce 框架 tiling key 不含 dtype 参数（`REDUCE_TPL_KEY_DECL_BATCH_INVARIANT` 仅上述 5 个框架参数 + 用户 TemplateNum）。dtype 由 **per-dtype binary** 承载（binary json 每 dtype 一条，kernel 文件按 binary 编译并注入 `DTYPE_X/DTYPE_Y` 宏），运行时 binary 匹配阶段完成 dtype 分派（重点验证项结论，详见 §3.2-7）。
- **算子自身可控分派维度 = TemplateNum 7 档**（TilingKey 数量按此计）：`TilingKey 数量 = 7 ≥ 7` → **iteration_count = 3**（供 generate-section-05 决策；与 §7 迭代规划一致）。
- TilingKey 生成链：tiling 侧 `GEN_REDUCE_TILING_KEY(tilingKey, key_.reduceTiling, key_.templateNum)`（`atvoss/reduce/reduce_tiling.h` L504-507 → `GET_TPL_TILING_KEY`，UINT 参数按 DECL 值列表**索引**编码，`asc/include/tiling/template_argument.h` L287-324 `FastEncodeTilingKeyDirect`）；kernel 侧由 `ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL` 声明编译期展开（`template_argument.h` L259-275）。

### 2.3 模板实例化矩阵（tiling 侧，照抄 V2 L88-225 模式）

| 分支 | FP16 | BF16 | FP32 |
|---|---|---|---|
| P0/P1/P2/P3/P_OTHER | `Dag<half, float, half>` | `Dag<half, float, half>`（结构等价用法，见 §3.2-7） | `Dag<float, float, float>` |
| P_INF/P_NINF | `Dag<half, half, half>`（max/min 无累加误差不升精度，V2 L165-169 先例） | `Dag<half, float, half>`（V2 L170-173 先例） | `Dag<float, float, float>` |

> 本算子无 V2 的 `!dypeXEqualY` 分支（输出 dtype 恒等于输入，spec.yaml dtype_policy），实例化矩阵比 V2 少一列。

### 2.4 性能优化基线（分段生成承接）

- **核数禁止写死**：tiling 期 `TilingPrepare` 经 `platform_ascendc::PlatformAscendC::GetCoreNumAiv()` 动态获取（V2 tiling L421 先例）；kernel 侧多核切分由框架按 `ReduceOpTilingData` 执行。
- **内存层次**：GM → UB（CopyIn/DataCopyPad）→ 计算Reduce → GM（CopyOut），框架统一编排（`reduce_sch.h` L195-209 Buffer 规划）。
- **流水线**：框架内建 ping-pong 双缓冲（`reduce_sch.h` L121-126 PRE_MTE2_NUM_TOTAL ×2 乒乓结构；`dag.h` L398 `BUF_PING_PONG`）与事件同步，算子侧无需手工编排。
- workspace：框架固定 16MB（`reduce_tiling.h` L35 `WORKSPACE_SIZE = 16 * 1024 * 1024`），仅 group 模式使用。

---

## 3. API 验证记录

> 路径缩写：`ATVOSS = Ascend/cann-9.2.0/x86_64-linux/pkg_inc/op_common/atvoss`，`ASC = Ascend/cann-9.2.0/x86_64-linux/asc`，`REPO = ops-nn/norm`。所有行号为实测行号。

### 3.1 atvoss 框架 API（kernel + host）

| # | API / 实体 | 位置 | 签名 / 关键约束 | 状态 |
|---|---|---|---|---|
| 1 | `ReduceSch` 模板类 | `ATVOSS/reduce/reduce_sch.h` L40-42 | `template <bool isContiguous, bool batchInvariant, uint32_t PatternID, uint32_t LoopARCount, uint32_t LoopInnerARCount, class OpDag> class ReduceSch` | ✅已验证 |
| 2 | `ReduceSch` 构造 | 同上 L178 | `explicit ReduceSch(const ReduceOpTilingData* tiling)` | ✅已验证 |
| 3 | `ReduceSch::Init` | 同上 L180-181 | `template <class... Args> void Init(TPipe* pipeIn, Args... args)`；内部 `InitBuffer(buf_, preBufSize_+postBufSize_+resBufSize_+CACHE_BUF_SIZE)`（L205），`CACHE_BUF_SIZE=16KB`（L53） | ✅已验证 |
| 4 | `ReduceSch::Process` | 同上 L287-303 | `template <class... Args> void Process(Args...)`；按 `IsEmpty()/IsTensorMove()/loopRCount` 分派 `ProcessEmpty/ProcessMove/ProcessNormal/ProcessGroup`（L293-301）；首参 arg0 为 Empty 路径填充值（见 #12） | ✅已验证 |
| 5 | `ReduceSch::SetVar` | 同上 L568-574 | `template <typename U, int index> void SetVar(U value)`；写入 `OpScalars_`（DAG 的 `Placeholder::Var<T, idx>` 消费） | ✅已验证 |
| 6 | `REDUCE_TPL_PARAM/VALUE` | `ATVOSS/reduce/reduce_tiling_key_decl.h` L63-65 | `bool IsContiguous, bool BatchInvariant, uint32_t PatternID, uint32_t LoopARCount, uint32_t LoopInnerARCount` | ✅已验证 |
| 7 | `REDUCE_TPL_KEY_DECL_BATCH_INVARIANT` + SEL 族 | `ATVOSS/reduce/reduce_tiling_key_decl_batch_invariant.h` L21-111 | BatchInvariant 声明 {0,1} 双值；11 组 SEL（Empty/A/AR×2/ARA×2/ARAR×2/ARARARAR×2/ARARARARA×2） | ✅已验证 |
| 8 | `ReduceOpTilingData` | `ATVOSS/reduce/reduce_tiling_data.h` L22-43 | 字段 factorA/RCntPerCore、ubFactorA/R、groupR、outSize、basicBlock、resultBlock、coreNum、useNddma、shape/stride/dstStride/slice* 各 MAX_DIM 维 | ✅已验证 |
| 9 | `ReduceOpCompileInfo` / `ReduceOpInputParam` / `ReduceTilingKey` | `ATVOSS/reduce/reduce_tiling.h` L55-61 / L76-85 / L87-93 | compileInfo={vectorCoreNum,ubSize,cacheLineSize,ubBlockSize,vRegSize}；opInput 含 reservedSize/reservedNode/axes/shape/dimStrides | ✅已验证 |
| 10 | `GetInputParam`（4 个重载） | 同上 L209/L223/L243/L265 | axes 为属性（非 const 输入）时用 L223 带 `ReduceTilingKey&` 重载（V2 L247 用法：`GetInputParam(tilingContext_, opInput, 0, key_.reduceTiling)`） | ✅已验证 |
| 11 | `Tiling4ReduceOp<OpDag>`（4 个重载） | 同上 L467-500 | `Tiling4ReduceOp<Dag::OpDag>(context, opInput, key.reduceTiling, compileInfo, &reduceTiling)`（V2 L93-95 用法） | ✅已验证 |
| 12 | `ReduceTensorEmpty`（空 Tensor 填充） | `ATVOSS/reduce/reduce_tensor_empty.h` L24-123 | Empty pattern 时输出按 `Process(arg0)` 首参填充；`InitValue` 对 bf16 输出有 `CAST_RINT` 特判（L55-56）；`outSize<=0` 直接返回不写（L89-91，对应"非归约维为 0 → 空 Tensor"边界） | ✅已验证 |
| 13 | `GEN_REDUCE_TILING_KEY` | `ATVOSS/reduce/reduce_tiling.h` L504-507 | `result = GET_TPL_TILING_KEY(isContiguous, batchInvariant, patternID, loopARCount, loopInnerARCount, __VA_ARGS__)` | ✅已验证 |

### 3.2 atvoss Vec 算子（`ATVOSS/util/vec.h`）

| # | API | 位置 | 签名 / 关键约束 | 状态 |
|---|---|---|---|---|
| 14 | `Vec::CopyIn<T>` / `Vec::CopyOut<T>` | vec.h L725-734 / L770-778 | `DataCopyPad` 封装，blockLen = count×sizeof(T) | ✅已验证 |
| 15 | `Vec::Cast<R, T, roundMode>` | vec.h L198-211 | 转发 `AscendC::Cast(dst, src, RoundMode(roundMode), count)`；同型 Cast 为 NoOp 由 DAG 自动消除（dag.h L44-48 + vec.h L800-808 `IsCastNoOp`） | ✅已验证 |
| 16 | `Vec::Abs<T>` | vec.h L189-196 | `AscendC::Abs` | ✅已验证 |
| 17 | `Vec::Mul<T>` | vec.h L454-461 | `AscendC::Mul`（二元） | ✅已验证 |
| 18 | `Vec::Power<T>` | vec.h L632-657 | `AscendC::Power<T, false, {PowerAlgo::DOUBLE_FLOAT_TECH}>`，支持 tensor^tensor / tensor^scalar / scalar^tensor；**高阶 API 需 tmpBuffer**（见 #24） | ✅已验证 |
| 19 | `Vec::Compare<R, T, cmpMode>` | vec.h L562-577 | tensor/tensor 与 tensor/scalar 两构造；cmpMode 转发 `AscendC::CMPMODE`（EQ=2，`ASC/impl/basic_api/utils/kernel_utils_mode.h` L111-118） | ✅已验证 |
| 20 | `Vec::Select<U, T, selMode>` | vec.h L660-684 | tensor/scalar 模式 `VSEL_TENSOR_SCALAR_MODE=1`（kernel_utils_mode.h L120-124） | ✅已验证 |
| 21 | `Vec::Duplicate<T>` | vec.h L149-156 | `AscendC::Duplicate` | ✅已验证 |
| 22 | `Vec::Maxs<T>` | vec.h L401-415 | **本算子不使用**（epsilon 夹紧是 LpNormUpdate 职责）；仅列作对照 | ✅已验证（不用） |
| 23 | `ReduceSumOp/ReduceMaxOp/ReduceMinOp` | `ATVOSS/reduce/reduce_operator.h` L1452 / L435 / L508 | 各含 `Compute<Pattern>`（AR/RA 特化）、`UpdateCache`、`BisectionPreHandle`、`PadValue`；Sum 填充值=0、Max/Min 填充值=极值单位元（尾部对齐 padding，非空输入语义） | ✅已验证 |

### 3.3 DAG 组装（`ATVOSS/util/dag.h` / `elems.h` / `placeholder.h`）

| # | API | 位置 | 说明 | 状态 |
|---|---|---|---|---|
| 24 | `Bind<Func, Ts...>` | dag.h L64-133 | 函数-入参绑定；自动过滤 NoOp Cast、推导 In/Out/Var/Const | ✅已验证 |
| 25 | `DAGSch<OutList, ComputeOrder, MemOptCfg>` | dag.h L160-453 | 派生 FunList/ReduceOpPos/BufLevel/MaxDtypeBytes/MinDtypeBytes（L253-254，仅依赖 dtype 字节大小） | ✅已验证 |
| 26 | `MemOptCfg<MemLvl, ReuseIn>` | dag.h L54-58 | V2 用 `MemOptCfg<MemLevel::LEVEL_2>` | ✅已验证 |
| 27 | `Elems<Ts...>` | elems.h L26-94 | 类型列表（Outputs = `Elems<OpCopyOut>`） | ✅已验证 |
| 28 | `MAKE_CONST(t, v)` / `Placeholder::In0/Out0/Var` | placeholder.h L31-34 / L74 / L178 / L267-269 | 常量/输入输出占位/标量变量占位 | ✅已验证 |

### 3.4 CANN asc 侧 API

| # | API | 位置 | 签名 / 关键约束 | 状态 |
|---|---|---|---|---|
| 29 | `ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL / ASCENDC_TPL_UINT_DECL / ASCENDC_TPL_UINT_SEL / ASCENDC_TPL_BOOL_*` | `ASC/include/tiling/template_argument.h` L259-275 | TPL 声明/选择宏；`ASCENDC_TPL_SEL` 仅 ASCENDC_DEBUG 下生成参数表（L275） | ✅已验证 |
| 30 | `GET_TPL_TILING_KEY` / `ASCENDC_TPL_SEL_PARAM` | 同上 L287/L324 / L327-331 | UINT 参数按 DECL 值列表索引编码（L297-310）；`ASCENDC_TPL_SEL_PARAM(context, key)` = 取 key + `context->SetTilingKey` | ✅已验证 |
| 31 | `RoundMode` 枚举 | `ASC/impl/basic_api/utils/kernel_utils_mode.h` L94-107 | `CAST_NONE=0, CAST_RINT=1, ...`（与 V2 dag 常量 CAST_MODE_NONE=0/CAST_MODE_RINT=1 一致） | ✅已验证 |
| 32 | `AscendC::Cast`（L2）对 bf16 的支持 | `ASC/impl/basic_api/dav_3510/kernel_operator_vec_vconv_impl.h` L1361-1473 | **升精度** `Tuple<float, bfloat16_t>` ∈ cast_none 列表（L1378，CAST_NONE 直通）；**降精度** `Tuple<bfloat16_t, float>` ∈ cast_round_all 列表（L1372，CAST_RINT 可用）。重点验证项，结论见 §3.5 | ✅已验证 |
| 33 | `GetPowerTmpBufferFactorSize` | `ASC/include/adv_api/math/power_tiling.h` L50-52 | `(baseIsTensor, expIsTensor, typeIsInt, typeSize, maxLiveNodeCount&, extraBuffer&)`；V2 先例：`GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), opInput.reservedNode, opInput.reservedSize)`（tiling L185/L208） | ✅已验证 |
| 34 | tiling 侧引入 #33 的入口 | `ASC/include/tiling/tiling_api.h` L65 | `#include "math/power_tiling.h"`（V2 tiling L17 `#include "tiling/tiling_api.h"` 即得） | ✅已验证 |
| 35 | `REGISTER_TILING_DEFAULT` | `ASC/impl/basic_api/utils/kernel_utils_macros.h` L385 | `REGISTER_TILING_DEFAULT(tiling_struct)` → `ENABLE_FEATURE_FOR_TILING(default, tiling_struct)` | ✅已验证 |
| 36 | `GET_TILING_DATA_WITH_STRUCT` | 定义未随 toolkit 头文件发布（CCE 编译环境内置） | **同包同编译环境先例**：`ATVOSS/broadcast/broadcast_sch.h` L44 与 `REPO/lp_norm_v2/op_kernel/lp_norm_v2_apt.cpp` L48 均直接使用 → kernel 编译环境可用性由家族先例保证 | ✅已验证（按先例采信） |
| 37 | `gert::RuntimeAttrs::GetInt / GetAttrPointer<T>` | `Ascend/cann-9.2.0/x86_64-linux/include/exe_graph/runtime/runtime_attrs.h` L28-39 | **Int 属性底层 int64_t**：`GetInt(index)` 返回 `const int64_t*`。INT_MIN(-2147483648) 无 int32 溢出风险（重点验证项，见 §3.5） | ✅已验证 |
| 38 | `Ops::Base::GetUbBlockSize/GetVRegSize/GetCacheLineSize` | `.../x86_64-linux/include/op_common/op_host/util/platform_util.h` L75/L84/L108 | TilingParse 阶段获取平台参数（V2 tiling L435-451 用法） | ✅已验证 |
| 39 | `Ops::NN::OpTiling::EnsureNotScalar` | `ops-nn/common/inc/op_host/tiling_util.h` L50-56 | 0 维输入 storage shape 按 {1} 处理（V2 tiling L231/L314 用法；spec rank_zero_scalar 边界承接） | ✅已验证 |

### 3.5 重点验证项结论（5 项全部闭环）

**（a）bf16 走 `Dag<half, float, *>` 是否正确（V2 先例）——正确，可照抄，机制已白盒澄清**：

- **tiling 侧**（V2 tiling L96-99 对 BF16 用 `Dag<half, float, half>`）：该实例化只参与**结构计算**——`ReduceOpTiling::PreProcessInput<OpDag>`（reduce_tiling.h L318-344）从 DAG 提取 `GetMte2NumImpl/GetMte3NumImpl/GetTempBufNumImpl` 与 `MaxDtypeBytes/MinDtypeBytes`（dag.h L253-254），全部只依赖 **dtype 字节大小与 DAG 拓扑**；`sizeof(half) == sizeof(bfloat16_t) == 2`，故 `Dag<half,float,half>` 与 `Dag<bfloat16_t,float,bfloat16_t>` 的所有派生量完全一致。tiling 侧不接触数据。
- **kernel 侧**：实际实例化由 `DTYPE_X/DTYPE_Y` 宏决定——构建系统按 binary json 的 dtype 编译 kernel 文件并注入宏（三重证据：`REPO/lp_norm_update/op_kernel/arch35/lp_norm_update.h` L18 注释"由构建系统 DTYPE_X1 宏注入"；`REPO/lp_norm_v2/tests/ut/op_kernel/CMakeLists.txt` L12 `-DDTYPE_X=float -DDTYPE_Y=float`；`lp_norm_v2_binary.json` 单 kernel 文件 5 条 dtype binary）。BF16 binary 下 `DTYPE_X=bfloat16_t`，DAG 为 `Dag<bfloat16_t, float, bfloat16_t>`，`Vec::Cast<float, bfloat16_t, CAST_MODE_NONE>` → `AscendC::Cast` → dav_3510 `CastImpl` cast_none 列表含 `Tuple<float, bfloat16_t>`（L1378）✓；输出 `Vec::Cast<bfloat16_t, float, CAST_MODE_RINT>` ∈ cast_round_all（L1372）✓。空 Tensor 填充路径对 bf16 输出另有 `CAST_RINT` 特判（reduce_tensor_empty.h L55-56）✓。
- **附带发现**：`Cast` 在 3510 标记 `__ASC_USE_RESERVED_UBUF__`（`ASC/include/basic_api/kernel_operator_vec_vconv_intf.h` L60/67/81）——使用编译器保留 UB 机制（`--cce-disable-asc-reserved-ubuf` 时禁用）；家族 binary 默认配置可用，照抄 V2 无需额外处理。

**（b）kernel 文件命名与 `ExtendCfgInfo("opFile.value")` 对应——一一对应**：`REPO/lp_norm_v2/op_host/lp_norm_v2_def.cpp` L42 `ExtendCfgInfo("opFile.value", "lp_norm_v2_apt")` ↔ `op_kernel/lp_norm_v2_apt.cpp`（构建系统按该名找 kernel 源文件、按 binary dtype 注入 DTYPE 宏编译）。本算子：`ExtendCfgInfo("opFile.value", "lp_norm_reduce_apt")` ↔ `op_kernel/lp_norm_reduce_apt.cpp`（lp_norm_update 先例：def L50 `"lp_norm_update"` ↔ `op_kernel/lp_norm_update.cpp`）。

**（c）reduce 模板 tiling key 的 dtype 编码方式——不编码 dtype**：`REDUCE_TPL_KEY_DECL_BATCH_INVARIANT()`（§2.2 表）仅声明 IsContiguous/BatchInvariant/PatternID/LoopARCount/LoopInnerARCount + 用户 TemplateNum，**无 dtype 参数**；dtype 分派由 per-dtype binary（binary json 3 条：bfloat16/float16/float32，x dtype ≡ y dtype）在 binary 匹配阶段完成。

**（d）INT_MIN 读 Int 属性——规范用法 `GetInt`，无溢出**：REG_OP `.ATTR(p, Int, 2)` 的 Int 属性底层存储为 **int64_t**（runtime_attrs.h L37-39），`attrs->GetInt(ATTR_INDEX_P)` 返回 `const int64_t*`；与 `2147483647LL / -2147483648LL` 直接整数比较。lp_norm_update 先例用 `GetAttrPointer<int>(0)`（tiling L139，int32 punning，小端下 int32 范围内碰巧可用但不规范）——**本算子采用规范 `GetInt`**。spec machine_constraint p ∈ [-2^31, 2^31-1] 全域安全。

**（e）空输入 ±inf 报错——框架不报错，本算子必须在 tiling 期加检查**：框架 Empty pattern 行为是"按 `Process(arg0)` 填充输出"（reduce_tensor_empty.h L45-65），不报错（V2 kernel L50 对 P_NINF 传 INFINITY、其余传 epsilon 即为填充值）。本算子契约要求"空 Tensor + p=±inf → 报错"（REQUIREMENTS §8.1.7、spec boundary L213-224），故 **tiling 期新增检查**：`(输入总元素数 == 0 || 任一归约维长度 == 0) && (p == INT_MAX || p == INT_MIN)` → `OP_LOGE` + `GRAPH_FAILED`（更早失败，设计定案）。sum 类分支空输入 → kernel `Process(0.0f)` 填 0（框架天然支持）；非归约维为 0 → outSize==0 不写（框架 L89-91）。

---

## 4. UB 预算依据

### 4.1 硬件事实（Ascend 950PR/DT，实测 platform_config）

| 参数 | 值 | 来源 |
|---|---|---|
| UB 容量 | **253952 B（248 KB）**（950PR/950DT 一致） | `Ascend/.../data/platform_config/Ascend950PR_950z.ini`（ub_size=253952）、`Ascend950DT_950x.ini` 同值；tiling 期 `GetCoreMemSize(CoreMemType::UB)` 动态获取（V2 tiling L427-433，禁止写死） |
| UB 块对齐 | 32 B（ubblock_size=32） | 同上；框架 `GetUbBlockSize()` |
| Vector 寄存器宽度 | 256 B（vector_reg_width=256） | 同上；框架 `GetVRegSize()` |
| Vector 核数 | 按 SKU 动态（950z=8，9599=72，950x=16） | 同上；`GetCoreNumAiv()` 动态获取（禁止写死） |

### 4.2 框架 Buffer 模型（kernel 侧，`reduce_sch.h` L195-209）

```
UB 总占用 = preBufSize + postBufSize + resBufSize + CACHE_BUF_SIZE(16KB)
preBufSize  = basicBlock × PRE_MTE2_NUM_TOTAL(含乒乓×2)
           + basicBlock × Ratio × (PRE_MTE3_NUM_TOTAL + PRE_TEMP_CALC_NUM)(含乒乓×2)
postBufSize = resultBlock × (POST_MTE2_NUM + POST_TEMP_CALC_NUM + POST_MTE3_NUM)
resBufSize  = resultBlock
```

其中 basicBlock/resultBlock 由 tiling 按 UB 容量反推（`BASIC_BLOCK=64KB` 上限、`reduce_tiling.h` L36），节点计数（PRE/POST_MTE2/MTE3/TEMP_CALC）由 DAG 拓扑编译期推导。

### 4.3 本算子 UB 预算结论

- **各分支 DAG 均为 V2 对应分支的前缀子集**（删 Sqrt/Pow(recp)/Maxs 尾节点，§7.1），节点数 ≤ V2，**UB 用量 ≤ V2 同分支同 dtype**；V2 的 bfloat16/float16/float32 binary 已在 950 验证可编译运行 → 本算子 UB 预算**由家族先例保证满足**，无需独立推导上界。
- **P3/P_OTHER 额外预留**：`Vec::Power` 为高阶 API，tiling 期按 V2 先例调用 `GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), opInput.reservedNode, opInput.reservedSize)` 填充 `ReduceOpInputParam.reservedNode/reservedSize`（V2 tiling L185/L208），框架据此从 UB 切分中预留 tmpBuffer。
- **P0-P2/P_INF/P_NINF 无额外预留**（与 V2 一致；`Cast` 的 3510 保留 UB 由编译器机制管理，见 §3.5(a)）。
- workspace：框架固定 16MB（`reduce_tiling.h` L35），仅 group 归约模式使用，无新增需求（REQUIREMENTS §8.2）。

---

## 5. 难度评估

| 项 | 结论 |
|---|---|
| **级别** | **Level 3**（多分支/边界丰富的归约类，接近 Level 4 下沿） |
| 依据 | ① 计算链为同族已验证框架的前缀子集，无新增计算原语（降级因素）；② 7 个 TemplateNum 分支 × 3 dtype × {空输入/±inf 报错/负 p/重复 axes/0 维} 边界矩阵，tiling 需新增 Int 属性分派与空输入 ±inf 报错检查（相对 V2 的实质差异）；③ golden 按 7 分支语义独立实现 + GEIR 静/动态图样例 + UT（infershape/tiling）+ TTK ST 全套交付 |
| 预计周期 | 4-6 天（设计 0.5 + kernel/tiling 2 + 测试 2 + 联调收尾 1） |

---

## 6. 风险与开放问题

| # | 风险项 | 等级 | 状态 / 处置 |
|---|---|---|---|
| 1 | atvoss `Vec::Cast` 对 bf16 语义（REQUIREMENTS 风险 #1） | 中 → **低** | **本次已白盒闭环**（§3.5(a)：升/降精度双向支持矩阵 + tiling 侧结构等价论证）。残留：ST 用 bf16×{P0,P_OTHER,P_INF} 实测回归即可 |
| 2 | INT_MIN 读 Int 属性符号宽度（风险 #2） | 低 → **已闭环** | `GetInt` 返回 int64（§3.5(d)），UT 覆盖 INT_MAX/INT_MIN 边界 |
| 3 | 空输入 ±inf 报错位置（风险 #3） | 低 → **已定案** | tiling 期报错（§3.5(e)），实现为 tiling 内显式检查；ST 覆盖 spec boundary 4 个空 Tensor case |
| 4 | 负 p Power 路径精度差（风险 #4） | 低 | 与 arch35 V2 同款 `Vec::Power`；README 保留 caveat；ST 覆盖 p=-1/-2，超差 case 单独评估（容差口径 spec numerical_tolerance） |
| 5 | `GET_TILING_DATA_WITH_STRUCT` 宏定义不在 toolkit 头文件（CCE 编译器内置） | 低 | 按同包 atvoss broadcast_sch.h L44 + V2 kernel L48 家族先例采信；若编译期未定义属环境问题而非设计问题 |
| 6 | P_OTHER 大 \|p\| 精度：p 转 float 后 \|p\|>2^24 有表示误差 | 低 | 与 V2 一致（V2 的 p 本为 float）；P_OTHER 固有 caveat，README 声明，验收按容差口径 |
| 7 | binary json 是否随仓提交 | 低（开放） | lp_norm_update 不带 `op_host/config/`，V2 带；实现期按仓门禁决定（默认照 lp_norm_update 由构建生成，需要预编译 binary 再补 3 条 x≡y dtype 条目） |
| 8 | V2 ST CSV 空 Tensor 用例 output shape 记法（(1,)）与推导 shape 不一致 | 信息 | V2 测试数据疑点，不影响本算子；本算子 ST 以 spec.yaml boundary_conditions 语义为准独立构造 |

> 无需创建 issue 文件：上述各项均有明确处置路径，无阻塞型复杂问题。

---

## 7. 相对 V2 的实现差异清单（分段生成的直接输入）

### 7.1 DAG（`op_kernel/arch35/lp_norm_reduce_dag.h`，7 分支）

DAG 常量与编号照抄 V2（TEMPLATE_P0=0 … TEMPLATE_P_OTHER=6；CAST_MODE_NONE=0/CAST_MODE_RINT=1/COMPARE_MODE_EQ=2/SEL_MODE_TENSOR_SCALAR=1/VAR_INDEX_1=1，与 CANN 枚举实测一致 §3.4-#31）：

| 分支 | 计算链（= V2 对应 DAG 删尾节点） | 相对 V2 删除的节点 |
|---|---|---|
| P0 | CopyIn → Cast(fp32) → Compare(EQ 0) → Duplicate(0) → Select(0,1) → ReduceSumOp → Cast(out,RINT) → CopyOut | Maxs(Var0) |
| P1 | CopyIn → Cast(fp32) → Abs → ReduceSumOp → Cast(out,RINT) → CopyOut | Maxs(Var0) |
| P2 | CopyIn → Cast(fp32) → Mul(x,x) → ReduceSumOp → Cast(out,RINT) → CopyOut | Sqrt、Maxs(Var0) |
| P3 | CopyIn → Cast(fp32) → Abs → Mul → Mul → ReduceSumOp → Cast(out,RINT) → CopyOut | Power(Var recp)、Maxs(Var0) |
| P_INF | CopyIn → Cast(promote) → Abs → ReduceMaxOp → Cast(out) → CopyOut | Maxs(Var0) |
| P_NINF | CopyIn → Cast(promote) → Abs → ReduceMinOp → Cast(out) → CopyOut | Maxs(Var0) |
| P_OTHER | CopyIn → Cast(fp32) → Abs → Power(Var p) → ReduceSumOp → Cast(out,RINT) → CopyOut | Power(Var recp)、Maxs(Var0) |

> P_INF/P_NINF 的 `Cast(out)` 沿用 V2 原文 `Cast<OutT, PromoteT, 1>`（RINT）；promote 规则照抄 V2 kernel `GetPromoteType`（half→half、bfloat16_t→float、float→float，`lp_norm_v2_apt.cpp` L25-42）。

### 7.2 kernel（`op_kernel/lp_norm_reduce_apt.cpp`）

- 签名照 V2 L44-45：`template <REDUCE_TPL_PARAM, uint32_t TemplateNum> __global__ __aicore__ void lp_norm_reduce(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)`。
- `REGISTER_TILING_DEFAULT(optiling::LpNormReduceTilingData)` + `GET_TILING_DATA_WITH_STRUCT(...)`（V2 L47-48 同款）。
- **Empty 填充值 val**：`float val = (TemplateNum == TEMPLATE_P_NINF) ? INFINITY : 0.0f;`（sum 类分支空输入填 0 = sum 单位元；±inf 空输入已被 tiling 拦截，NINF 的 INFINITY 仅为死路径兜底，保持 V2 形态）。
- **SetVar 变化**：删除全部 `SetVar<float, 0>(epsilon)`（Maxs 不存在）；P0/P1/P2/P3/P_INF/P_NINF 无 SetVar；P_OTHER 仅 `SetVar<float, VAR_INDEX_1>(tilingData.p)`（Power 指数）。

### 7.3 tiling（`op_host/arch35/lp_norm_reduce_tiling_arch35.{h,cpp}`）

- 框架结构照 V2（Tiling 类 + ReduceOpCompileInfo + TilingPrepare + IMPL_OP_OPTILING，V2 tiling L401-460）。
- **p 读取**：`attrs->GetInt(ATTR_INDEX_P)`（int64，默认 2）；整数分派 `p==2147483647→P_INF`、`p==-2147483648→P_NINF`、`0/1/2/3→P0/P1/P2/P3`、`其他（含负 p）→P_OTHER`；`tilingData_->p = static_cast<float>(p)`。
- **空输入 ±inf 检查（新增）**：totalNum==0 或任一归约维长度==0 时，p 为 ±inf → `OP_LOGE` + `GRAPH_FAILED`。
- **不做** `ChechReduceAxisIsOne`（红线）；axes 归一+去重照 V2 L310-352（负轴 +dim、std::set 去重，spec axes 语义一致）；batchInvariant = `GetDeterministicLevel()==3` 照 V2 L245。
- P3/POther 调 `GetPowerTmpBufferFactorSize`（V2 L185/L208 同款）；HandlePInf 的 fp16 不升精度 / bf16 用 `Dag<half,float,*>` 照 V2 L148-180。

### 7.4 tiling data（`op_kernel/arch35/lp_norm_reduce_tiling_struct.h`）

```cpp
namespace optiling {
struct LpNormReduceTilingData {
    Ops::Base::ReduceOpTilingData reduceTiling;
    float p = 0.0f;   // Power 指数（P_OTHER 用）；相对 V2 删 epsilon/recp
};
}
```

### 7.5 工程结构（模板：lp_norm_update + lp_norm_v2）

```
norm/lp_norm_reduce/
├── CMakeLists.txt                  # 照 lp_norm_update：SUPPORT_COMPUTE_UNIT=ascend950、TILING_DIR=arch35、
│                                   #   ACLNNTYPE aclnn_exclude（无 aclnn）；V2 的 DISABLE_IN_OPP TRUE 不采用（照 update）
├── README.md                       # 含负 p / axes 含 1 维精度差 caveat（V2 同款口径）
├── examples/
│   ├── test_geir_lp_norm_reduce.cpp        # GEIR 图模式样例（照 test_geir_lp_norm_update.cpp 形态）
│   └── arch35/test_geir_lp_norm_reduce.cpp
├── op_graph/
│   ├── CMakeLists.txt              # add_graph_plugin_sources()（两兄弟同款）
│   ├── lp_norm_reduce_proto.h      # 与 op_nn_proto_extend.h L2332 REG_OP 逐字一致（已存在，复用不新增）
│   └── lp_norm_reduce_graph_infer.cpp
├── op_host/
│   ├── lp_norm_reduce_def.cpp      # Int(2)/ListInt({})/Bool(false)/Float(1e-12f)；仅 AddConfig("ascend950")；
│   │                               #   ExtendCfgInfo("opFile.value","lp_norm_reduce_apt")；输出 dtype 恒同输入（无 V2 的 5 列 dtype 交叉）
│   ├── lp_norm_reduce_infershape.cpp   # 照 V2 InferShape（axes 空→全轴/负轴归一/keepdim）+ InferDataType
│   └── arch35/
│       ├── lp_norm_reduce_tiling_arch35.h
│       └── lp_norm_reduce_tiling_arch35.cpp
├── op_kernel/
│   ├── lp_norm_reduce_apt.cpp      # REDUCE_TPL_PARAM + TemplateNum 7 分支
│   └── arch35/
│       ├── lp_norm_reduce_dag.h
│       ├── lp_norm_reduce_tiling_key.h   # 照 V2 L19-58（BIT_WIDTH=4，TemplateNum 0..6）
│       └── lp_norm_reduce_tiling_struct.h
└── tests/
    ├── assets/golden.py            # 7 分支语义 golden（numpy，含负 p/±inf/计数）
    ├── ttk/ttk_kernel_lp_norm_reduce.csv
    ├── ut/
    │   ├── op_host/test_lp_norm_reduce_infershape.cpp
    │   └── op_host/arch35/test_lp_norm_reduce_tiling_arch35.cpp   # 照 V2 UT（含 ±inf 空输入报错断言）
    └── st/                         # 对齐 lp_norm_update ST 形态
```

REG_OP 复用确认：`ops-nn/common/inc/op_graph/op_nn_proto_extend.h` L2332-2339 已存在与 canndev `math_ops.h` L1188-1222 逐字一致的 `REG_OP(LpNormReduce)`（本次实测比对），**不新增不修改**。

---

## 8. 迭代划分基线（供 §7/PLAN 承接）

TilingKey（TemplateNum）= 7 ≥ 7 → **iteration_count = 3**。建议划分：

| 迭代 | 内容 | 穿刺点 |
|---|---|---|
| M1 | 工程骨架 + def/infershape/proto + P2 主路径（fp16/fp32）+ UT(infershape) + TTK 冒烟 | P2 × fp32/fp16，axes=空/内层 |
| M2 | 全 7 分支 + bf16 + tiling UT 全矩阵 + 空/负 p/重复 axes 边界 | P0/P_INF/P_NINF/P_OTHER×bf16，p=INT_MAX/INT_MIN/-1 |
| M3 | GEIR 静/动态图样例 + ST 全量 + README/交付收尾 | GEIR dyn 图 InferShape/InferDataType 看护 |
