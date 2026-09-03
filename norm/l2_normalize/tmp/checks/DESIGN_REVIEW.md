# DESIGN_REVIEW — l2_normalize 整份方案评审（design-review，1.3R 复审轮）

**状态**: ✅通过

**条款总数**: 17 | 通过: 17 | 发现问题(HIGH): 0 | 需关注(MED): 2 | 建议(LOW): 3

---

## 审查范围与方法

- **轮次说明**：本报告为修复后复审轮。上一轮评审（同文件旧版）状态 ❌失败（2 HIGH / 1 MED / 1 LOW），已由 design-fix 修复 14 处并重新组装 DESIGN.md（validate_design / validate_completeness 均通过）。本轮先逐条核对上轮 4 条问题闭环，再按 17 条款全量重审（非仅复查上轮问题）。
- **输入**：`docs/REQUIREMENTS.md`（CP1 已批准）、`docs/spec.yaml`（L0 数学契约，结构化真值源）、`docs/DESIGN.md`（全文 954 行，修复后版本）、`docs/PLAN.md`、`docs/DESIGN_PREP.md`（设计事实源）、上一轮评审报告。
- **方法**：17 条款逐条推进；关键 API 全部经本地 CANN 9.2.0 SDK header 真值源**直读复验**（`ASCEND_HOME_PATH=/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0`，本轮对 §3.7 所引 header 的签名/行号/平台分支/dtype 断言逐项重新打开核对），并以同族 `ops-nn/norm/l2_normalize_grad` 生产代码、仓内 `bnll`/`cross_entropy_loss` 先例交叉验证；UB 预算逐项独立复算；spec 一致性逐字段映射。所查 SDK header 均为纯文本代码文件，**无内嵌图片**，故"已读配图"列统一记"无（header 直读）"。
- **公式顺序红线独立复验**：grad 生产代码 `l2_normalize_grad_regbase_dx_full_load.h:159-160` 本轮再次直读，实证为先 `Sqrt(nReg, sqReg, ...)` 后 `Maxs(nReg, nReg, eps_, ...)`（`max(sqrt(sq),eps)`），与本算子 spec 锁定的先 `Maxs` 后 `Sqrt`（`sqrt(max(sq,eps))`）相反。DESIGN 全文（§2.3 步骤③④、§3.1 红线框、§3.5 警示框与 5 个模板、§3.6 API 表、§3.8 数据流、§5.2/§5.4、§8）所有分母均为 **Maxs → Sqrt**，无一处照抄 grad 顺序，红线方向正确。
- **重点核查项结论**：上轮 4 条问题闭环 4/4 ✅（见下节）；spec 一致性（公式 `sqrt(max(sum(x²,eps))`、eps 位于 sqrt 内部、axis=[] 不归约、FP16→FP32 中间计算、rank 1-8、ND、FP16/FP32、tolerance 数值逐位）✅；公式顺序红线 ✅；TilingKey 6 个 ↔ PLAN.md `iteration_count: 2` ✅，迭代一 dtype 口径 DESIGN §7 ↔ PLAN.md 均为 float16 ✅；UB 预算闭环 ✅（tmpBuffer 计入、tmpSumBuf=`AlignUp(U,VL)×4` 三处同步、rChunkMax 上界 188 独立复算无误）；950-only 隔离 ✅（仅 arch35/ascend950，无 A2/A3 代码路径，`SUPPORT_COMPUTE_UNIT=ascend950`，binary 配置仅 `config/ascend950/`）；不新增 aclnn ✅（`ACLNNTYPE=aclnn_exclude`，不创建 `op_api/`，全文无 `aclnnL2Normalize*`）。

---

## 上一轮问题闭环核对（4/4 闭环）

| # | 上轮问题 | 闭环核对结论 |
|---|---------|------------|
| HIGH-1（DESIGN-PLAN-1）迭代一 dtype 互斥（DESIGN float32 vs PLAN float16）+ 虚假"一致"声明 | **✅ 已闭环**。DESIGN §7 迭代一全线改为 float16：主线 `AR_FULLLOAD` 单 dtype（float16，全链含 VF 寄存器 Cast 链 b16→b32→b16）；并行穿刺 `ELEWISE`/`AR_SPLIT_D`/`ARA_STRIDED`/`MULTI_SEG` 4 项均 float16（与 PLAN 迭代一穿刺列表逐项对应）；ST"L0 基础用例（FP16、单轴尾轴归约……验收 = float16 L0 核心用例通过）"；选型依据改为"float16 即验证最难 Cast 路径，迭代二 float32 为纯子集"。与 PLAN.md（行 76 单 dtype float16、行 80 主线 float16、行 81-84 穿刺 1-4 全 float16、行 42 验收 float16 L0、行 99 迭代二扩展双 binary）逐项一致；§7"本表与 docs/PLAN.md 保持同一划分"声明现为**真实** |
| HIGH-2（DESIGN-TIL-2）AR_FULLLOAD `tmpSumBuf` 公式 `⌈ubFactorN/VL⌉×4` 错误 | **✅ 已闭环**。§3.9 改为 `AlignUp(ubFactorN, VL) × 4`（行数按 VL 向上对齐，覆盖 AR 逐行 `StoreUnAlign` 最低 `ubFactorN×4` 需求）；§3.4 Step 4 不等式（`AlignUp(U, VL)·4` 项）、§3.10 表格与数值演算（`20·U·B + AlignUp(U,64)·4 + 4096 ≤ 245760`；U_max=11 行/批，占用 229632B ≤ 245760B；U=12 越界 250112B）同步修正。本轮独立复算全部无误，且与 DESIGN_PREP §4.3、grad 生产代码 `dx_full_load.h:72-73`（`AlignUp(ubFactorN_, V_LENGTH) * sizeof(float)`，本轮直读）、SDK AR 实现 `reduce_common_ar_reuse_align_less_than_vl_3510_impl.h`（逐行 `StoreUnAlign` 每行写 1 个元素，本轮直读）三方一致。各档 U_max 结论不变，预算"✅通过"结论不翻转 |
| MED-1（DESIGN-TIL-3）dtype 机制措辞与 DECL 代码不一致 | **✅ DESIGN.md 内已闭环**。§1.1 旧措辞已删除；§1.4（映射表 dtype_policy 行）、§3.2（"dtype 不进 TilingKey DECL（DECL 仅 partition/mode 两个 uint 维度）"）、§3.5（"dtype 经编译期 DTYPE_X 按 binary 变体实例化"）、§7 穿刺说明统一为正确机制；DECL 代码块（§3.2）与 Step 5 调用（仅 `(partition, mode)`）自洽。本轮直读 grad `l2_normalize_grad.cpp:17-18` 注释（"The framework defines DTYPE_X … compiles one binary per dtype variant; the runtime TilingKey only distinguishes load form / reduction shape / empty"）与 grad `binary.json`（按输入 dtype 双变体、无 dtype 维度）实证支持；DESIGN.md 全文 grep 无"TilingKey 的 dtype 维度"残留。**残留新发现**：PLAN.md 行 64 与 DESIGN_PREP §2.2/§7 仍保留旧措辞（design-fix 不触达这两份文档）→ 记为本轮 MED-A（见问题清单），不构成 DESIGN 内缺陷 |
| LOW-1（DESIGN-DELIV-1）op_graph 与公共头共存说明缺失 | **✅ 已闭环**。§2.1(1) 新增"与公共头既有声明的共存"段：指明 `ops-nn/common/inc/op_graph/op_nn_proto_extend.h:1936-1941` 已有逐 token 相同声明（本轮直读复核一致）、对齐 grad 双处声明生产先例（公共头 + grad 自有 proto 均可编译上板）、可选 `OPS_PROTO_DEF_L2NORMALIZE` guard 写法（grad `l2_normalize_grad_proto.h:45-55` 的 `OPS_PROTO_DEF_L2NORMALIZEGRAD` 本轮直读确认存在）、两处声明内容保持逐 token 一致 |

---

**API 演练记录**:

覆盖 DESIGN §3.5/§3.6/§3.7 全部关键 API 调用。验证方式：本地 CANN 9.2.0 SDK header 直读（编译期真值源）+ 仓内生产先例交叉验证，本轮对下列条目逐项重新打开核对；SDK header 无内嵌图片。

| API | 文档路径 | 已读配图 | 关键参数推导 | 结论 |
|-----|----------|----------|--------------|------|
| `AscendC::Reg::Maxs` | `x86_64-linux/ascendc/include/basic_api/interface/reg_compute/kernel_reg_compute_vec_binary_scalar_intf.h:40` | 无（header 直读） | `Maxs(S& dstReg, S& srcReg, U scalarValue, MaskReg& mask)`——标量 helper；作用于 square_sum、位于 sqrt 内部（红线） | ✅ 签名/行号/语义成立 |
| `AscendC::Reg::Sqrt` | `.../reg_compute/kernel_reg_compute_vec_unary_intf.h:48` | 无 | `Sqrt(U& dstReg, U& srcReg, MaskReg& mask)`——必须后于 Maxs | ✅ |
| `AscendC::Reg::Mul`/`Div`/`Sub`/`Max` | `.../reg_compute/kernel_reg_compute_vec_binary_intf.h:40/43/37/46` | 无 | 二元寄存器运算，`__simd_callee__` VF-safe | ✅ |
| `AscendC::Reg::Cast` + `CastTrait`/`RoundMode::CAST_RINT` | `.../reg_compute/kernel_reg_compute_vec_vconv_intf.h:35`；trait 实证 grad `l2_normalize_grad_regbase_common.h:62-75`（本轮直读：`castTraitB162B32` ZEROING / `castTraitB322B16` CAST_RINT） | 无 | b16→b32 widening / b32→b16 narrowing，寄存器内转换不物化 FP32 中间 buffer | ✅ |
| `ReduceSum<float, Pattern::Reduce::AR/RA, isReuseSource>`（显式 tmpBuffer 重载） | `x86_64-linux/asc/include/adv_api/reduce/reduce.h:232-244`（本轮直读） | 无 | `(dst, src, sharedTmpBuffer, srcShape[], srcInnerPad)`；平台分支 `__NPU_ARCH__==2201/3510/5102` 实证 | ✅ |
| 3510 Pattern ReduceSum dtype/位置约束 | `asc/impl/adv_api/detail/reduce/reduce_sum/reduce_sum_3510_impl.h:106-114`（本轮直读） | 无 | `CheckTensorPos` 强制 dst/src/sharedTmpBuffer 均为 UB；`static_assert` 限 `int32/uint32/float/int64/uint64`（**无 half**）→ FP16 必须先升 FP32；仅支持 AR/RA | ✅ |
| `Pattern::Reduce` 枚举 9 维上限 | `asc/impl/adv_api/detail/reduce/reduce_common_util_impl.h:36-51`（本轮直读） | 无 | `PATTERN_ARARARARA = 9` → `shape[9]`/`strides[9]` 容量闭合成立 | ✅ |
| AR 归约 dst 布局（tmpSumBuf 尺寸依据） | `asc/impl/adv_api/detail/reduce/reduce_common_ar_reuse_align_less_than_vl_3510_impl.h:84-98`（本轮直读）；grad 生产分配 `dx_full_load.h:72-73`（本轮直读） | 无 | 逐行 `StoreUnAlign` 每行写 1 个 fp32（最低需 `ubFactorN×4` B）；grad 分配 `AlignUp(ubFactorN, V_LENGTH)×sizeof(float)` → DESIGN §3.9 修正后公式 `AlignUp(ubFactorN, VL)×4` 与先例/实现一致（HIGH-2 闭环证据） | ✅ |
| Level 2 `ReduceSum<T, isSetMask>(dst, src, sharedTmpBuffer, count)` | `asc/include/interface/kernel_operator_vec_reduce_intf.h:182-184`（本轮直读） | 无 | `count` 有效长度；sharedTmpBuffer 须 UB LocalTensor | ✅ |
| `WholeReduceSum`（备选） | `asc/impl/basic_api/dav_3510/kernel_operator_vec_reduce_impl.h:483/502`（本轮直读 `WholeReduceSumImpl`） | 无 | 回退选项，白名单在册 | ✅ |
| `LocalTensor::GetValue/SetValue` + `SetFlag/WaitFlag<HardEvent::V_S/S_V>` | grad `l2_normalize_grad_regbase_dx_split_d.h:115-126`（本轮直读：V_S 同步后 `GetValue(0)`、`SetValue` 配 S_V） | 无 | VF 写→标量读须 V_S 同步（EVENT_ID0） | ✅ |
| `DataCopy<float, LoadDist::DIST_BRC_B32>` / `DataCopy<T, StoreDist::DIST_PACK_B32>` | `.../reg_compute/kernel_reg_compute_utils.h:160/191`（本轮直读枚举）；用法 grad `dx_full_load.h:157`、`regbase_common.h:106` | 无 | 标量→全 lane 广播 load / FP16 打包写回 | ✅ |
| `UpdateMask<T>`/`CreateMask`/`MaskReg` | `.../reg_compute/kernel_reg_compute_maskreg_intf.h:38`（本轮直读，条件编译含 `__NPU_ARCH__==3510`） | 无 | 有效通道控制，非同步 | ✅ |
| `DataCopyPad` + `rightPadding` | `asc/include/basic_api/kernel_struct_data_copy.h:222-237`（本轮直读，`DataCopyPadExtParams` 含 `__NPU_ARCH__==3510` 专属分支） | 无 | `blockLen` 有效字节数；`rightPadding=true` 补零避免 VEC_ERROR | ✅ |
| `Duplicate` | RegBase 白名单 L65 + grad `dx_full_load.h:108-109`（本轮直读） | 无 | 归约 buffer 预清零 | ✅ |
| `TPipe`/`TQue`/`TBuf`/`InitBuffer(que,2,size)` | `ascendc/include/basic_api/interface/kernel_tpipe.h` 等；grad 全量使用（`dx_full_load.h:66-73` 本轮直读） | 无 | 双缓冲管道 | ✅ |
| `GetBlockIdx()` / `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` | grad `dx_full_load.h:78-80` / `l2_normalize_grad.cpp:33`（本轮直读） | 无 | 与 tiling `usedCoreNum` 比较做核裁剪 | ✅ |
| `ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_UINT_DECL`/`ASCENDC_TPL_UINT_SEL`/`ASCENDC_TPL_ARGS_SEL`/`GET_TPL_TILING_KEY`/`ASCENDC_TPL_SEL_PARAM` | `asc/include/utils/tiling/template_argument.h:79/86/93/94/291/325`（本轮直读；`FastEncodeTilingKeyDirect` 按 DECL 值索引编码）；include 路径 `ascendc/host_api/tiling/template_argument.h` 经 `bnll_tiling_key.h:16`（本轮直读）生产用法实证 | 无 | uint 维度值必须在 DECL 列表内；另实证 bnll 为 `ASCENDC_TPL_DATATYPE_DECL(D_T_X,...)` 形态（dtype 进 DECL），与本设计选择的 grad 形态（dtype 不进 DECL）确为两种不同机制——DESIGN 措辞取后者且引用 grad 注释，准确 | ✅ |
| `REGISTER_NONE_TILING` | `asc/impl/basic_api/utils/kernel_utils_macros.h:365-369`（本轮直读：`__CHECK_FEATURE_AT_PRECOMPILE` 分支 / 空 fallback） | 无 | 未注册 struct 模式；与 `REGISTER_TILING_DEFAULT` 互斥 | ✅ |
| `GET_TILING_DATA_WITH_STRUCT` | 仓内 arch35 生产 kernel 广泛使用；Host 侧配对 `SaveToBuffer + SetDataSize` 先例 `cross_entropy_loss_tiling.cpp:392-394`（本轮直读） | 无 | 按流 struct 取数（memcpy 语义），置于 `if constexpr` 分支内 | ✅ |
| `PlatformAscendC`/`GetCoreNumAiv()`/`GetCoreMemSize(CoreMemType::UB,...)` | `asc/include/utils/tiling/platform/platform_ascendc.h:115/145`（本轮直读） | 无 | 核数/UB 运行时动态获取 | ✅ |
| `TOTAL_UB_SIZE = 248*1024`（3510 典型值佐证） | `asc/impl/basic_api/utils/kernel_utils_constants.h`（本轮直读 `__NPU_ARCH__==3510` 分支：`TOTAL_UB_SIZE = TMP_UB_OFFSET = 248*1024`、`VECTOR_REG_WIDTH=256`→VL=64 同源） | 无 | 248KB 仅为典型参考值，禁止硬编码——DESIGN 口径成立 | ✅ |
| `IMPL_OP_OPTILING(...).Tiling(...).TilingParse<...>(...)` | grad `l2_normalize_grad_tiling.cpp:279-283`（本轮直读） | 无 | tiling 注册形态同构 | ✅ |
| （红线对照）grad 公式顺序 | grad `dx_full_load.h:159-160`（本轮直读）：`Sqrt(...); Maxs(..., eps_, ...)` | 无 | grad 为先 Sqrt 后 Maxs，与本算子 spec 相反——DESIGN"严禁照抄"警示属实 | ✅ 红线方向正确 |

**结论**：DESIGN §3.7 所列 API 全部经真值源本轮复验属实，无未验证 API 被标注"已验证"；DESIGN-API-4 通过。上轮 HIGH-2 涉及的 `tmpSumBuf` 尺寸推导链条（SDK AR 实现 → grad 先例 → DESIGN §3.9）三方一致，修复成立。

---

**spec.yaml 一致性映射核对**（DESIGN-SPEC-1）:

DESIGN.md §1.4 含「spec.yaml 一致性映射」章节（字面命中），且经逐字段核对，dtype 矩阵 / shape / invariant / boundary case / tolerance 与 spec.yaml 字段值一一对应：

| spec 字段 | DESIGN 承接位置 | 是否一致 |
|-----------|-----------------|----------|
| `op.paradigm_groups`（2 条 combination，switch=axis；`[]`→Elementwise、非空→Reduction+Broadcast） | §1.1 条件范式路由行、§3.2 分区 A/B + TilingKey 分区维度、§3.4 Step 3、§3.5 单入口分发 | ✅ |
| `op.platform_constraints.supported_chips: [Ascend950PR, Ascend950DT]` | §1.1 目标芯片、§2.2 架构目录、§3.1 | ✅ |
| `op.error_codes`/`error_code_scopes`（public 4 项 + internal_error 仅 probe） | §1.2 公开错误契约、§2.4、§3.4 Step 1 | ✅ |
| `inputs[].dtype_set: [float16, float32]`/`rank_range: [1,8]`/`layout: ND` | §1.1、§2.1、§2.4、§3.4 Step 1.2/1.3 | ✅ |
| `attributes.axis`（list[int64]，default `[]`，`[-rank, rank)` 越界拒绝，空列表不归约） | §1.2、§2.1、§2.4、§3.4 Step 1.4（转正/越界/去重） | ✅ |
| `attributes.eps`（float32，default 0.0001，sqrt 内部，无值域校验） | §1.2、§1.3、§2.4、§3.4 Step 1.5（"原样读取下发，不做任何值域校验"） | ✅ |
| `outputs[].shape_rule`（y.shape=x.shape）/`dtype_rule`/`layout: ND`/`aliasing: none` | §2.1、§2.3、§3.4 InferShape（含 shape range 传播） | ✅ |
| `shape_constraints.global_constraints` + notes（空 Tensor/重复 axis/NaN-Inf 待 probe） | §1.2、§2.4、§3.5 边界小结、§5.2 | ✅ |
| `dtype_policy`（same_as_first_input；fp16→fp16、fp32→fp32；accumulator float32） | §1.1、§3.5（编译期 dtype 实例化）、§3.9/§3.10 | ✅（dtype 机制措辞 DESIGN 内已统一；PLAN/DESIGN_PREP 残留见 MED-A，不影响 spec 字段映射本身） |
| `broadcast`（kind: none + `internal_broadcast`：len(axis)>0 时 keepdims 分母→x.shape） | §1.2、§2.3 步骤⑤、§3.5(2)(4)(5)、§3.8 | ✅ |
| `math_semantics.formula`（cast→square→sum/恒等→maximum(eps)→sqrt→div→cast；**先 max 后 sqrt**） | §1.3（公式 + numpy_expr 原文逐行一致）、§2.3 计算链 ①~⑦、§3.5 各模板、§3.6 API 映射 | ✅ 顺序锁定为 Maxs→Sqrt，与 grad 相反已显式红线 |
| `math_semantics.reference_oracle`（TF FP64，仅限 locked_golden_domain，域外禁 golden） | §1.3、§5.2、§8 Design Contract | ✅ |
| `math_semantics.pending_device_probes`（8 cases） | §1.2 结果适用域、§3.5(6) EMPTY 兜底、§5.2、§5.4 设备 probe 计划 | ✅ 不固化域外断言 |
| `invariants`（output_shape_matches_input、no_intermediate_leak） | §1.3、§3.5 边界小结（独立写 y，不原地） | ✅ |
| `composition`（8 primitives + no_leak + fusable_groups） | §1.2 计算链 | ✅ |
| `numerical_stability`（fp16_upcast_to_fp32、square_sum_floor_before_sqrt） | §1.2、§3.1 依据 4、§5.2、§8 | ✅ |
| `numerical_tolerance.per_dtype`（fp16：rtol=atol=0.001953125、limit 0.1；fp32：rtol=0.0009765625、atol=0.0000152587890625、limit 0.01；matched_ratio 0.99；混合容差公式） | §1.4、§5.2、§8（本轮独立复算 2^-9/2^-10/2^-16 无误） | ✅ |
| `boundary_conditions`（11 条） | §3.4（校验）、§3.5 边界小结表、§7/PLAN.md 全覆盖表 | ✅ 11/11 在校验+ST 层承接；**其中 case 2「reduce 轴长度为 1」缺 §3.5 显式承接行且路由依赖合轴消歧**（见 MED-B，语义本身正确、ST 已覆盖，不改变字段映射一致性结论） |
| `extreme_inputs`（4 条：全零、fp16 上溢 60000.0、subnormal、min/max 交替） | §5.2、§7/PLAN.md 全覆盖表 | ✅ 4/4 承接 |
| `determinism`（required、stable_in_axis、bitwise_reproducible、不要求跨 tiling bitwise） | §1.4、§2.3、§5.2（行内单核完整累加、chunk 合并次序固定） | ✅ |

**DESIGN-SPEC-1：通过**（章节在、映射全、数值逐位一致；case 2 的显式化建议见 MED-B）。

---

## 逐条款评审结论

| 条款 ID | 结论 | 要点 |
|---------|------|------|
| DESIGN-ALGO-1 | ✅ | 公式与 spec `math_semantics` 逐项一致（numpy_expr 原文引用）；`d=sqrt(max(s,eps))`、空 axis `s=x²`；计算链 ①Mul→②ReduceSum→③Maxs→④Sqrt→⑤广播→⑥Div→⑦Cast 顺序正确 |
| DESIGN-ALGO-2 | ✅（含 MED-B） | 11 boundary + 4 extreme 中 10+4 显式承接；EMPTY 兜底不越界不承诺；eps/NaN/Inf 走纯浮点路径不加拦截；**唯一缺口**：boundary case 2「reduce 轴长度为 1」无显式承接行、路由依赖合轴消歧（MED-B，见问题清单） |
| DESIGN-ROUTE-1 | ✅ | RegBase（SIMD-Regbase）四层模型直接承接 DESIGN_PREP §1，未重新决策；DAV_3510 + vector 类命中默认分支 |
| DESIGN-ROUTE-2 | ✅ | 5 条选型依据可追溯；AR API 选型偏离论证（§3.5(2)，对标范式 S1 Level 2 处方）、DB=2 偏离论证（§3.5(3)）、广播范式走查偏离（§3.8 三步）均留痕 |
| DESIGN-TIL-1 | ✅ | 核间切分逐模板论证（ELEWISE 4KB/512 对齐、AR 行均分（含全轴归约退化的显式评估）、ARA tile 均分三约束、MULTI_SEG 分组切分、EMPTY 不切分）；核数零字面量 |
| DESIGN-TIL-2 | ✅（含 LOW-B） | UB 预算表存在（C4 满足）且经本轮独立复算全部 ≤ 245760B 不超限；tmpSumBuf 已修正为 `AlignUp(U,VL)×4` 且 §3.4/§3.9/§3.10 三处同步；AR/RA/Level2 tmpBuffer 均计入；rChunkMax=188（fp32 C=64）复算无误、255 物理超限风险对照成立；AR_SPLIT_D 小 buffer 存在 4B 级记账歧义（LOW-B，不影响上界结论） |
| DESIGN-TIL-3 | ✅ | 6 TilingKey ↔ 6 条 `ASCENDC_TPL_ARGS_SEL` ↔ §3.4 判定表 7 行（ARA 全载/分载合一且判定留痕）一一对应；dtype 不进 DECL 措辞在 DESIGN 内已统一（MED-1 闭环）；TilingKey 6 → iteration_count=2 与 PLAN.md/DESIGN_PREP 三方一致 |
| DESIGN-API-1 | ✅ | 每处 API 参数/单位/范围经 SDK header 本轮直读演练（见演练记录表） |
| DESIGN-API-2 | ✅ | 3510 Pattern ReduceSum 无 half（static_assert 直读）→ FP16 先升 FP32 路径成立且必要 |
| DESIGN-API-3 | ✅ | sharedTmpBuffer 须 UB LocalTensor（CheckTensorPos 直读）→ §3.9 全模板 tmpBuf 计入预算成立 |
| DESIGN-API-4 | ✅ | §3.7 记录完备且本轮抽查全部属实；无未验证 API 标"已验证"；废弃宏禁令（TILING_KEY_IS/BEGIN_TILING_DATA_DEF）贯穿 §3.2/§3.4/§3.5/§8 |
| DESIGN-BRANCH-1 | ✅ | §3.2 模板划分表 dtype×shape×触发条件×存在原因完备；§2.3 明确不重复 TilingKey（由 §3.2/§3.4 单一承接） |
| DESIGN-REQ-1 | ✅ | REQUIREMENTS §4.1-§4.8 逐条承接；REG_OP 三方逐 token 一致（DESIGN §1.2/§2.1(1) ↔ REQUIREMENTS §6.1 ↔ canndev `nn_batch_norm_ops.h:50-55` 本轮直读复核）；§3 调用方式表、§5 不新增 aclnn、§8 约束（workspace=0 论证、确定性）均承接 |
| DESIGN-SPEC-1 | ✅ | 见上方「spec.yaml 一致性映射核对」表 |
| DESIGN-PERF-1 | ✅ | 双缓冲流水论证、AR_SPLIT_D DB=2 偏离论证、广播零物化、FP16 寄存器 Cast 省 UB；无性能硬指标下"先契约后基线" |
| DESIGN-PLAN-1（跨文档一致性） | ✅（含 MED-A/LOW-A/LOW-C） | 迭代划分、迭代一 dtype（float16）、穿刺列表（4 项）、验收口径 DESIGN §7 ↔ PLAN.md 全部一致（HIGH-1 闭环，"同一划分"声明真实）；残留 3 处 PLAN/DESIGN_PREP 旧措辞（MED-A/LOW-A/LOW-C，见问题清单） |
| DESIGN-DELIV-1（交付件形态） | ✅ | 交付件清单/目录形态对齐同族 grad；op_api 不创建、aclnn 审计文档定位准确；公共头共存说明已补（LOW-1 闭环） |

---

**问题清单**:

| 条款 ID | 严重度 | 证据(DESIGN位置) | 文档依据 | 修复建议 |
|---------|--------|------------------|----------|----------|
| DESIGN-PLAN-1（dtype 机制措辞跨文档残留） | **MED** | DESIGN §1.4/§3.2/§3.7 已统一为"dtype **不进 TilingKey DECL**（DECL 仅 `partition`/`mode` 两个 uint 维度），经 `binary.json` 双 binary 变体 + 编译期 `DTYPE_X` 实例化区分"（与 grad `l2_normalize_grad.cpp:17-18` 注释、grad `binary.json` 按 dtype 双变体机制实证一致）。但 **PLAN.md 行 64** 仍写"dtype……通过 **TilingKey 的 dtype 维度编码** + `binary.json` 双 binary 变体区分"，**DESIGN_PREP §2.2（行 55）/§7（行 250）** 同款残留——与 DESIGN 统一后口径互斥（"dtype 维度编码"是 bnll 形态 `ASCENDC_TPL_DATATYPE_DECL`，本设计明确未采用）。属 design-fix 只改 DESIGN.md 遗留的同步缺口。**不影响唯一实现路径**：DECL 代码块（§3.2）为唯一权威实现规范且自洽，binary.json 双变体名称（`L2Normalize_float16`/`L2Normalize_float32`）、迭代划分与验收口径两文档完全一致，"6 个模板 TilingKey、dtype 不占计数、iteration_count=2"的功能结论一致 | C7 边界项判定原则（实现路径可唯确定 → MED）；grad `l2_normalize_grad.cpp:17`、grad `binary.json`、`bnll_tiling_key.h:18`（两机制差异本轮直读实证）；上轮 MED-1 同源 | 主 Agent 将 PLAN.md 行 64 与 DESIGN_PREP §2.2/§7 的措辞同步为"dtype 不进 TilingKey DECL，经 binary.json 双 binary + DTYPE_X 实例化区分"（重发 PLAN 措辞更新/design-prepare 同步；design-fix 无法触达这两份文档）。DESIGN.md 本身无需再改 |
| DESIGN-ALGO-2（boundary case「reduce 轴长度为 1」路由消歧缺失） | **MED** | spec boundary case 2（`x.shape=[2,1,3], axis=[1]`，matches_oracle）为 11 条中唯一在 §3.5 边界小结表（8 行）无显式承接行的 case（DESIGN 全文 grep 无"轴长度"字样）。其路由依赖一个未言明的消歧：§3.4 合轴规则"消除 size=1 且内存连续的冗余维"（承自 reduction/patterns.md 原文，不分 A/R 标记）按字面读会消除 R(1) → 合轴后纯 A(6)、`segCount=0`，而 §3.4 判定表 7 行（totalNum==0 / axis 空 / segCount==1×4 / segCount≥2）无一行匹配 → 路由未闭合；按"size=1 的 R 维保留"读则 `A(2),R(1),A(3)` → segCount=1、a0Size=3 → ARA_STRIDED rChunk=1 正确覆盖（§3.3 segCount 字段语义"1 = 单段"与 §3.5(4) rChunk≥1 兜底支持此读）。**数学结果无歧义**（单元素归约 ≡ 恒等，`s=x²`，ARA-rSize=1 与 ELEWISE 等价两读均正确），PLAN/ST 全覆盖表已含此 case（迭代二实测必经），无静默出错风险 | spec.yaml `boundary_conditions` case 2；reduction/patterns.md「合轴」；§3.4 判定表全量性要求 | 在 §3.4 合轴描述补一句消歧（二选一）："合轴的 size=1 消除仅针对 A 维，size=1 的 R 维保留（由 ARA/AR 以 rSize=1 覆盖）"，或增补判定表行"axis 非空且合轴后无 R 段 → 路由 ELEWISE（单元素归约数学等价逐元素）"；并在 §3.5 边界小结表补"reduce 轴长度 1"行。修复路径：主 Agent 发 `ascendc-ops-designer` 的 `scene: design-fix` 补句 |
| DESIGN-PLAN-1（PLAN 穿刺4 累加器旧口径） | **LOW** | PLAN.md 行 84 穿刺4 memory strategy"段间 partial 累加器（**每分组 1 个 fp32**）"（DESIGN_PREP §4.3 同款）为统一前旧口径；DESIGN §3.5(5)/§3.9 已统一为"累加器恒按最内 A0 列向量（`alignedCols × 4`）分配核算——AR 段行标量为单槽退化"，§3.10 按保守超集（列向量）核算。DESIGN 为实现权威且预算取保守侧，结论不受影响 | 上轮 MDE #11（MULTI_SEG 累加器两形态统一口径）修复范围仅 DESIGN.md | 随 MED-A 的 PLAN/DESIGN_PREP 措辞同步一并把穿刺4 该格改为"段间 partial 累加器（最内 A0 列向量口径）" |
| DESIGN-TIL-2（AR_SPLIT_D 小 buffer 记账歧义） | **LOW** | §3.9 AR_SPLIT_D 同时列出 `rowAccBuf`（4B，逐行）与 `tmpSumBuf`（4B，逐行）两个 UB TBuf，且 §3.9 scalar/register 注又称"rowAcc 为标量寄存器累加器"——而 §3.10 公式 `(2·es+2·es+4)·chunkColsAlign + 4096 + 32 + 4` 仅计一个 4B。三处口径存在 4B 级记账歧义。本轮复算：补齐另一个 4B 后 `20C ≤ 241624 → C ≤ 12081` 不变、余量仍正，chunkCols 上界与"恒可满足"结论均不变 | §3.9 表 vs §3.10 公式逐项对照 | 建议随 design-fix 统一：要么明确 rowAcc 为标量寄存器（从 §3.9 表删除 rowAccBuf 行、§3.10 保持单 +4），要么 §3.10 公式补第二个 +4；二者取一即可 |
| DESIGN-PLAN-1（infershape UT 迭代排期差） | **LOW** | DESIGN §7 迭代一 UT 列含"infershape 一进一出传播"，而 PLAN.md 将 infershape UT 排在迭代二（`a2: 全 TilingKey 分支 UT + infershape UT（无回归）`）；迭代一 UT 侧重表述亦略有差异（DESIGN"合轴/全载阈值/2VL 对齐推导" vs PLAN"合轴/TilingKey 判定 + AR_FULLLOAD kernel 逻辑"）。属排期粒度差，非互斥结论：两文档 UT 交付全集一致（§6 交付件亦同列 tiling UT + infershape UT），验收口径一致 | DESIGN §7 表 vs PLAN.md iterations | 建议随 PLAN 措辞同步对齐：PLAN 迭代一 a2 补"infershape 一进一出传播"或 DESIGN §7 迭代一 UT 列去掉该项（以 PLAN 排期为准），二选一 |

---

## 判定说明

- 按 C7 严重度校准：**0 条 HIGH** → **状态 = ✅通过**。上轮 2 条 HIGH（跨文档迭代 dtype 互斥、tmpSumBuf 公式错误）经本轮证据级复核确认已彻底闭环：迭代一 dtype 口径 DESIGN §7 ↔ PLAN.md 逐项一致且"同一划分"声明真实；tmpSumBuf 公式与 SDK AR 实现、grad 生产先例、DESIGN_PREP §4.3 三方一致，§3.4/§3.9/§3.10 数值经独立复算全部正确。
- 需求承接（C5）无缺项：REQUIREMENTS §4 全量承接，REG_OP 三方逐 token 一致；spec boundary case 2 在校验与 ST 层均有承接（MED-B 为路由显式化/消歧建议，数学语义正确、ST 已覆盖，非需求缺项）。UB 预算表存在且经独立复算不超限（C4 不触发）。
- 本轮 2 条 MED 均不满足 HIGH 判据：MED-A 的唯一实现路径由 DESIGN §3.2 DECL 代码块锁定（两文档功能结论一致，仅机制描述措辞互斥，同上轮 MED-1 性质）；MED-B 的数学结果无歧义、输入类极窄（全部归约维 size=1）、ST 迭代二强制实测兜底、一句消歧即可闭合。按边界项判定原则（能确定唯一实现路径 → MED/LOW）归级，未将实质性缺口放水、亦未将措辞残留升级阻断。
- 公式顺序红线（先 Maxs 后 Sqrt，与 grad 相反）在 §2.3/§3.1/§3.5/§3.6/§3.8/§5.2/§5.4/§8 全部正确且方向经 grad 源文本轮再验证；950-only 隔离与"不新增 aclnn"红线无违反；废弃宏禁令贯穿全文。
- 修复建议路径：MED-B → `ascendc-ops-designer` 的 `scene: design-fix`（DESIGN §3.4 补句 + §3.5 补行，可顺带 LOW-B）；MED-A/LOW-A/LOW-C → 主 Agent 同步 PLAN.md/DESIGN_PREP 措辞（design-fix 不触达该两份文档）。均不阻断进入开发阶段。
