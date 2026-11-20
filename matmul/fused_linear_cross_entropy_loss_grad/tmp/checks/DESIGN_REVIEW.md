# DESIGN_REVIEW — fused_linear_cross_entropy_loss_grad 方案设计评审（design-review，CP2 前置）

**状态**: ✅通过

**条款总数**: 15 | 通过: 15 | 发现问题(HIGH): 0 | 需关注(MED): 5 | 建议(LOW): 2

> 判定依据（C7 严重度校准）：`**状态**=❌失败` 当且仅当存在 ≥1 条 HIGH（设计逻辑/数学语义错误、spec 一致性违规、跨交付文档互斥矛盾、UB 预算缺失/超限、需求承接缺项、未验证 API 标"已验证"）。本轮逐条款核查未发现 HIGH 级实质性缺陷；5 条 MED 均为「实现路径与契约取值可唯一确定」的一致性/精度论据/验证覆盖类问题，不构成阻断。

---

**API 演练记录**:

> 评审方法（C2）：DESIGN §3.6/§3.7 每一处关键 API 均独立调 `ascendc-docs-search` 演练——本地 CANN 安装头文件（/usr/local/Ascend/cann-9.1.0，与目标容器 CANN 9.0.1 同代、为可信来源「CANN 安装路径下的文件」）签名级实测 + `ascendc-api-best-practices` 参考条款核对。所有已查参考文档经检查均**无内嵌图片**（0 处），「已读配图」列为空属客观结果而非省略。DESIGN 中标"待验证"的条目（Cast/GetValue/SetValue/Duplicate/标量变体/Broadcast/NDDMA/CrossCore 族）已如实标注、未被当作已验证使用（DESIGN-API-4 通过）；下表记录独立演练结论。

| API | 文档路径 | 已读配图 | 关键参数推导 | 结论 |
|-----|----------|----------|--------------|------|
| `AscendC::Matmul`（KFC 路由） | `$CANN/x86_64-linux/asc/include/adv_api/matmul/matmul_intf.h`（本地 9.1.0 同文件实测；容器 9.0.1 引用见 DESIGN_PREP A-3） | 无内嵌图片 | `#if __NPU_ARCH__==2201\|\|3510 → impl/adv_api/detail/kfc/kernel_kfc.h`——条件编译路由与 DESIGN §3.1 主张一致（9.1.0 增加 kfc_register_obj.h 包含，不影响路由结论） | 路由成立；**用法组合仍按 P-1 POC**（DESIGN 已如实标待验证）✓ |
| `SetTensorA`/`SetTensorB` | `$CANN/x86_64-linux/asc/impl/adv_api/detail/matmul/matmul_impl_base.h` L104-117 | 无内嵌图片 | `SetTensorA(const GlobalTensor<SrcAT>&, bool isTransposeA=false)`——wgrad `isTransposeA=true` 免物化转置（物理 U[BT,V] 表达逻辑 U^T[V,BT]）签名成立 | ✓ 已验证（与 DESIGN A-4 一致） |
| `SetSingleShape`/`SetOrgShape` | 同上 L100-102 | 无内嵌图片 | `SetOrgShape(orgM,orgN,orgK[,Ka,Kb,Kc])`、`SetSingleShape(singleM,singleN,singleK)` 签名存在，尾块/非对齐用法符合 DESIGN §3.5 段1/段3 | ✓ 签名成立；尾块调用面随 P-1（V-3，设计已标） |
| `IterateAll` | `$CANN/x86_64-linux/asc/impl/adv_api/detail/matmul/matmul_impl.h` L65-66 | 无内嵌图片 | `IterateAll(const GlobalTensor<DstT>& gm, uint8_t enAtomic=0, ...)`——默认 0 非原子；参考 api-matmul.md L185 `enAtomic=2` 为 ATOMIC_ADD，故 DESIGN `enAtomic=0` 禁原子主张正确 | ✓（确定性口径成立） |
| `matmul_tiling::MatmulApiTiling` | `$CANN/x86_64-linux/asc/include/tiling/matrix/matmul_tiling_base.h` L377/L508；`matmul_tiling.h` L44 | 无内嵌图片 | `SetShape(int32_t m,n,k)`、`SetMatmulConfigParams`、`GetTiling(optiling::TCubeTiling&)`——CANN 9.x 形态，无 8.x 的 SetATile/SetBTile，与 DESIGN A-5 一致 | ✓ 已验证 |
| `optiling::TCubeTiling` | `$CANN/x86_64-linux/asc/include/tiling/matrix/matmul_tilingdata.h` L21-50 | 无内嵌图片 | 字段 M/N/Ka/Kb/singleCoreM/N/K/baseM/N/K/depthA1/depthB1/stepM/stepN/shareL1Size/shareL0CSize/shareUbSize 与 DESIGN §3.3/§3.7 字段清单一致（CANN 自有基建、仅消费） | ✓ 已验证 |
| `ASCENDC_TPL_*` 模板分发 | `$CANN/x86_64-linux/asc/include/utils/tiling/template_argument.h` L57-95 | 无内嵌图片 | `ASCENDC_TPL_UINT_DECL`/`ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_ARGS_SEL`/`ASCENDC_TPL_SEL`/`KERNEL_TYPE` 选择器族齐备（V-6 主张成立）；禁用 `TILING_KEY_IS`/自研 `BEGIN_TILING_DATA_DEF`、自研数据 plain struct 口径合理 | ✓ 已验证 |
| `AscendC::Exp` | `$CANN/x86_64-linux/asc/include/basic_api/kernel_operator_vec_unary_intf.h` L87-113 | 无内嵌图片 | `Exp(LocalTensor, LocalTensor, mask[], ...)` 与 count 形态存在；FP32 语义支持（V-7 一致） | ✓ 已验证 |
| `AscendC::Div`/`Mul`/`Sub` | `$CANN/x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_intf.h` L178/L137/L97；标量变体族文件 `kernel_operator_vec_binary_scalar_intf.h` 存在 | 无内嵌图片 | 二元向量形态存在；标量变体族文件存在但逐 op 待确认——DESIGN §3.7 如实标"待验证"，未当已验证使用 | ✓（族已验证；标量变体随 POC） |
| `AscendC::Cast`（FP32→FP16/BF16） | `$CANN/x86_64-linux/asc/include/basic_api/kernel_operator_vec_vconv_intf.h` L55-73 | 无内嵌图片 | 向量 Cast 签名存在于本地 9.1.0；DESIGN 保守标"待验证"（9.0.1 签名与 round mode 随 P-1 实测）——保守标注合规 | ✓ 存在性旁证；按待验证纪律执行 |
| `AscendC::Duplicate` | `$CANN/x86_64-linux/asc/include/basic_api/kernel_operator_vec_duplicate_intf.h` L47-62 | 无内嵌图片 | `Duplicate(dst, scalarValue, mask/count)` 存在——BT=0 清零路径可行 | ✓ 存在性旁证；按待验证纪律执行 |
| `LocalTensor::GetValue`/`SetValue` | `$CANN/x86_64-linux/asc/include/basic_api/kernel_tensor.h` L145-163 | 无内嵌图片 | UB 侧标量读写存在；GM 侧黑名单规避策略（先批量搬 UB）与 api-scalar-access §2.1/§3 Step 1 频率判据（每 512 元素行 1 次、非逐元素）一致 | ✓ 存在性旁证；按待验证纪律执行 |
| `DataCopyPad` + `DataCopyExtParams` | `$CANN/.../basic_api/kernel_operator_data_copy_intf.h` L381；`kernel_struct_data_copy.h` L188；api-datacopy.md L204-233/L197/L530 | 无内嵌图片 | 单位口径实测：blockLen=**Byte**、srcStride=**Byte**（3510 为 int64_t）、dstStride=**32B DataBlock**——与 DESIGN §3.5/§3.6 字节算术一致；`blockCount≤4095`；**DAV_3510 2D strided 隐式行上限 ~29-32（静默丢行）→ rb=16 + host 钳制**为正确防御（api-datacopy L530 防御三法之①） | ✓ 关键约束全部成立 |
| `CrossCoreSetFlag`/`CrossCoreWaitFlag`/`SyncAll` | `$CANN/.../basic_api/kernel_operator_block_sync_intf.h` L75-89；api-crosscore-sync.md §3/L184-189 | 无内嵌图片 | `CrossCoreSetFlag<modeId,pipe>` 模板形态 + WaitFlag 无模板形态=官方配对惯例 ✓；3510 专属 `SyncAll<isAIVOnly,SyncAllConfig>` 变体 ✓；flagId 保留区：SyncAll [11,14]、Matmul mode-4 [0,2N-1]、KFC `KFC_SYNC_ID=15`——DESIGN 取 {8,9,10} 避开全部保留区，合规 | ✓（编排细节随 P-3，设计已标） |
| `GET_TILING_DATA` | CANN 内置 arch35 算子实际使用（`opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/*/arch35/*.h` 命中宏）+ api-matmul.md §6 | 无内嵌图片 | 宏存在且仓 arch35 先例成立；**TilingHeader 必须 GM→stack、严禁 UB/L1（否则 MPU 507015）**——DESIGN §3.3/§3.9 stack-resident 口径与参考一致 | ✓ |
| `TilingContext::GetPlatformInfo` | `$CANN/x86_64-linux/include/exe_graph/runtime/tiling_context.h` **L438** | 无内嵌图片 | `fe::PlatFormInfos* GetPlatformInfo() const`——与 DESIGN §3.7 引用行号一致；UB 248KB/L0C 256KB（950PR 翻倍）/Cube 28(PCIE)~32(Server) 核经 npu-arch-guide.md L185-196 核实，运行期动态获取口径正确 | ✓ |

---

**spec.yaml 一致性映射核对**（DESIGN-SPEC-1）:

> DESIGN §1.4 含字面章节「spec.yaml 一致性映射」，存在性 ✓。以下为评审逐字段独立核对（spec.yaml 为结构化真值源，逐项对照 DESIGN 承接位置）：

| spec 字段 | DESIGN 承接位置 | 是否一致 |
|-----------|-----------------|----------|
| `op.name`/`category: FusedComposite`/`paradigms` | §1.1 | 一致 ✓ |
| `op.paradigm_groups`（单一 fusion 组，无 combination 分区） | §1.1「条件范式路由：无」/§1.4/§3.2 | 一致 ✓（TilingKey 不编码范式分区，仅 mode/dtype，正确） |
| `platform_constraints.supported_chips`（950PR/DT）/`requires_hccl: false` | §1.1/§1.2/§2.3 | 一致 ✓ |
| `error_codes`（null_input/shape_mismatch/dtype_not_supported/attribute_value_out_of_range ↔ 161001/161002） | §1.4/§2.1/§3.4 | 一致 ✓ |
| `inputs[].dtype_set`（grad=fp32；input_/weight={fp16,bf16}；targetMask=uint8；maskedTarget={int64,int32}；三可选=fp32） | §1.1/§2.1/§3.2 | 一致 ✓ |
| `attributes.labelSmoothing`（float32 host 标量，float_in_range[0,0]） | §1.3/§2.1/§3.4 | 一致 ✓ |
| `outputs[].shape_rule`（inputGradOut=(BT,H)、weightGradOut=(V,H)）/`dtype_rule`（跟随 input_）/`aliasing: none` | §1.3/§1.4/§3.4 | 一致 ✓ |
| `semantic_cases`（highPerformance：softmax 非空、logitsMax/sumExp forbidden-忽略；memorySaving：二者必填） | §1.2/§2.1/§3.4 步骤2 | 一致 ✓（高性能模式 P 直通"按值原样消费、不再归一化"与 formula 注释逐字对应） |
| `shape_constraints`（BT∈[0,2^63-1]；V≥128；H；MASK_BYTES×8≥BT；5 条 global_constraints） | §3.4 步骤1/§3.5 边界短路 | 一致 ✓（BT=0/H=0 kernel 短路、V<128/组合非法 op_api 拦截） |
| `dtype_policy.supported_combinations`（4 组）/`accumulator_dtype: float32` | §1.1/§3.2（TilingKey 基线 8=4 组×2 模式） | 一致 ✓ |
| `broadcast`（kind: none + input_alignment: fixed_contract） | §1.3/§1.4/§3.2 | 一致 ✓（算子内部行广播为 formula 内部行为，BC-2~BC-4 推导已留痕，不进 TilingKey） |
| `math_semantics.formula`（P/U/双 GEMM、np.clip(maskedTarget,0,V−1)、LSB-first unpackbits、位图极性 bit=1⟺越界） | §1.3（唯一真值源转写）/§3.5（步骤3/4/5） | 一致 ✓（U 物化 FP16/BF16 舍入为**已申报实现级偏离**，本轮裁定接受，见问题清单 #3 与「裁定事项」） |
| `reference_oracle`（absent: true + golden CPU 高精度口径） | §1.4/§5.2 P-4 | 一致 ✓ |
| `invariants`（batch_split_associativity / no_leak_intermediates） | §1.4/§8 Compute Chain | 一致 ✓ |
| `numerical_stability`（given_max_subtraction AP-004：禁本地重算 max/sum；fp32_intermediate_and_accumulator AP-007） | §3.5 合规点 1/2、§3.1 架构约束、§8 Precision Strategy | 一致 ✓（AP-007 字面口径与 U 物化的关系见裁定事项 1——建议 spec 注释补强，不阻断） |
| `numerical_tolerance.per_dtype`（fp16 rtol=atol=1.953125e-3、max_abs 0.1；bf16 1.5625e-2、1.0；ratio 0.99、metric max_relative） | §1.4/§5.2 P-1/§6/§8 | 一致 ✓（数值逐项相同；大 BT 万级用例为 ST 强制项） |
| `boundary_conditions`（**15 条** = 10 报错 + 5 功能） | §1.4（报错 10/功能 5，逐条枚举）/§3.5/§6 | 一致 ✓（**§5.4 措施 2 计数笔误"5 条参数校验报错"见问题 #1；PLAN.md"14 条"见问题 #2**） |
| `extreme_inputs`（7 条：NaN×3、fp16 上溢、targetMask 全 0/全 1、全零输出） | §1.4/§5.2 P-5/P-6/§7/PLAN 迭代三 | 一致 ✓ |
| `determinism`（required: true、accumulation_order: tree、bitwise_reproducible: false） | §1.4/§3.4/§3.5（K 不跨核、禁 enAtomic、固定序 L0C 累加）/§4.1/§8 | 一致 ✓ |
| spec 输入名 `input_`（aclnn 参数 `input` 别名） | §1.1/§2.1（"input（spec 键名 input_）"显式注明） | 一致 ✓ |

**结论**：dtype 矩阵 / shape / invariant / boundary case / tolerance 与 spec.yaml 字段值一一对应，「spec.yaml 一致性映射」章节齐备——**DESIGN-SPEC-1 通过**（U 物化舍入按裁定事项 1 处理）。

---

**问题清单**:

| 条款 ID | 严重度 | 证据(DESIGN位置) | 文档依据 | 修复建议 |
|---------|--------|------------------|----------|----------|
| DESIGN-ALGO-2 | MED | §5.4 措施 2："spec 15 条 boundary_conditions（**含 5 条参数校验报错**、BT=0/BT=1/V=128/BT=13/BT=8192）"——括号枚举仅 10 项，且"5 条参数校验报错"与 §1.4"报错类 10 条"自相矛盾 | spec.yaml `boundary_conditions`：raises_error 共 **10** 条（5×shape_mismatch + 3×null_input + 1×attribute + 1×dtype）；DESIGN §1.4 计数正确 | 将 §5.4"5 条参数校验报错"更正为"10 条"，补齐 null_input×3/labelSmoothing≠0/dtype 三类枚举；不改变 15 条总数与逐条落 ST 结论 |
| DESIGN-REQ-1 | MED | PLAN.md 迭代三 wave1.b 与「迭代三全覆盖目标」表两处写"**boundary 14 条**" | spec.yaml `boundary_conditions` = **15** 条；DESIGN §1.4/§5.4/§6 均为 15 条；PLAN 开篇声明"与 spec.yaml 字段保持一致" | PLAN 计数统一改为 15 条；若维持"14+大 BT 精度专项"的重分箱口径，须显式注明分箱说明，消除与 spec 计数的表面矛盾 |
| DESIGN-SPEC-1 | MED | §3.5 数值语义合规点 3：U 物化单元素相对误差写"~2^-11 量级（**BF16**）/~2^-11（FP16 尾数 10bit）" | BF16 尾数 7 bit（含隐含位 8 bit）→ 单位舍入误差 **~2^-8**（≈3.9e-3），非 2^-11；FP16（尾数 10 bit）~2^-11 正确。容差结论不受影响：2^-8 < bf16 rtol/atol 2^-6（1.56e-2），且 matched_ratio 0.99/max_abs 1.0 提供进一步裕量 | 更正 BF16 误差量级为 ~2^-8（尾数 7bit）；按 DESIGN 自身建议，后续 spec 视窗期在 `numerical_stability` 注释补充"U 物化 cast 属 GEMM 输入精度转换设计决策口径"（见裁定事项 1），消除与 AP-007 字面口径的歧义 |
| DESIGN-REQ-1 | MED | §3.4 末段：非连续 Tensor 按"GM 输入为连续 ND 布局"实现、"非连续规整由共享 op_api 层承接"列为**待确认项**；§6 tests/st 行与 PLAN ST 规划中**无非连续输入用例** | REQUIREMENTS §4.3.2：全部 tensor 参数支持非连续 Tensor（√）为对外契约；若基线实际在 kernel 侧（而非 op_api 侧）处理 stride，A5 新 kernel 的连续性假设需返工 | 迭代一/迭代三补 1 条非连续输入 ST 用例（如 slice/transpose 出的 input_、softmaxOptional），或在 POC/共享层行为确认后关闭该待确认项并留痕 |
| DESIGN-REQ-1 | MED | §2.3 步骤 3 与 §2.4 伪代码两处写第二段接口名 `aclnnFusedLinearCrossEntropyLossGradRun` | 基线 aclnn 文档（DESIGN 同句自认的"唯一权威"）L125/L338：第二段为 `aclnnFusedLinearCrossEntropyLossGrad`（**无 Run 后缀**）；REQUIREMENTS §5.1 同 | DESIGN 两处接口名统一为基线名 `aclnnFusedLinearCrossEntropyLossGrad`；op_api 零改动使实际交付不受影响，属转写笔误 |
| DESIGN-ROUTE-1 | LOW | §2.1/§2.2/§3.4/§5.4 措施 8：D-1/D-2/D-3 仍标"待 CP 评审确认/待确认" | 主 Agent 已确认决策（D-1=3 行运行期 soc 分发桩非 #ifdef、D-2=max_tiling_data_size 共享、D-3=def 950 dtype 8 签名同集）；DESIGN 内容与已确认决策完全一致，仅状态措辞滞后 | 下次文档视窗将三处"待确认"更新为"已确认（内容不变）"，避免下游误判决策未冻结 |
| DESIGN-TIL-3 | LOW | §3.4 步骤 5/8：BT=0 时 host 侧仍执行 3 份 `MatmulApiTiling`（SetShape(0,H,V)/(V,H,0)），守卫行为未显式说明 | §3.5 边界短路已覆盖 kernel 消费侧（blockCnt=0，tiling 字段不被消费）；`MatmulApiTiling` 对 m=0/k=0 的行为未证实（P-1 邻接项） | P-1/迭代一明确 BT=0 时 host 侧守卫（跳过 GEMM tiling 或使用占位 tiling），ST BT=0 用例（PLAN 迭代一已含）作验证锚点 |

---

## 审查者自述

- **我得到的提示词**: scene: design-review——对组装后的 DESIGN.md 做条款级、多维度评审并给出通过/失败判定（CP2 前置、不触达用户）；输入为 REQUIREMENTS.md / spec.yaml / DESIGN.md / PLAN.md；已确认决策 D-1/D-2/D-3、Blaze 不可达豁免（impl-inspect N-1）、4 条范式差距已闭合为评审时知悉的背景。
- **我的任务**: 以 spec.yaml（L0 结构化真值源）为主标尺、REQUIREMENTS/PLAN 为交付一致性对象，按 15 条评审维度逐条款核查 DESIGN.md；每处关键 API 调 ascendc-docs-search 独立演练；产出 DESIGN_REVIEW.md（含 DESIGN-SPEC-1 与「spec.yaml 一致性映射」机读字段）。
- **我打算怎么做**: 通读四文档 → 枚举 §3.6/§3.7 全部 API 并逐项本地 CANN 9.1.0 头文件签名实测 + best-practices 条款核对（含配图检查，0 张）→ UB 预算复算 → 需求承接逐项（§4.1~§4.5、§5、§8.3、§9）→ spec 一致性逐字段 → 跨文档（DESIGN/PLAN/spec）事实一致性核对 → 严重度校准（C7）出判定。
- **只评审、不改文件**（C6）：本报告全部修复建议由主 Agent 转发对应场景执行。

## 逐条款评审明细

| 条款 ID | 关键检查点 | 结论 | 要点 |
|---------|------------|------|------|
| DESIGN-ALGO-1 | 数学公式语义一致 | ✅ | §1.3 P/U/双 GEMM 与 spec formula 逐项一致：mask 极性（bit=1⟺越界→update=0 不减 1）、LSB-first、`clamp(idx,0,V−1)`、两模式 P 来源分派、AP-004 禁本地重算 max/sum 均正确承接；U 物化舍入为已申报偏离（裁定事项 1） |
| DESIGN-ALGO-2 | 边界条件显式承接 | ✅ | §3.5 边界短路表覆盖 H=0/BT=0（weightGradOut 全 0 直写）/BT 非 8 倍数（仅读前 BT bit）/NaN 自然传播；15 条 boundary 逐条映射（§1.4）；§5.4 计数笔误记 MED |
| DESIGN-ROUTE-1 | §3.1 技术路径选型与目标架构匹配 | ✅ | 承接 DESIGN_PREP §1.5 路线 C（AscendC::Matmul KFC + MatmulApiTiling×3 + MemBase 兼容 Vector）；Blaze 不可达证据链完整（容器/构建体系无源）；后备路线 B（直调 MMAD）触发条件明确；KFC 路由头文件实测成立 |
| DESIGN-ROUTE-2 | 算子范式匹配、选型理由有据 | ✅ | FusedComposite 单 kernel 三段编排与 spec composition 7/3 primitive 一致；与 paradigm 路由表偏离（matmul/patterns.md Blaze 路由）已显式留痕豁免（见裁定事项 2） |
| DESIGN-TIL-1 | 多核切分均衡 | ✅ | GEMM 仅 M/N 切多核、K 不跨核（确定性）；多核扩展收缩循环；dgrad/wgrad 任务并集连续分块 + 分别核算 usedCoreNum（核间 base 块数差 ≤1）；核心组配比 P-1 定稿 |
| DESIGN-TIL-2 | UB 预算显式列表且 ≤ 可用 UB | ✅ | §3.10 逐项：峰值 97KB / tile 扩满 193KB ≤ 248KB（余量核算正确：2×16×512×4=64KB、2×16×512×2=32KB、行辅助 <1KB；cb=1024 档 128+64KB）；UB/L0C 值经 npu-arch 核实（248KB/256KB）；运行期动态获取禁硬编码 ✓（C4 通过） |
| DESIGN-TIL-3 | TilingKey 与分支一一对应 | ✅ | 8 = mode(2)×inDtype(2)×idxDtype(2)，KEY=mode×4+inDtype×2+idxDtype 与 §3.2 表逐行一致；shape/边界/空 tensor 不入 KEY 的维度论证齐备；收敛选项（8→4，iteration_count 3→2）在 DESIGN/PLAN 双向同步条款一致（非矛盾，已申报条件性收敛） |
| DESIGN-API-1 | API 参数经文档演练确认 | ✅ | 16 项关键 API 全部独立演练（见上表）：DataCopyExtParams 单位（blockLen/srcStride=字节、dstStride=32B 块）、blockCount≤4095、DAV_3510 strided ~29-32 行上限→rb=16 钳制、flagId 保留区 {8,9,10} 选择等正确性关键项全部成立 |
| DESIGN-API-2 | 参数范围/约束 | ✅ | enAtomic=0 语义（=2 为 ATOMIC_ADD）、isTransposeA 免物化转置、SetOrgShape 尾块用法、GetTiling 后覆写 M/N/Ka/Kb 检查清单引用正确 |
| DESIGN-API-3 | 平台支持 | ✅ | 3510 条件编译分支（KFC 路由、DataCopyExtParams int64 stride、SyncAllConfig 变体）均实测存在；UB/L0C/核数经 npu-arch 核实 |
| DESIGN-API-4 | §3.7 验证记录完备、无未验证标已验证 | ✅ | 待验证清单（Cast/GetValue/SetValue/Duplicate/标量变体/Broadcast/NDDMA/CrossCore 族/P-1~P-3/V-3）如实标注且明令"验证闭合前禁按已验证使用"；全部待验证项纳入 POC/迭代计划（PLAN 迭代一 P-1~P-3 与 DESIGN 一致） |
| DESIGN-BRANCH-1 | §3.2 分支覆盖完备；§2.3 不重复 TilingKey | ✅ | 8 模板 × dtype/shape/boundary 全覆盖（含 targetMask bool/uint8 双签名 D-3）；§2.3 运行视图只写模式与数据流、无 TilingKey 复写 |
| DESIGN-REQ-1 | REQUIREMENTS §4 逐条承接 | ✅ | §4.1~§4.5、§5（接口/错误码/模式组合）、§6（无 IR）、§7（不造量化指标）、§8.3（确定性）、§9（代码隔离三类改动边界）全部承接；非连续 Tensor 待确认项 + ST 用例缺口记 MED（问题 #4）；第二段接口名转写笔误记 MED（问题 #5） |
| DESIGN-SPEC-1 | spec 一致性映射 | ✅ | §1.4 章节齐备，dtype 矩阵/shape/invariant/boundary/tolerance 逐字段一致（见上方核对表）；U 物化舍入裁定接受（问题 #3 + 裁定事项 1） |
| DESIGN-PERF-1 | 流水线拆分、DoubleBuffer 有论证 | ✅ | §4.2 三级双缓冲论证：Vector tile in/out 双缓冲（TQue）、省显存 logits 槽 stripe 级双缓冲（生产-消费 flag 握手、stripe 热路径无 SyncAll）、GEMM L1/L0 由 TCubeTiling dbL0* 承载；行向量常驻复用；确定性优先于流水优化的纪律明确 |

## 裁定与豁免复核（供主 Agent 留痕）

1. **U 物化 FP16/BF16 舍入（DESIGN §3.5 合规点 3 提请裁定）——裁定：接受为已申报设计偏离，不构成 spec 一致性违规。** 依据：① 硬件实在论——DAV_3510 Cube MMAD 操作数仅 FP16/BF16（FP32 操作数路径不存在），hi/lo 拆分双 GEMM 被评估为容差体制下不必要且成本翻倍；② REQUIREMENTS §4.5（spec 上游权威）明示"进入 GEMM 的精度转换策略属设计决策，任何策略下输出必须满足容差"——容差为绑定契约，ST 大 BT 用例为强制验收门；③ spec `numerical_stability` 的"输出前仅做一次舍入"约束在 GEMM 输出路径上仍成立（L0C FP32 累加→单次舍入），U cast 属数据 staging 舍入，REQUIREMENTS 已授权；④ 与 A2/3 基线同构硬件口径一致。附带要求：更正 BF16 误差量级数值（问题 #3）；建议后续在 spec `numerical_stability` 注释补充该设计决策口径，消除 AP-007 字面歧义。
2. **impl-inspect N-1（Blaze 路由豁免）——裁定：豁免成立。** matmul/patterns.md 的 A5→Blaze 路由以目标环境存在 Blaze 源码/资产为前提，本算子容器 CANN 9.0.1 与仓构建体系均无源（DESIGN_PREP §1.3 证据链 A-3/A-4/A-5 + DESIGN §3.1 留痕）；最终路线=AscendC::Matmul（KFC）+ MemBase 兼容 Vector，POC P-1 失败时后备路线 B（直调 MMAD）触发条件明确。KFC 路由经本地头文件独立复核成立。
3. **impl-inspect 4 条范式差距闭合——复核通过。** 合轴推导（BC-2：补维→flag→合并→stride=[1,0] + shape/stride 表）、场景判定（BC-3：Step 0 非OneDim / Step 1 UB 内部→标量变体）、决策链（BC-4：4 级优先级逐级套用、基线不触发硬件广播的留痕）、对齐分级（BC-7：多维档 256B REPEAT 主路径 + 尾块 32B 正确性下限的取舍论证）均已在 DESIGN §3.4/§3.5 落地且与 broadcast/patterns.md 条款对应。
4. **TilingKey 收敛选项（8→4 / iteration_count 3→2）**：DESIGN §3.2/§7 与 PLAN 收敛空间说明为同一条件性收敛的双向同步条款，非矛盾；维持基线 8 + iteration_count=3。
5. **D-1/D-2/D-3**：DESIGN 内容与主 Agent 已确认决策一致（3 行运行期分发桩非 #ifdef、arch35 目录布局、共享 max_tiling_data_size≈720B≤2048B 预算、8 签名同集）；仅状态措辞滞后（LOW #6）。

## 结论

15 条评审维度全部通过；UB 预算表齐备且未超限（C4 ✓）；REQUIREMENTS §4 各规格均有承接（C5 ✓）；spec.yaml 一致性映射逐字段一致（DESIGN-SPEC-1 ✓）；API 验证记录完备、无未验证项冒充已验证（✓）；跨文档一致性存在 5 处 MED 级偏差（计数/接口名/误差数值/验证覆盖），均可唯一确定契约取值，不阻断进入下一阶段。建议主 Agent 将问题清单 #1/#2/#5（措辞与计数修正，文档级快修）与 #3/#4（spec 注释补强 + 非连续 ST 用例补项，纳入后续视窗/测试设计）转发对应场景处理，#6/#7 随 POC/文档视窗顺带闭合。
