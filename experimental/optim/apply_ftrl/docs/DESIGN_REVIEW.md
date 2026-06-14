# ApplyFtrl 方案评审报告（1.3R）

**状态**: ✅通过

**条款总数**: 12 | 通过: 9 | 发现问题(HIGH): 0 | 需关注(MED): 3

> 评审对象：`experimental/optim/apply_ftrl/docs/DESIGN.md`（ascend910b / DAV_2201 经典 intrinsic kernel）。
> 真值源：`spec.yaml`（L0 数学契约，9-stage PASS + 1.2.5R ✅）、`REQUIREMENTS.md`、mainline
> `optim/apply_ftrl`（proto / def / arch35 DAG）、工程模板 `experimental/optim/apply_proximal_adagrad`。
> 评审方法：每处关键 API 调 `ascendc-docs-search` 取官方文档逐参数演练（单位/范围/平台/dtype），
> 关键内嵌配图用 Read 工具读取；UB 预算手工核算；REQUIREMENTS §4 + spec-owned 字段逐项核对。
> 本场景只评审、不改 DESIGN.md。状态为 ✅（无 HIGH / 无冲突类失败；3 项 MED 为非阻塞改进项）。

---

## 一、API 演练记录（每处关键 API 经官方文档 + 配图逐参数确认）

> 内部计算 dtype 恒为 fp32（bf16/fp16 入口/出口 Cast），故 dtype 列以 fp32 为准。
> 目标平台 = Atlas A2/A3（= ascend910b 家族，NpuArch DAV_2201）。

| API | 官方文档（asc-devkit/docs/api/context/） | 已读配图 | 关键参数 / 约束演练推导 | 结论 |
|-----|------------------------------------------|----------|--------------------------|------|
| `DataCopyPad` | `DataCopyPad(ISASI).md` | `datacopypad4.png`（VECIN→GM 非对齐写回） | A2 ✓；GM→UB `(LocalTensor,GlobalTensor,DataCopyExtParams,DataCopyPadExtParams<T>)`、UB→GM `(GlobalTensor,LocalTensor,DataCopyExtParams)` 两签名与 §3.6 一致；blockLen 单位=byte；blockCount∈[1,4095]；leftPadding/rightPadding 字节数 ≤32B（§3.8 tail pad [currentNum,alignedNum) 在 1 个 32B block 内，合规）；配图证实非对齐尾块写 GM 时 dummy 被丢弃、按精确 byte 写 → §3.6/§3.8「不踩邻核」成立 | ✓ |
| `Cast` | `Cast.md` | 表4（A2 Cast 组合表，文本） | A2 ✓；`(LocalTensor<T>,LocalTensor<U>,RoundMode,count)`；表4 确认 half→float = CAST_NONE、bfloat16_t→float = CAST_NONE（升精度，§3.6「升 CAST_NONE」正确）、float→half / float→bfloat16_t 支持 CAST_RINT（降精度，§3.6「降 CAST_RINT」正确） | ✓ |
| `Ln` | `Ln.md` | `zh-cn_formulaimage_...438682.png`（dst=ln(src)） | A2 ✓ half/float；`(dst,src,count)` 与 §3.6 一致；配图证实=自然对数 → 幂分解 `exp(-lr_power·ln(a))` 数学成立；`a>0` 奇点由 §3.8 pad accum=1.0 规避 | ✓ |
| `Exp` | `Exp.md`（变体 `Exp-26.md` 已列出） | 公式图 + 文本示例(e^x) | A2 ✓ half/float；`(dst,src,count)` 与 §3.6 一致；自然指数，与 Ln 配对实现 `_pow` | ✓ |
| `Muls`/`Adds` | `Muls.md` / `Adds.md` | — | A2 ✓ float；`(dst,src,scalar,count)`；承载 `*invLr_`/`*negLrPower_`/`*l1`(Muls)、`+twoL2_`/`+1`(Adds)，标量预计算 host-like fp32（§3.5/§4.2）合理 | ✓ |
| `Mul`/`Add`/`Sub` | `Mul.md`/`Add.md`/`Sub.md` | — | A2 ✓ float；`(dst,src0,src1,count)`；承载 accum_new / linear_t 链 | ✓ |
| `Div` | `Div.md` | — | A2 ✓ half/float；`(dst,src0,src1,count)`；var 真值分支 `x_res/quadratic` | ✓ |
| `Abs` | `Abs.md` | — | A2 ✓ float；gate `\|linear_t\|` | ✓ |
| `CompareScalar` | `CompareScalar.md` | 文本（约束节） | A2 ✓ src0=half/float（全 CMPMODE）、dst=uint8_t；`(dst<U>,src0<T>,T src1Scalar,CMPMODE,count)` 与 §3.6 一致。**约束：tensor 前 n 个接口 count 个元素所占空间须 256B 对齐**（见 MED-2） | ⚠ |
| `Select` | `Select.md`（变体 `Select-38.md`=高阶 SelectWithBytesMask，非本设计所用） | 文本（模式说明 + 约束节） | A2 ✓ half/float、模式0/1/2；§3.6/§3.7 用标量 0.0f → **模式1(VSEL_TENSOR_SCALAR)**（arch35 DAG OpSign/OpVarNew 亦用 SELECT_MODE_T_S=1）。**约束：A2 模式1/2 需预留 8K UB 临时空间**（Select.md 约束节，见 MED-1） | ⚠ |
| `Duplicate` | `Duplicate.md` | — | A2 ✓ half/bfloat16_t/float；bf16 标量借道 / pad 备用，与 §3.5 一致 | ✓ |
| `Power`（替代，未选用） | `Power.md` + `GetPowerMaxMinTmpSize.md` | 文本 | A2 ✓ half/float/int32_t、**bf16 不支持**（§1.4/§3.6 正确）；需 sharedTmpBuffer 或框架预留 tmp（§1.4「需 tmp 预留」正确）；故为 UB 预算确定性未选用——理由成立 | ✓ |
| `Sign`（替代，未选用） | `Sign.md`（+ `Sign接口.md`） | — | 高阶 API 需框架 tmp；§3.6 改用 CompareScalar+Select。注：所选 Select 模式1/2 同样隐含 8K 框架 tmp（见 MED-1），故「Sign 需 tmp 而 Select 无 tmp」的非对称理由不准确 | ⚠ |

---

## 二、条款级评审

| 条款 ID | 状态 | 证据 / 结论 |
|---------|------|------------|
| DESIGN-ALGO-1（公式语义） | ✓ | §1.3/§3.7 逐元素公式与 spec `math_semantics.formula`、mainline `apply_ftrl_proto.h` 注释、arch35 `apply_ftrl_dag.h` 完全一致；S1–S9 数据流逐结点对应 DAG（S1=OpAccumNew、S2/S3=OpAcc(New)Power、S4/S5=OpLinearNew、S6=OpAdd2L2、S7=OpSign、S8=OpVarSelectTrue、S9=OpVarNew），已逐一比对验证。`linear_t` 使用更新前 var、var 使用更新后 linear 的时序正确。 |
| DESIGN-ALGO-2（边界条件） | ⚠ MED-3 | 空 Tensor 短路（§3.3 step4，对齐 reference Init/Process 早返回）、0-D/1-D 标量按 1 元素读（§3.5）、dtype 校验→GRAPH_FAILED（§3.3 step2）、幂/除零奇点调用方规避（§5.1，与 TF 一致）均承接。**但 spec boundary「var/accum/linear/grad shape 不一致→shape_mismatch」未在 §3.3/§8 给出明确检测点**（§3.3 仅读 var.shape 求 totalElements + 校验 dtype，未见跨输入 shape 等价校验；§8 infershape 仅 `var_out.shape=var.shape`）。 |
| DESIGN-TIL-1（多核切分） | ✓ | `blockFactor=CeilAlign(CeilDiv(total,coreNum),ubBlockSize)`、`usedCoreNum=CeilDiv(total,blockFactor)`、`SetBlockDim`；coreNum 经 `GetCoreNumAiv()` 运行时取，未写死核数（承接 REQUIREMENTS §8.2）；blockFactor 对齐 ubBlockSize → 相邻核 GM 写回不重叠。结构与 reference tiling 一致。 |
| DESIGN-TIL-2（UB 预算 + TilingKey 覆盖） | ⚠ MED-1/MED-2 | UB 预算表**存在**且 fp32 最紧路径 81B/elem × 2048 = **162KB ≤ 184KB**（余 22KB），bf16/fp16 138KB；host/kernel 常量 static_assert 同步（承接 apply_proximal_adagrad SUG-002）。预算表**未列入 Select 模式1/2 在 A2 的 8K 框架预留**（MED-1；补入后 162+8=170KB 仍 ≤184KB，不超限，故不触发条款级失败）。`ubFactor` 仅按 ubBlockSize(32B) FloorAlign，未按 CompareScalar/Select 的 256B repeat 粒度对齐（MED-2）。 |
| DESIGN-TIL-3（TilingKey 与分支一一对应） | ✓ | `D_T_VAR(3) × PAD_TAIL(2) × HAS_L1(2) = 12` 组合，与 dtype/尾块/L1 分支一一对应、无重叠；机制承接 `apply_proximal_adagrad_tiling_key.h` 的 `ASCENDC_TPL_ARGS_DECL/SEL`，仅把 D_T_VAR 由单 `C_DT_FLOAT` 扩为 `{FLOAT16,BF16,FLOAT}`；禁用 `TILING_KEY_IS`/`BEGIN_TILING_DATA_DEF`（§3.2 标准 struct）。HAS_L1=0 化简 `var=-linear_t/quadratic` 对全元素成立（含 linear_t=0 → -0/quad=0），推导正确。 |
| DESIGN-API-1（搬运/类型转换 API） | ✓ | DataCopyPad / Cast 经文档 + 配图逐参数演练（见上表），签名/平台/dtype/round-mode 全部确认。 |
| DESIGN-API-2（算术 API） | ✓ | Ln/Exp/Mul/Add/Sub/Muls/Adds/Div/Abs 经文档确认 A2 + float 支持 + 签名一致；幂 `Exp(Muls(Ln(a),-lr_power))` 自分解与 canndev `_pow` 同款、与 A2 高阶 Power 默认 INTRINSIC 数值等价，主路线选择有取证支撑。 |
| DESIGN-API-3（比较/选择 API） | ⚠ MED-1/MED-2 | CompareScalar / Select 经文档确认 A2 + float/uint8 支持 + 签名一致；但 Select 模式1/2 的 8K 框架预留（MED-1）与 CompareScalar/Select 的 count 256B 对齐约束（MED-2）未在设计中处理/说明。 |
| DESIGN-BRANCH-1（分支场景覆盖） | ✓ | §3.1 模板划分表 + §2.3 运行视图覆盖 dtype × PAD_TAIL × HAS_L1；空 Tensor / 标量 0-D&1-D / 奇点分支在 §3.3/§3.5/§5.1 均有路径。 |
| DESIGN-REQ-1（需求承接） | ✓ | REQUIREMENTS §4 规格（8 输入 + 1 声明输出、dtype{bf16,fp16,fp32} 严格一致、shape 等价 + scalar 广播、内部 fp32、社区容差、原地更新 ABI、动态 shape flag）在 DESIGN §1.1/§3.x/§8/§9 均有承接位置；无 §4 功能规格缺项（shape_mismatch 检测点弱化已计入 MED-3）。 |
| DESIGN-SPEC-1（spec 一致性） | ✓ | DESIGN **含「§9 spec.yaml 一致性映射」章节**，逐字段承接。最易误用 5 字段复核：`dtype_policy.supported_combinations`（3 行全同 dtype）→ §1.1/§3.1/§3.6 ✓；`outputs[].shape_rule`(=grad.shape) → §3.3/§8 ✓；`numerical_tolerance.per_dtype`(fp16 9.77e-4 / bf16 7.81e-3 / fp32 1.22e-4) → §5.2 直接引用未重定义 ✓；`boundary_conditions`(5) → §3.3/§3.5/§9 ✓；`extreme_inputs`(3) → §5.1/§9 ✓。`outputs` 3 项(var/accum/linear, inplace) vs proto 1 端口 → §3.4 承接为 Out0=var_out / Out1=accum、Out2=linear（**已对 arch35 `apply_ftrl_dag.h` 的 `Placeholder::Out0/Out1/Out2` 逐行核对，完全一致**），非重新解释。无 spec-owned 字段被 REQUIREMENTS 覆盖。 |
| DESIGN-PERF-1（性能论证） | ✓ | IN/OUT 双缓冲(depth2) MTE2/V/MTE3 三级流水；`/lr→*invLr_`、`2*l2` 预计算；HAS_L1=0 静态裁剪 + l1==0 运行时快路；软目标 ≤0.6×基线、≥8 组 (shape,dtype) 上报（承接 REQUIREMENTS §7）。论证充分（IO-bound 算子）。 |

---

## 三、问题清单（均为 MED / 非阻塞；无 HIGH、无冲突类失败）

| 条款 ID | 严重度 | 证据(DESIGN 位置) | 文档依据 | 修复建议 |
|---------|--------|-------------------|----------|----------|
| DESIGN-TIL-2 / DESIGN-API-3 | MED-1 | §3.6「采用 CompareScalar+Select（基础 API，**无隐式 tmp**）」、§3.9 验证表 Select 行、§3.8 UB 预算表（无 Select 预留项） | `Select.md` 约束节：「针对 Atlas A2 …，对于模式1和模式2，使用时需要预留 8K 的 Unified Buffer 空间，作为接口的临时数据存放区」。设计用标量 0.0f → 模式1（arch35 DAG 亦用 SELECT_MODE_T_S=1） | (1) 在 §3.8 UB 预算表显式补入 Select 模式1/2 的 8KB 框架预留（补后 fp32 路径 ≈170KB，仍 ≤184KB，不超限）；(2) 修正 §3.6/§3.9 中「Select 无隐式 tmp」「Sign 需 tmp 而 Select 不需」的非对称表述——所选 Select 同样隐含 8K 框架 tmp，选择 CompareScalar+Select 的真正理由应改述为「与 arch35 DAG OpSign/OpVarNew 真值源同构、tmp 量固定可预算」。 |
| DESIGN-TIL-2 / DESIGN-API-3 / DESIGN-ALGO-2 | MED-2 | §3.3 step6 `ubFactor=min(2048, ubCap, FloorAlign(blockFactor, ubBlockSize))`（仅 32B 对齐）、§3.7 CompareScalar/Select 调用未标注 count 对齐、§3.8 仅述「ceil(blockLen,32B)」 | `CompareScalar.md` 约束：「使用 tensor 前 n 个数据计算接口，设置 count 时，需保证 count 个元素所占空间 256 字节对齐」；Select 每 repeat 处理 256B。reference `apply_proximal_adagrad.h` L320-328 显式把计算 count 取 `alignedNum`（32B）并将 buffer 按 ubFactor 容纳，但当 `ubFactor` 非 256B 整数倍（blockFactor 较小时 FloorAlign(…,8) 可得非 64 倍数）时，full-tile CompareScalar 按 256B repeat 仍可能越读 buffer | 在 §3.3/§3.8 显式规定：sign/gate 路径的计算 count 与 `ubFactor`（即 buffer 容量）按 **256B**（fp32 64 elem / fp16·bf16 128 elem）对齐，或显式说明 buffer 按 256B 向上取整容纳，使 256B-repeat 越读被包含在已分配 buffer 内（mirror reference 的 `alignedNum`+buffer 容纳口径并补齐 256B 粒度）。 |
| DESIGN-ALGO-2 / DESIGN-REQ-1 | MED-3 | §9 boundary 行将 shape_mismatch 映射到「§3.3（dtype 校验）」，但 §3.3 step2 仅校验 dtype、读 var.shape；§8 infershape 仅 `var_out.shape=var.shape` | spec `boundary_conditions` case4（var/accum/linear/grad shape 不一致 → `machine_check: raises_error shape_mismatch`）+ `op.error_codes: [shape_mismatch]`；REQUIREMENTS §5.3「shape 必须完全一致」 | 在 §8 infershape 或 §3.3 tiling 显式增加「var/accum/linear/grad shape 等价校验，不一致返回 GRAPH_FAILED→shape_mismatch」的检测点描述，使 shape_mismatch 错误码可机器判定（与 dtype_not_supported 校验对称）。 |

### 咨询性提示（LOW，开发阶段落实即可，不计入条款失败）

1. §3.7 S7 sign 的 `Select(mask+,1,0)` 为简写：模式1/2 需一个 tensor 操作数来物化 sign∈{-1,0,1}（arch35 DAG 用 `OpZeroTensor`(Duplicate) + 常量 `OpOne`）。开发阶段需明确 Select 模式与 ones/zeros tensor 来源。
2. §1.4/§3.6「A2 高阶 Power 默认 INTRINSIC=exp(y·ln(x))、PowerConfig(DOUBLE_FLOAT_TECH) 仅 950」一句的 INTRINSIC/PowerConfig 细节出自 `Power接口.md`（本次以 `Power.md` 验证了 bf16 不支持 + 需 tmp 两个载重事实，已足以支撑「未选用」决策）；如需在文档断言 INTRINSIC 等价，建议补 `Power接口.md` 出处。
3. bf16 标量借道（§3.5）真值源为 REQUIREMENTS §8.4 + arch35 DAG（bf16 走 `Duplicate` 而非 `CopyIn`），而非 `apply_proximal_adagrad`（其当前 tiling_key 仅 `C_DT_FLOAT`、`LoadScalar` 用 `static_cast<float>`，未实现 bf16）；§3.5 归因正确，无需改动，提示开发勿照搬 reference 的 fp32-only 标量读法。

---

## 四、结论

- **状态 = ✅通过**：DESIGN-SPEC-1 通过（含 §9 一致性映射，最易误用 5 字段逐项核对，三输出原地写回 ABI 经 arch35 DAG 逐行验证）；UB 预算表存在且未超限（C4 不触发）；REQUIREMENTS §4 功能规格无承接缺项（C5 不触发）；无 HIGH、无 spec/REQUIREMENTS-owned 字段冲突（非冲突类）。
- Elementwise 单一 tiling 策略落实到位（未按 reduction/sort 多策略铺开）；幂分解、bf16 借道、TilingKey 模板键、PLAN 迭代一穿刺列表（4 穿刺、单 dtype fp16、规模受控）均合理。
- 3 项 MED 为非阻塞改进项，建议在进入开发前由 1.3 在 DESIGN.md 中补正（UB 预算补 Select 8K + 修正「无隐式 tmp」表述；明确 Compare/Select 的 256B 计算 count / buffer 对齐口径；补 shape_mismatch 检测点），不阻断 CP2 推进。
