# l2_normalize 测试设计文档（TEST.md）

> **文档状态**：测试设计完成，待评审。
> **真值源**：`docs/spec.yaml`（L0 数学契约）。本文件的 dtype 矩阵、边界场景、精度标准均以 spec.yaml 为唯一真值源；`REQUIREMENTS.md` 仅用于调用方式与运行环境等 spec 未覆盖信息。
> **测试对象**：Ascend 950PR / Ascend 950DT（DAV_3510 / arch35 / `ascend950`），GE IR / registry invoke 唯一调用方式，**无 aclnn 接口**（REQUIREMENTS §5，禁止杜撰两段式原型）。

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人 |
| --- | --- | --- | --- |
| v1.0 | 基于 spec.yaml / REQUIREMENTS.md / DESIGN.md / PLAN.md 完成测试设计：测试因子、约束、L0/L1/L2/探测四级用例、精度验收标准、spec 测试映射 | 2026-09-02 | CANNBot（ascendc-ops-tester） |

## 1. 测试范围与对象

| 项目 | 内容 |
| --- | --- |
| 算子 | `l2_normalize`（REG_OP 符号 `L2Normalize`，目录 `ops-nn/norm/l2_normalize`） |
| 数学语义 | `y = x / sqrt(max(sum(x², axis, keepdims), eps))`；`axis=[]` 不归约（`s = x²`）；**eps 位于 sqrt 内部（先 max 后 sqrt）** |
| dtype | 输入输出 float16 / float32 同 dtype（`same_as_first_input`），FP16 走 FP32 中间计算（`accumulator_dtype: float32`） |
| shape | ND、rank 1-8、`y.shape = x.shape`；已知 rank 动态维支持，动态 rank 不承诺 |
| 属性 | `axis`（ListInt，默认 `{}`，负轴按 rank 转正，`[-rank, rank)` 合法）；`eps`（Float，默认 `1e-4f`，**无值域校验**） |
| TilingKey | 6 个：EMPTY(8000) / ELEWISE(1000) / AR_FULLLOAD(7000) / AR_SPLIT_D(7010) / ARA_STRIDED(7020) / MULTI_SEG(7030)，参考编码见 DESIGN §3.2 |
| 平台 | 仅 Ascend950PR/DT；A2/A3 不在测试范围（不新增/不改变其行为） |
| 调用方式 | GE IR 构图（REG_OP）→ registry invoke；TTK kernel 模式（静态）+ GEIR 模式（动态维） |

**不在测试范围**：aclnn 通路（不存在）、torch_npu 单算子、torch.compile 入图、动态 rank、私有格式（NC1HWC0 等）、BF16 及其他 dtype（仅作 L2 负向拒绝验证）。

## 2. spec.yaml 测试映射

本测试设计的全部场景来源与边界如下（spec 字段 → 测试用途映射）：

| spec 字段 | 测试设计用途 | 承接位置 |
| --- | --- | --- |
| `dtype_policy.supported_combinations` | dtype 矩阵与组合用例：float16→float16、float32→float32 全组合；每 TilingKey 分支 × 每 dtype 均有用例；BF16/fp64/int32 作 L2 负向（`dtype_not_supported`） | §5.1/§5.2 dtype 矩阵；§5.3 L2；`03_参数定义.yaml` dtype_with_ranges |
| `outputs[].shape_rule`（`y.shape = x.shape`）/ `broadcast` | 正常 shape（rank 1-8 全覆盖、对齐/非对齐）、已知 rank 动态 shape（GEIR 模式 5 条）、keepdims 分母算子内部广播（多轴归约用例）；输入 Tensor 间广播为 none（单输入，无对外广播用例） | §5.2 功能矩阵（fn_rank*、fn_ax_*、dyn_*）；约束 `C-L2N-001/002`（`05_约束定义.yaml`） |
| `boundary_conditions`（11 条） | 边界用例：bc1-6 正向 golden 比对（逐条对齐 synthesize 值）；bc7/8/9/11 负向错误断言；bc10 空 Tensor 属 `pending_device_probe` → 仅探测用例 | §5.2 spec_bc1-6；§5.3 L2 neg_bc7/8/9/11；§5.4 probe |
| `extreme_inputs`（4 条） | 极端输入用例：全零（equals 0.0）、fp16 上溢 60000.0（先升 FP32 再平方）、subnormal-only、min/max 交替（需 `__input__` 插件的 pattern 用例） | §5.2 spec_xt1-4 |
| `math_semantics.reference_oracle` | golden / oracle 对拍来源：TensorFlow FP64（`cast→fp64` + `tf.math.l2_normalize(axis, epsilon)`），仅限 `locked_golden_domain`；golden 实现为 spec formula 的 FP64 直译（先 max 后 sqrt），**禁止 PyTorch `F.normalize`**（公式为 `max(sqrt(·),eps)`，eps 位置相反） | §6.2 Golden 设计 |
| `numerical_tolerance.per_dtype` | 精度断言：混合容差 `abs(actual-golden) <= atol + rtol*abs(golden)` + 双门槛（matched_ratio ≥ 0.99、max_abs_error ≤ limit）；fp16：rtol=atol=0.001953125、limit 0.1；fp32：rtol=0.0009765625、atol=0.0000152587890625、limit 0.01 | §6.1 精度验收标准（CSV `precision_tolerances`/`absolute_precision` 列已按 dtype 填充） |
| `determinism` | 确定性 / 重复执行用例：3 条 determinism 用例（同 input/attr/shape/tiling 重复执行 ≥ 2 次，bitwise 一致，`bitwise_reproducible: true`） | §5.2 det_* 用例 |
| `math_semantics.pending_device_probes`（8 项） | 探测用例治理：空 Tensor、x 含 NaN/±Inf、eps NaN/±Inf、零分母 —— 只设计探测用例（is_enabled=0，无 golden、无正/负向断言），结论经 `completion_gate`（设备实测 → 需求复审 → 回写 REQUIREMENTS/spec）后才可增加断言 | §5.4 探测用例；§7 探测协议 |

**锁定 Golden 域**（spec `math_semantics.applicability.locked_golden_domain`，所有正向 golden 用例均已在域内，已脚本化校验）：

- 输入值有限（随机值域不含 inf/nan，上界 1000 保证 FP32 中间量有限）；
- `eps` 有限；`eps <= 0` 的用例（bc5/bc6）配非零平方和数据域（`[0.1, 1.0]`）保证 `max(sum, eps) > 0`；
- rank 1-8 且所有维长 > 0（空 Tensor 仅探测）。

**域外红线**：`automatic_golden_generation: forbidden` —— TensorFlow/NumPy 在域外输入上的结果不得充当设备 Golden；本设计所有含 NaN/±Inf/零分母/空 Tensor 的用例均落入探测集，不带任何结果断言。

## 3. 测试策略与用例分级

| 级别 | 定义 | 用例数 | 内容 |
| --- | --- | --- | --- |
| L0 门槛 | 核心功能直通 | 30（脚本基线 15 + 规格 15） | 6 TilingKey 分支直通矩阵（EMPTY 除外）× dtype、默认属性路径、canndev ST 基线形态、PLAN 迭代一主线/穿刺 shape |
| L1 功能 | 参数组合 + 边界 + 极值 + DFX | 576（脚本基线 500 + 规格 76） | spec boundary bc1-6、extreme xt1-4、rank 1-8 / axis 模式 / eps 档位 / 对齐变体 / 分支变体（含 ARA 分载、阈值邻域）、GEIR 动态 shape、确定性复跑 |
| L2 异常 | 负向错误断言 | 14 | axis 正/负越界（含边界值 `axis=rank`、`axis=-(rank+1)`、多轴含越界）、rank=0、rank=9、dtype 不支持（bfloat16/float64/int32） |
| 探测 | pending_device_probe | 9（spec 8 项 + 1 混合 NaN 补充） | 空 Tensor、x 含 NaN（全 NaN + 混合 NaN）/±Inf、eps NaN/±Inf、零分母 —— is_enabled=0，仅记录实测行为 |

分级依据 `ascendc-st-design` 用例级别标准（L0 ≤ 200、L1 500~700、L2 ≤ 20）。空 tensor 用例未按脚本默认自动派生（`--skip-empty`）：本算子空 Tensor 属 `pending_device_probe`，自动 golden 被 spec 禁止，改由探测集显式构造。

blackbox_case_targets:

- L0: 30
- L1: 576
- L2: 14

> 注：探测用例（probe，9 条）位于 `probe_cases/`，不进黑盒分级口径（is_enabled=0、无 golden 断言），不计入上述 target。

## 4. 测试因子与约束设计

设计中间产物位于 `tests/st/design/`（ascendc-st-design 流水线）：

| 文件 | 内容 | 说明 |
| --- | --- | --- |
| `03_参数定义.yaml` | x（aclTensor，ND，rank 1-8，fp16/fp32，有限值域）、y（output）、axis（aclIntArray，length [[1,1]]，值域 {-1,0}）、eps（float，正值域） | 无 aclnn：`aclnn_name` 仅作命名锚点（REG_OP 符号）；随机值域按锁定 Golden 域收敛（无 inf/nan；axis 随机长度收敛为 1 避免带放回采样产生重复轴——spec notes 明确重复轴不进测试契约） |
| `04_测试因子.yaml` | 17 因子（脚本提取） | exist/format/dimensions/dtype/value_range/length |
| `05_约束定义.yaml` | 隐式约束 7 条 + 算子特定 2 条 | `C-L2N-001: y.shape = x.shape`、`C-L2N-002: y.dtype = x.dtype`（spec outputs 规则）；axis 的 `[-rank, rank)` 相对约束不进通用求解器（随机值域已收敛合法），多轴/越界由规格用例构造 |
| `06_求解配置.yaml` | 拓扑分层（11 锚点 → 3 层推导） | 脚本生成 |
| `07_因子值.csv` | 1488 行满足约束的因子值（元素总数 ≤ 2^24 可执行规模过滤后） | 脚本求解（seed=42），校验 y.shape==x.shape / y.dtype==x.dtype / 无重复轴 全部通过 |
| `07a/07b` | 脚本基线 L0/L1 用例（15/500 条） | 因子值覆盖 100%（53/53）；两两组合覆盖 99.07%（214/216）+ 补齐至 500 |
| `08_规格用例补充.py` | 规格用例构造 + 装配脚本（本设计的可执行载体） | 生成规格用例、填充精度容差、分支路由推断（复刻 DESIGN §3.4 判定表，典型 UB 口径）、合并写出最终 CSV 与 arch35 汇总件 |

## 5. 用例设计

### 5.1 L0 门槛用例（30 条）

单因子覆盖 100% + TilingKey 分支直通矩阵（文件 `testcases/l2_normalize_l0_test_cases.csv`）：

| 类别 | 用例（代表） | 分支 | dtype |
| --- | --- | --- | --- |
| 默认属性路径 | `tk_elewise_default_4096`（axis/eps 双省略 → `{}`/`1e-4`） | ELEWISE | fp16 |
| 空 axis 显式 | `tk_elewise_empty_2x3`（axis=[]，spec bc1 形态）、`tk_elewise_4096_fp32` | ELEWISE | fp16/fp32 |
| AR 全载主线 | `tk_ar_full_128x768`（PLAN 迭代一主线 [128,768]×[-1]）、`tk_ar_full_2048x256`、`tk_ar_full_16x16_neg1` | AR_FULLLOAD | fp16/fp32 |
| AR 分载 | `tk_ar_split_8x65536`（PLAN 穿刺2 [8,65536]） | AR_SPLIT_D | fp16/fp32 |
| ARA 跨步 | `tk_ara_4x64x128`（PLAN 穿刺3 [4,64,128]×[1]） | ARA_STRIDED（全载形态） | fp16/fp32 |
| 多段归约 | `tk_mseg_2x3x4_ax02`（PLAN 穿刺4 / spec bc4 [2,3,4]×[0,2]） | MULTI_SEG | fp16/fp32 |
| canndev 基线 | `tk_canndev_1x16x32_ax01`、`tk_canndev_16x16_ax1`（canndev ST 同形态回归对标） | AR/合并单段 | fp32 |
| 脚本基线 | `l2_normalize_L0_001~015`（dtype×rank×默认路径单因子覆盖） | 自动路由 | fp16/fp32 |

**迭代一验收子集**（PLAN 迭代一 `st: float16 L0 核心用例通过`）：L0 中全部 float16 用例共 20 条（脚本基线 fp16 13 条 + 规格分支直通 fp16 7 条——ELEWISE 默认属性/显式空 axis、AR_FULLLOAD 主线 [128,768]×[-1] 与 [16,16]×[-1]、AR_SPLIT_D [8,65536]、ARA [4,64,128]、MULTI_SEG [2,3,4]×[0,2]）；迭代二扩展到全量（含 fp32 双 binary 与 L1/L2/probe）。

### 5.2 L1 功能用例（576 条）

文件 `testcases/l2_normalize_l1_test_cases.csv`。

**(a) spec boundary 正向（bc1-6，逐条对齐 synthesize，双 dtype 12 条）**

| spec case | synthesize | 用例 | 校验点 |
| --- | --- | --- | --- |
| bc1 空 axis 逐元素 | `[2,3]`, `axis=[]`, `eps=1e-4` | `spec_bc1_axis_empty_2x3_{fp16,fp32}` | `s=x²` 路径；shape 不变无对外广播；**不得**隐式替换为全轴归约/默认轴 1 |
| bc2 归约轴长度 1 | `[2,1,3]`, `axis=[1]` | `spec_bc2_reduce_len1_2x1x3_*` | size=1 R 维保留（DESIGN §3.4 消歧）→ ARA rChunk=1；单元素归约 ≡ 恒等 |
| bc3 单负轴转正 | `[2,3,4]`, `axis=[-1]` | `spec_bc3_neg_axis_2x3x4_*` | 负轴按 rank 转正 |
| bc4 多轴 keepdims 内部广播 | `[2,3,4]`, `axis=[0,2]` | `spec_bc4_multi_ax_2x3x4_*` | R,A,R 双段；分母 keepdims → x.shape 内部广播 |
| bc5 eps=0 非零和 | `[2,3]`, `axis=[1]`, `eps=0.0` | `spec_bc5_eps0_2x3_*` | 不施加 eps>0 校验；数据域 [0.1,1.0] 保证锁定域（分母>0） |
| bc6 eps<0 非零和 | `[2,3]`, `axis=[1]`, `eps=-1.0` | `spec_bc6_epsneg_2x3_*` | 不施加值域校验 |

**(b) spec extreme（xt1-4，6 条）**

| spec case | pattern | 用例 | 校验点 |
| --- | --- | --- | --- |
| xt1 全零输入 | `all_zero`（值域 [0,0]）+ eps=1e-4 | `spec_xt1_allzero_2x8_{fp16,fp32}` | 分母=sqrt(1e-4)=0.01，输出全零（`machine_check: equals 0.0`；测试工程阶段须将 equals 断言显式化：golden 对拍之外，输出张量逐元素 == 0.0 独立校验） |
| xt2 fp16 上溢边界 | `all_same(60000.0)`（值域 [60000,60000]），fp16 | `spec_xt2_fp16_overflow_60000` | 60000²=3.6e9 超 FP16 上限 → 必须先升 FP32 再平方（`fp16_upcast_to_fp32`）；若在 UB 物化 FP16 平方必然溢出 |
| xt3 subnormal-only | fp16 值域 [1e-7,1e-6] / fp32 值域 [1e-40,1e-39] | `spec_xt3_subnormal_2x8_{fp16,fp32}` | 亚正常值按精确公式与 FP64 oracle 比对（锁定域内） |
| xt4 min/max 交替 | `min_max_alternate`（±65504 交替），fp16 | `spec_xt4_minmax_alt_2x8_fp16` | **严格交替需 `__input__` 插件**（pattern 标记于 remark）；fallback 值域 [-65504,65504] 覆盖极值端点；验证 FP32 中间计算 |

**(c) 功能矩阵（fn_*，约 50 条）**

- **rank 1-8 全覆盖**：`[7]`、`[1000000]`（1D 全归约退化单行）、`[100,33]`（非对齐）、`[32,2,4,16]`、`[1,24,1,256]`（全轴退化）、`[2,3,4,5,6]`（5D 多段，PadDimOne≥5 维路径）、`[2,1,3,1,4,1]`（size-1 A 维）、`[2]*7`、`[2]*8`（rank 8 × 尾轴/负边界 `-8`/4 段 `[1,3,5,7]`）；
- **axis 模式**：首轴 `[0]`、末轴正边界 `rank-1`、负边界 `-rank`、中间负轴、连续多轴（合并单段 R）、全轴（2D/3D）、乱序轴集合 `[2,0]`、多负轴 `[-1,-3]`；
- **eps 档位**：1e-6 / 1e-3 / 1.0 / 100.0 / 省略（默认 1e-4）；
- **对齐变体**：R 非 2VL 对齐（33/100）、非 32B 对齐行、尾块（48×100，grad 同款形态）；
- **AR_FULLLOAD**：R ∈ {256, 768, 1024, 4096, 8192}、单行 `[1,1024]`、阈值邻域 R=16384（fp16 典型 FULLLOAD / fp32 典型 SPLIT_D，运行时 UB 依赖，remark 留痕）；
- **AR_SPLIT_D**：R ∈ {32768, 65536}（双 dtype）、负轴长 R；
- **ARA_STRIDED**：全载（`[4,64,128]`、`[100,33]×[0]`）与分载（`[4,4096,128]×[1]`、`[65536,8]×[0]` 列归约 A1=1）双形态、负中轴；
- **MULTI_SEG**：`[2,3,4,5]×[1,3]`（2 段）、`[2,3,4,5,6]×[0,2,4]`（3 段 5D）、`[2]*8×[1,3,5,7]`（4 段 8D）；
- **ELEWISE**：`[1]`（最小）、3D/8D 展平、`[1000000]`（多 tile 流水）。

**(d) GEIR 动态 shape（dyn_*，5 条，is_enabled=0）**

已知 rank 动态维（canndev 动态 ST 证据同形态）：`(-1,2,4,16)`/typical `(32,2,4,16)`/range `[(1,200)]`×`[0,1]`、`(-1,2)` fp16 全归约、`(-1,300)` 列归约、`(1,16,-1)`、`(1,24,1,-1)` 全归约。kernel 静态模式默认禁用，GEIR 动态模式启用（`output_shape_unknown_indexes` 标记 -1 维位置，typical/shape_range 见 remark）；验证一进一出推导（shape/shape range/dtype 传播）与动态维下 tiling 正确性。

**(e) 确定性（det_*，3 条）**

`[256,1000]×[1]`（FULLLOAD）、`[2,3,4,5]×[1,3]`（MULTI_SEG）、`[4,16384]×[1]`（阈值邻域）：同 input/attr/shape/tiling 重复执行 ≥ 2 次，输出 bitwise 一致（spec `determinism.bitwise_reproducible: true`；不同合法 tiling 间不要求 bitwise 一致，但均须过精度门槛）。

**(f) 脚本基线（500 条）**：dtype × rank × 值域 × axis{-1,0} × eps 档 × 默认属性路径的两两组合覆盖（99.07%）+ 补齐，全部位于锁定 Golden 域（已校验）。

### 5.3 L2 异常用例（14 条）

文件 `testcases/l2_normalize_l2_test_cases.csv`。断言语义：**调用级失败**（Host 校验返回失败），错误码按 spec `error_codes` 公开契约（`public_operator_contract`）：

| 用例 | 构造 | 期望错误码 | spec 来源 |
| --- | --- | --- | --- |
| `neg_bc7_axis_oob_pos_2x3_{fp16,fp32}` | `[2,3]`, `axis=[2]` | `attribute_value_out_of_range` | boundary_conditions[7] |
| `neg_bc8_axis_oob_neg_2x3_{fp16,fp32}` | `[2,3]`, `axis=[-3]` | `attribute_value_out_of_range` | boundary_conditions[8] |
| `neg_bc9_rank0_scalar_{fp16,fp32}` | `shape=[]`（0D） | `shape_mismatch` | boundary_conditions[9] |
| `neg_bc11_rank9_{fp16,fp32}` | `[1]*9` | `shape_mismatch` | boundary_conditions[11] |
| `neg_axis_oob_multi_2x3x4` | `axis=[0,3]`（多轴含越界） | `attribute_value_out_of_range` | 越界语义扩展 |
| `neg_axis_eq_rank_2x3x4` | `axis=[3]`（= rank，第一个非法正轴） | `attribute_value_out_of_range` | 边界值 |
| `neg_axis_neg_rankm1_2x3x4` | `axis=[-4]`（= -(rank+1)，第一个非法负轴） | `attribute_value_out_of_range` | 边界值 |
| `neg_dtype_{bf16,fp64,int32}_16x16` | 不支持 dtype | `dtype_not_supported` | dtype_policy |

说明：`null_input` 无法以 CSV 表达（null Tensor 需构造空描述符），由 op_host UT 覆盖（DESIGN §6 `tests/ut/`），本表不含。L2 用例在 kernel 模式汇总 CSV 中默认 `is_enabled=0`（kernel 模式不支持错误断言），在错误断言运行模式下启用。

### 5.4 探测用例（9 条，pending_device_probe）

文件 `probe_cases/l2_normalize_probe_test_cases.csv`（`is_enabled=0`，无 golden、无正/负向断言）。**治理红线**（spec `pending_device_probes.governance`）：`normative_result: unset`、`automatic_golden_generation: forbidden`；仅在 Ascend950PR/DT 实测并经需求复审（`completion_gate`：结论写回 REQUIREMENTS 并复审 spec）后才能增加设备结果断言。

| 探查项 | 用例 | stimulus | 探测目标 |
| --- | --- | --- | --- |
| empty_tensor | `probe_empty_tensor_0x4` | `[0,4]`, `axis=[1]`, `eps=1e-4`（fp16；建议 fp32 复测） | 编译/调用是否接受；若接受，y.shape 与返回状态。baseline 910B 静态编译失败（ZeroDivisionError）为非规范证据，不适用目标芯片。EMPTY 分支仅为不越界保护，不承诺语义 |
| input_nan | `probe_input_nan_4x64` | 全 NaN 输入（值域 nan） | NaN 分类及传播范围 |
| input_nan（补充） | `probe_input_nan_mixed_4x64` | 混合 NaN（需 `__input__` 插件注入） | 逐 lane 传播细节 |
| input_pos_inf | `probe_input_pos_inf_4x64` | 全 +Inf 输入 | +Inf 经 square/max/sqrt/div 的分类与传播 |
| input_neg_inf | `probe_input_neg_inf_4x64` | 全 -Inf 输入 | -Inf 经计算链的分类与传播 |
| eps_nan | `probe_eps_nan_4x64` | `eps=NaN` | 设备 max 指令的 NaN 选择/传播及输出分类 |
| eps_pos_inf | `probe_eps_pos_inf_4x64` | `eps=+Inf` | max/sqrt/div 分类及输出 |
| eps_neg_inf | `probe_eps_neg_inf_4x64` | `eps=-Inf` | max/sqrt/div 分类及输出 |
| eps_nonpositive_zero_denominator | `probe_zero_denominator_4x64` | x 全零 + `eps=0` | 零分母路径 NaN/Inf 分类、传播及返回状态 |

## 6. 精度验收标准

### 6.1 混合容差与双门槛（spec `numerical_tolerance.per_dtype`，真值源）

逐元素判定公式：

```
|actual - golden| <= atol + rtol * |golden|
```

同时满足 `matched_ratio >= 0.99` 且 `max_abs_error <= max_abs_error_limit` 才通过（双门槛）：

| 输出 dtype | rtol | atol | required matched_ratio | max_abs_error_limit |
| --- | ---: | ---: | ---: | ---: |
| FLOAT16 | 2^-9 = 0.001953125 | 2^-9 = 0.001953125 | 0.99 | max(10^-1, 32×2^-10) = 0.1 |
| FLOAT32 | 2^-10 = 0.0009765625 | 2^-16 = 0.0000152587890625 | 0.99 | max(10^-2, 32×2^-23) = 0.01 |

CSV 落位：`precision_tolerances` = `((rtol, atol),)`（按输出 dtype 填充）、`absolute_precision` = max_abs_error_limit；`matched_ratio=0.99` 为运行期判据（TTK 运行配置），无 CSV 列。标准来源：REQUIREMENTS §4.8（源自 `ops-precision-standard/float_compute.md`）。

### 6.2 Golden 设计（FP64 canndev 公式）

**Golden 必须用 FP64 canndev 公式（先 max 后 sqrt），禁止 PyTorch `F.normalize`**（其公式为 `x/max(sqrt(Σx²),eps)`，eps 位于 sqrt 外部，语义不同）：

```python
# golden(x, axis, eps) —— spec math_semantics.formula 的 FP64 直译
def golden(x, axis, eps):                    # x: np.ndarray (float16/float32)
    xf = x.astype(np.float64)                # FP64 计算，不复刻被测 Kernel 低精度误差
    axes = tuple(axis)                       # 空列表不归约（禁止替换为全轴/默认轴）
    sq = xf * xf                             # 平方
    s  = np.sum(sq, axis=axes, keepdims=True) if len(axes) > 0 else sq
    den = np.sqrt(np.maximum(s, eps))        # ★ 先 max 后 sqrt（eps 在 sqrt 内部，红线）
    y  = (xf / den).astype(x.dtype)          # 输出转回输入 dtype
    return y
```

要点：

1. **负轴先按 rank 转正；多轴按集合归约并 keepdims=true；空 axis 不归约**；
2. **顺序红线**：`Maxs(square_sum, eps) → Sqrt`，与同族 `l2_normalize_grad` 的 `Sqrt → Maxs` 相反，严禁照抄 grad 顺序（DESIGN §3.1/§8）；
3. **oracle 交叉验证**：spec `reference_oracle` 为 TensorFlow FP64 组合（`tensorflow.cast(x, float64)` → `tf.math.l2_normalize(axis=${axis}, epsilon=${eps})`，公式与 canndev 一致），适用于 float16/float32 且仅限锁定 Golden 域；golden 插件（测试工程阶段落位 `tests/assets/golden.py`，对齐 grad 先例形态）实现上可用 numpy/torch 拼接直译上式，语义必须与 oracle 等价；
4. **域外禁止**：NaN/Inf/零分母/空 Tensor 输入上 TensorFlow/NumPy 的结果不得充当设备 Golden（探测集无 golden）；
5. NaN/Inf 类用例在 probe 结论回写后，按 REQUIREMENTS §4.8 增加**分类和传播行为**校验（非混合容差比对）。

## 7. 探测协议（pending_device_probe 治理）

1. **触发**：设备探测战役（Ascend950PR/DT 实机），手动启用 `probe_test_cases.csv`（is_enabled 0→1）；
2. **记录**：每项记录实测分类/传播/返回状态（golden 断言不挂；runner 仅记录 observed behavior）；
3. **回写**：结论按 spec `completion_gate` 写回 REQUIREMENTS 并复审 spec（`pending_device_probes.cases[].result_to_probe` 逐项闭环）；
4. **扩展**：复审通过后，为相应场景补增正/负向断言用例并更新本文件与用例 CSV；
5. **约束**：当前设备健康状态 Alarm（REQUIREMENTS §2.2），上板探测前须先处理（`issues/issue_20260902_npu-health-alarm_01.md`）。

## 8. TilingKey 分支覆盖

按 DESIGN §3.2 六模板与 §3.4 判定表（典型 UB 口径推断，实际路由由 Host 运行时判定；remark 逐条留痕）。L0+L1 全量 606 条分支 × dtype 分布：

| 分支（参考编码） | fp16 | fp32 | 合计 | 覆盖来源 |
| --- | ---: | ---: | ---: | --- |
| ELEWISE（1000） | 123 | 156 | 279 | 空 axis/默认属性（脚本基线大量覆盖 + 显式 [] 用例） |
| AR_FULLLOAD（7000） | 98 | 72 | 170 | R ∈ {33,256,768,1024,4096,8192,16384(fp16)}、单行、非对齐 |
| AR_SPLIT_D（7010） | 8 | 19 | 27 | R ∈ {16384(fp32),32768,65536}、1D 全归约退化 |
| ARA_STRIDED（7020） | 48 | 70 | 118 | 全载 93 / 分载 25（`[4,4096,128]`、`[65536,8]` 列归约、1D 大 N）；含 R=1（bc2） |
| MULTI_SEG（7030） | 8 | 4 | 12 | 2/3/4 段、5D/8D、非连续轴（脚本基线无法生成，全部来自规格用例） |
| EMPTY（8000） | — | — | — | 探测集 `probe_empty_tensor_0x4`（pending_device_probe，无断言） |

dtype 组合覆盖：float16→float16 与 float32→float32 在每一分支均有用例（`dtype_policy.supported_combinations` 全覆盖）。

## 9. 执行方式与运行配置

| 执行模式 | 输入文件 | 用例 | 说明 |
| --- | --- | --- | --- |
| TTK kernel 模式（静态） | `tests/st/arch35/ttk_kernel_l2_normalize_st.csv`（629 行，启用 601） | L0+L1 启用行 | 仓内 arch35 执行 CSV（grad 同款 26 列格式），L2/探测/dyn 行默认禁用；runner 配置 `matched_ratio=0.99` |
| GEIR 动态模式 | `testcases/l2_normalize_l1_test_cases.csv` 中 dyn_* 5 条 | 动态维用例 | typical_shape/shape_range 见 remark；验证一进一出推导与动态 tiling |
| 错误断言模式 | `testcases/l2_normalize_l2_test_cases.csv` | L2 14 条 | 断言调用失败 + 错误码（`attribute_value_out_of_range`/`shape_mismatch`/`dtype_not_supported`） |
| 探测战役 | `probe_cases/l2_normalize_probe_test_cases.csv` | probe 9 条 | 手动启用；仅记录行为，无断言（§7 协议） |

黑盒用例主交付件为 `testcases/` 下 L0/L1/L2/probe 四组 CSV（ascendc-st-design 默认目标，格式为技能 TTK CSV + `is_enabled`/`remark` 扩展列）；`arch35/ttk_kernel_l2_normalize_st.csv` 为其向仓内执行格式的汇总投影（DESIGN §6 交付件）。

**输入注入插件**（测试工程阶段实现）：`spec_xt4_minmax_alt`（严格 ±65504 交替）与 `probe_input_nan_mixed`（混合 NaN）需 `__input__` 插件；fallback 值域已使两用例可执行（极值端点覆盖 / 全有限值）。

## 10. 验收标准（DoD）

| # | 验收项 | 判据 |
| --- | --- | --- |
| 1 | L0 门槛 | 30 条全部通过（含 6 TilingKey 分支直通 + 默认属性路径） |
| 2 | L1 功能 | 571 条启用用例（576 - 5 dyn）全部通过：混合容差 + 双门槛 + matched_ratio ≥ 0.99 |
| 3 | L2 异常 | 14 条全部按预期错误码拒绝（调用级失败） |
| 4 | GEIR 动态 | 5 条动态维用例通过（GEIR 模式），shape/shape range/dtype 一进一出传播正确 |
| 5 | 确定性 | 3 条 determinism 用例重复执行 bitwise 一致 |
| 6 | 分支覆盖 | 6 TilingKey 全部被启用用例覆盖（EMPTY 经探测战役覆盖） |
| 7 | 探测闭环 | 8 项 pending_device_probe 实测完成并按 completion_gate 回写（独立于 ST 通过判定，不阻塞 1-6） |
| 8 | 精度标准 | 全部按 §6.1/§6.2 执行（spec per_dtype 真值源；FP64 canndev 公式 golden） |

性能：REQUIREMENTS §7 未给出硬指标，本设计不含性能验收承诺；功能验收后按 DESIGN §4.3 覆盖矩阵（单轴/多轴 × 连续/非连续 × 短轴/长轴 × FP16/FP32）采集基线，另行立项。

## 11. 交付物清单

```
tests/st/
├── design/                                # 测试设计中间产物（ascendc-st-design 流水线）
│   ├── 03_参数定义.yaml                    # 参数定义（GE IR 契约；随机值域按锁定域收敛）
│   ├── 04_测试因子.yaml                    # 17 因子（脚本提取）
│   ├── 05_约束定义.yaml                    # 隐式约束 7 + 算子特定 2（y.shape/y.dtype 等值）
│   ├── 06_求解配置.yaml                    # 拓扑求解配置（脚本生成）
│   ├── 07_因子值.csv                       # 1488 行因子值（约束校验通过 + 可执行规模过滤）
│   ├── 07a_脚本基线_L0.csv / 07b_脚本基线_L1.csv          # 脚本基线用例（15/500）
│   ├── 07c/07d_脚本基线覆盖报告            # 基线覆盖报告（因子 100% / 组合 99.07%）
│   └── 08_规格用例补充.py                  # 规格用例构造与装配脚本（可重复执行）
├── testcases/                             # 黑盒用例主交付件（分级 CSV + 覆盖报告）
│   ├── l2_normalize_l0_test_cases.csv      # 30 条（门槛）
│   ├── l2_normalize_l0_coverage_report.yaml
│   ├── l2_normalize_l1_test_cases.csv      # 576 条（功能）
│   ├── l2_normalize_l1_coverage_report.yaml
│   ├── l2_normalize_l2_test_cases.csv      # 14 条（异常）
│   └── l2_normalize_l2_coverage_report.yaml
├── probe_cases/                           # 探测用例（不进黑盒分级口径；is_enabled=0）
│   ├── l2_normalize_probe_test_cases.csv   # 9 条（探测，is_enabled=0）
│   └── l2_normalize_probe_coverage_report.yaml
└── arch35/
    └── ttk_kernel_l2_normalize_st.csv      # 仓内执行格式汇总（629 行，grad 同款 26 列）
```

## 12. 追溯矩阵（spec → 用例）

| spec 条目 | 用例（testcase_name 前缀 `l2_normalize_`） |
| --- | --- |
| boundary_conditions[1] 空 axis | L1_spec_bc1_axis_empty_2x3_{fp16,fp32} |
| boundary_conditions[2] 归约轴长度 1 | L1_spec_bc2_reduce_len1_2x1x3_{fp16,fp32} |
| boundary_conditions[3] 单负轴 | L1_spec_bc3_neg_axis_2x3x4_{fp16,fp32} |
| boundary_conditions[4] 多轴 keepdims 广播 | L1_spec_bc4_multi_ax_2x3x4_{fp16,fp32}；L0_tk_mseg_2x3x4_ax02{,_fp32} |
| boundary_conditions[5] eps=0 非零和 | L1_spec_bc5_eps0_2x3_{fp16,fp32} |
| boundary_conditions[6] eps<0 非零和 | L1_spec_bc6_epsneg_2x3_{fp16,fp32} |
| boundary_conditions[7] axis 正越界 | L2_neg_bc7_axis_oob_pos_2x3_{fp16,fp32} |
| boundary_conditions[8] axis 负越界 | L2_neg_bc8_axis_oob_neg_2x3_{fp16,fp32} |
| boundary_conditions[9] rank=0 | L2_neg_bc9_rank0_scalar_{fp16,fp32} |
| boundary_conditions[10] 空 Tensor（probe） | probe_empty_tensor_0x4 |
| boundary_conditions[11] rank=9 | L2_neg_bc11_rank9_{fp16,fp32} |
| extreme_inputs[1] 全零 | L1_spec_xt1_allzero_2x8_{fp16,fp32} |
| extreme_inputs[2] fp16 上溢 60000 | L1_spec_xt2_fp16_overflow_60000 |
| extreme_inputs[3] subnormal | L1_spec_xt3_subnormal_2x8_{fp16,fp32} |
| extreme_inputs[4] min/max 交替 | L1_spec_xt4_minmax_alt_2x8_fp16 |
| pending_device_probes（8 项） | probe_empty_tensor_0x4 / input_nan_4x64(+mixed) / input_pos_inf_4x64 / input_neg_inf_4x64 / eps_nan_4x64 / eps_pos_inf_4x64 / eps_neg_inf_4x64 / zero_denominator_4x64 |
| dtype_policy（fp16/fp32） | 全量用例 dtype 维度（分支 × dtype 矩阵见 §8）；L2_neg_dtype_{bf16,fp64,int32}（不支持面拒绝） |
| outputs shape/dtype 规则 | 约束 C-L2N-001/002 + 全量用例输出断言（y 同 x）+ dyn_*（shape range 传播） |
| numerical_tolerance.per_dtype | 全部正向用例 precision_tolerances/absolute_precision 列（§6.1） |
| determinism | L1_det_fullload_256x1000 / det_mseg_2x3x4x5 / det_split_thr_4x16384 |
| paradigm_groups（axis 分区路由） | L0_tk_*（ELEWISE vs 归约族分支直通）+ §8 分支覆盖 |
