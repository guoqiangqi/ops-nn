# fused_linear_cross_entropy_loss_grad 测试设计文档（TEST.md）

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 基于 spec.yaml（L0 数学契约）+ aclnn 基线文档完成 ST 黑盒测试设计：参数定义/测试因子/约束求解/L0-L1-L2 用例生成，spec 锚定用例（boundary 15 + extreme 7 + 补充 13） | 2026-11-20 | CANNBot |
| v1.1 | 按 TEST_REVIEW.md 评审报告修复：①问题 1（HIGH）SPC-DTYPE-002/004/006/008 四条 MS 锚定行删除 shapes 中 softmax（省略=nullptr）+ §10 补锚定 CSV 可选 tensor 编码约定；②问题 2（MED）新增 SPC-ADD-006 给定 max 偏置锚定用例（D-2 落例，AP-004 暴露路径可观测）；③问题 3/4/5（LOW）因子计数口径 54↔51 对账说明、tolerance_dtype 统一为 spec 键名 float16/bfloat16（错误用例置空）、§6.3 补 L2 自动行命名口径 | 2026-11-20 | CANNBot |
| v1.2 | 黑盒证据全量接入（工作流门禁 CSV 全量驱动）：①ST 工程扩展 CSV 驱动模式（run.sh --csv，TTK L0/L1/L2 逐行驱动 + 并行分片 + case_id 级 JSONL 结果）；②三张 spec 锚定 CSV 由 testcases/ 移至 design/（设计中间产物归位——testcases/ 仅保留 TTK 下游消费格式，黑盒门禁 CSV 行数口径对齐 8/500/6）；③新增 §11 blackbox_case_targets（机器可读目标数）与 tests/st/case_manifest.json 生成脚本；映射口径见 §10 与 EXECUTION_LIST §8 | 2026-11-21 | CANNBot |
| v1.3 | one-hot 乘序语义修复（iter-fix-onemul-order）：§5.1 U 公式由 `P[i,j]·grad[i] − 1{...}`（先乘后减）改为 `(P[i,j] − 1{...}·(1−bit))·grad[i]`（先减后乘，对齐库上权威语义：origin/master executor golden / kernel / aclnn 文档公式 / 标准 CE 反传 `g·(P−Y)`）。golden 构造代码全链同步：ST C++ golden、PyTorch golden、白盒 golden、UT golden、examples CPU golden；历史手算解析解（T1/T4/T5，grad=1）两序等价无需改动 | 2026-11-22 | CANNBot |

## 1. 概述

### 1.1 算子信息

| 项目 | 内容 |
|------|------|
| 算子名称 | `fused_linear_cross_entropy_loss_grad`（aclnn 接口：`aclnnFusedLinearCrossEntropyLossGrad`） |
| 算子类别 | FusedComposite（Contraction / Broadcast / ScatterUpdate / MaskPredicate / NumericalStable 纵向融合） |
| 功能 | 词汇表并行交叉熵损失的反向梯度：一次调用产出 `inputGradOut [BT,H]` 与 `weightGradOut [V,H]` |
| 两种模式 | 高性能（`softmaxOptional` 非空，P 直通）/ 省显存（`softmaxOptional` 为空，内部重算 logits 用给定全局 max/sum 重建 P） |
| 目标平台 | Ascend 950PR / 950DT（A5，DAV_3510）；目标设备 `Ascend950PR_958b` |
| 运行环境 | docker 容器 w30038782（CANN 9.0.1，Ascend950PR_958b），本地开发机无 NPU（CANN 9.1.0） |
| 测试形态 | ST 黑盒：C++ aclnn 两段式调用 + PyTorch L0+L1（本设计产物供两形态消费） |

### 1.2 测试目标

1. **功能正确性**：两模式下 `inputGradOut`/`weightGradOut` 与 CPU golden（统一语义）混合容差对拍通过；
2. **规格符合性**：dtype 4 组组合、shape 约束（BT/H/V 对齐、V≥128、位图覆盖）、属性约束（labelSmoothing=0）全部验证；
3. **边界与极端**：spec `boundary_conditions` 15 条 + `extreme_inputs` 7 条逐条锚定；
4. **错误语义**：spec 10 条 raises_error case 的错误码断言（161001/161002）；
5. **确定性**：同配置重复执行输出 bitwise 一致（spec `determinism.required`）；
6. **精度专项**：grad_weight 大 BT 规约 max_abs_error 不越过 dtype 硬上限。

### 1.3 测试设计产物清单

```
tests/st/
├── design/                                    # 测试设计中间产物
│   ├── 03_参数定义.yaml                        # 11 参数（10 tensor + 1 host 标量）定义
│   ├── 04_测试因子.yaml                        # 54 因子（exist/format/dimensions/dtype/value_range）
│   ├── 05_约束定义.yaml                        # 35 约束（20 隐式 + 15 显式：shape/dtype/mode）
│   ├── 06_求解配置.yaml                        # 因子依赖图 5 层拓扑
│   ├── 07_因子值.csv                           # 10000 组满足全部约束的因子值
│   ├── postprocess_factor_values.py            # shape 幅度收敛后处理脚本
│   ├── gen_spec_anchor_cases.py               # spec 锚定用例表生成脚本
│   ├── fused_linear_cross_entropy_loss_grad_spec_boundary_cases.csv   # spec 边界锚定 15 条（v1.2 归位设计产物）
│   ├── fused_linear_cross_entropy_loss_grad_spec_extreme_cases.csv    # spec 极端输入锚定 7 条（v1.2 归位设计产物）
│   └── fused_linear_cross_entropy_loss_grad_spec_supplement_cases.csv # 补充锚定 14 条（v1.2 归位设计产物）
├── testcases/                                  # 最终测试用例（下游直接消费；黑盒门禁 CSV 行数口径 = 8/500/6）
│   ├── aclnnFusedLinearCrossEntropyLossGrad_l0_test_cases.csv      # L0 门槛 8 条
│   ├── aclnnFusedLinearCrossEntropyLossGrad_L0_coverage_report.yaml
│   ├── aclnnFusedLinearCrossEntropyLossGrad_l1_test_cases.csv      # L1 功能 500 条
│   ├── aclnnFusedLinearCrossEntropyLossGrad_L1_coverage_report.yaml
│   └── aclnnFusedLinearCrossEntropyLossGrad_l2_test_cases.csv      # L2 自动异常 6 条
```

## 2. spec.yaml 测试映射

> 本章说明测试设计与 L0 数学契约（`docs/spec.yaml`）各结构化字段的对应关系与测试来源边界。
> **spec.yaml 是结构化字段唯一真值源**；`REQUIREMENTS.md` 仅用于理解需求背景与调用方式。

| spec 字段 | 测试设计用途 | 承接位置 |
|---|---|---|
| `dtype_policy.supported_combinations`（4 组） | dtype 矩阵与组合用例：{FP16, BF16} × {INT32, INT64} × 2 模式逐格直通 | 03 参数定义 dtype 域 + 05 约束 C-TYPE-001~003 dtype 推导链 + SPC-DTYPE-001~008（8 条锚定）；自动 L0/L1 因子自由组合覆盖 |
| `outputs[].shape_rule` / `dtype_rule` | 正常 shape 与输出推导用例：inputGradOut=[BT,H]、weightGradOut=[V,H]、输出 dtype 跟随 input | 05 约束 C-SHAPE-008~010（softmaxOptional 与两输出 shape 推导）+ C-TYPE-002/003；全部 L0/L1 用例携带推导后 shape |
| `broadcast`（kind: none / fixed_contract） | 输入间无广播语义，各输入 shape 由接口契约固定——**不生成输入间广播用例**；行向量列扩展（grad/max/sum 的 [:,None]）为 formula 内部行为 | 05 约束以 match/calculate 表达固定契约对齐（C-SHAPE-001~006），无 broadcast 类约束；spec boundary/extreme 用例的 shape 均按契约构造 |
| `boundary_conditions`（15 条） | 边界用例：功能类 5 条（BT=0/BT=1/V=128/BT=13 位图尾块/大 BT=8192）+ 报错类 10 条 | spec_boundary_cases.csv 逐条 1:1 映射（SPC-BND-001~005、SPC-ERR-001~010），见 §6.4 覆盖矩阵 |
| `extreme_inputs`（7 条） | 极端输入用例：NaN 传播 3 条、fp16 上溢边界（AP-004）1 条、targetMask 全 0/全 1 极性 2 条、全零输出 1 条 | spec_extreme_cases.csv 逐条 1:1 映射（SPC-EXT-001~007），见 §6.4 覆盖矩阵 |
| `math_semantics.reference_oracle`（absent: true） | golden 来源：无框架单 API oracle —— ST golden 按 REQUIREMENTS §4.2.3 统一语义以 **CPU 高精度实现（FP64/FP32 累加）** 构造，**两模式分别取 P 的来源**（见 §5 数据构造规则 D-1/D-2） | 全部 matches_oracle 类用例的 golden 计算 |
| `numerical_tolerance.per_dtype` | 精度断言：逐元素 \|actual−golden\| ≤ atol + rtol×\|golden\|，且 matched_ratio ≥ 0.99、max_abs_error ≤ 上限 | §4 精度验收标准；per-case tolerance_dtype 列选择容差档 |
| `determinism`（required: true / tree / bitwise_reproducible: false） | 确定性用例：同配置重复执行 bitwise 一致；跨 tiling 配置不保证 bitwise 属 spec 声明的合法行为 | SPC-ADD-004（确定性双跑）+ SPC-BND-005 大 BT 变体绑定双跑 |
| `semantic_cases`（highPerformance / memorySaving） | 模式组合用例：softmax 非空→高性能（logitsMax/sumExp 被忽略不报错）；softmax 为空→省显存（logitsMax+sumExp 必须提供，否则 161001） | 04 因子后处理（正常用例恒合法组合）+ 05 约束 C-MODE-001/002（文档化）+ SPC-ADD-002（被忽略组合正向验证）+ SPC-ERR-006/007（161001 报错）+ SPC-ADD-003（两模式等价） |
| `op.error_codes`（null_input / shape_mismatch / dtype_not_supported / attribute_value_out_of_range） | 错误码用例：spec 共 **10 条 raises_error case** → ACLNN 161001（3 条）/ 161002（7 条） | SPC-ERR-001~010，见 §6.3；361001（平台不支持）在 A5 目标平台不适用、不生成用例 |
| `numerical_stability`（given_max_subtraction / fp32_intermediate_and_accumulator） | 数值稳定验证：省显存模式必须用给定全局 max/sum（不得本地重算）、FP32 中间量与累加 | SPC-EXT-004（fp16 上溢边界，AP-004 验证）+ **SPC-ADD-006（给定 max 偏置锚定，D-2 落例）**；"不得本地重算 max"缺陷由 **D-2 给定 max 偏置构造**暴露（一致链 D-1 下本地重算与给定值不可区分，偏置构造下实现若误用本地重算行 max，softmax 重建偏差超出容差即被捕获——**由 SPC-ADD-006 锚定执行**）；FP32 累加由大 BT 精度用例（SPC-BND-005）间接验证 |
| `attributes`（labelSmoothing ∈ [0.0, 0.0]） | 属性约束用例：正常用例全部传 0；非 0 报 161002 | 03 参数定义 value_range [[0,0]] + SPC-ERR-009 |
| `platform_constraints`（supported_chips: 950PR/950DT） | 平台边界：A5 目标环境执行；361001 仅在不支持平台触发，不生成用例 | 测试执行环境约定（§1.1 运行环境） |

**测试来源边界声明**：
- spec 未声明的行为**不构造用例**（如 softmaxOptional 调用后内容是否保留——REQUIREMENTS §4.3.2 明确不构成对外契约，ST 不校验；内存重叠按不支持处理，ST 不构造输入输出重叠用例）；
- 高性能模式 + logitsMax/sumExp 非空 = **被忽略不报错**（基线语义），ST 只生成正向验证用例（SPC-ADD-002），**严禁生成报错用例**（SPEC_REVIEW 附加提示③）。

## 3. 参数定义与测试因子

### 3.1 参数总表（与 aclnn 接口逐字一致）

| 参数 | 类型 | 必填 | io | dtype | 维度 | shape 约束（spec） |
|------|------|:---:|:---:|-------|:---:|------------|
| grad | aclTensor | ✓ | in | FP32 | 1 | [BT]，支持空 tensor |
| input | aclTensor | ✓ | in | FP16/BF16 | 2 | [BT,H] |
| weight | aclTensor | ✓ | in | FP16/BF16 | 2 | [V,H]，**V ≥ 128** |
| targetMask | aclTensor | ✓ | in | UINT8 | 1 | [MASK_BYTES]，MASK_BYTES×8 ≥ BT（LSB-first 位图） |
| maskedTarget | aclTensor | ✓ | in | INT64/INT32 | 1 | [BT]，值域 [0,V)、越界为 0 |
| labelSmoothing | float（host 标量） | ✓ | in | FP32 | - | **仅支持 0** |
| logitsMaxOptional | aclTensor | 可选 | in | FP32 | 1 | [BT] |
| sumExpLogitsOptional | aclTensor | 可选 | in | FP32 | 1 | [BT] |
| softmaxOptional | aclTensor | 可选 | in | FP32 | 2 | [BT,V] |
| inputGradOut | aclTensor | ✓ | out | 随 input | 2 | [BT,H] |
| weightGradOut | aclTensor | ✓ | out | 随 input | 2 | [V,H]（公式与调用示例口径，REQUIREMENTS §12 疑点 2 采纳） |

### 3.2 测试因子提取（04_测试因子.yaml）

- 共 11 参数、54 因子：exist（11）/ format（10）/ dimensions（10）/ dtype（11）/ value_range（12——input/weight/maskedTarget 按 dtype 各拆 2 个变体）；
- **因子计数口径对账**（TEST_REVIEW 问题 3 修复）：自动生成工具做覆盖统计时将同参数的 per-dtype value_range 变体合并为单一 value_range 因子（12→9），故 L0/L1 覆盖报告 `total_factors: 51`（value_range 9）——54（04_测试因子.yaml 定义口径）− 3（input/weight/maskedTarget 的 dtype 变体合并）= 51（覆盖报告统计口径），两口径对账一致、无因子缺失；
- 离散多值因子（驱动 L0/L1 覆盖）：`input.dtype` {fp16, bf16}、`maskedTarget.dtype` {int64, int32}、`softmaxOptional.exist` {true, false}（两模式）、各 value_range；
- **模式组合因子后处理**：`logitsMaxOptional.exist` / `sumExpLogitsOptional.exist` 固定为 [true]——正常用例中省显存模式恒提供 max/sum（非法组合的 161001 报错由 SPC-ERR-006/007 承担），高性能模式下 max/sum 同时存在则天然构成"被忽略"组合的正向覆盖。

### 3.3 约束关系（05_约束定义.yaml，35 条）

| 类别 | 约束 | spec 来源 |
|------|------|-----------|
| 隐式 | 20 条（shape←dimensions、value_range←dtype、labelSmoothing.value←range） | 因子推导 |
| BT 对齐 | C-SHAPE-001/004/005/006：input/maskedTarget/logitsMax/sumExp ← grad.shape[0] | global_constraints |
| H 对齐 | C-SHAPE-002：weight.shape[1] ← input.shape[1] | global_constraints |
| V 下界 | C-SHAPE-003：weight.shape[0] += 128（保证 V ≥ 128；报错反向由 SPC-ERR-001） | symbols V range |
| 位图覆盖 | C-SHAPE-007：targetMask.shape = [BT//8+1]（MASK_BYTES×8 ≥ BT；反向由 SPC-ERR-005） | global_constraints |
| softmax/输出 shape | C-SHAPE-008/009/010：softmax=[BT,V]、inputGradOut=[BT,H]、weightGradOut=[V,H] | outputs[].shape_rule |
| dtype 推导 | C-TYPE-001/002/003：weight/两输出 dtype ← input.dtype | dtype_policy / dtype_rule |
| 模式规则 | C-MODE-001/002（conditional，文档化；因子级保证见 §3.2） | semantic_cases |

### 3.4 因子值生成与 shape 幅度收敛

- `07_因子值.csv`：10000 组，按 06 求解配置 5 层拓扑采样，**全部满足上述约束**（已脚本校验：BT 对齐/H 对齐/V≥128/MASK×8≥BT/输出推导）；
- 后处理 `postprocess_factor_values.py`：随机 shape 幅度收敛至实用池——BT ∈ {1,2,3,8,13,16,32,64,65,128,256,512,1000,1024,2048,4096,8192}（含 spec 锚点 1/13/8192）、H ∈ {2,4,8,16,64,128,256,512,1024,4096}、V ∈ {128,129,256,512,1024,2048,4096,8192,16384}（含 spec 锚点 128），约束关系保持不变。

## 4. 精度验收标准

> 来源：spec.yaml `numerical_tolerance.per_dtype`（ops-precision-standard 浮点计算类混合容差）。**本表为验收唯一口径，不得擅自放宽**；如需变更须按 ops-precision-standard 流程评审。

| 输出 dtype（input dtype） | atol | rtol | metric | required_matched_ratio | max_abs_error_limit |
|-----------|------|------|--------|:---:|------|
| FLOAT16 | 1.953125e-3（2^-9） | 1.953125e-3（2^-9） | max_relative | 0.99 | **0.1** |
| BFLOAT16 | 1.5625e-2（2^-6） | 1.5625e-2（2^-6） | max_relative | 0.99 | **1.0** |

- **逐元素通过条件**：`|actual − golden| ≤ atol + rtol × |golden|`；**整体判定**：matched_ratio ≥ 0.99 且 max_abs_error ≤ max_abs_error_limit 同时满足；
- **两输出均须通过**（inputGradOut 非规约、weightGradOut 规约型，同一容差表）；
- **U 物化中间舍入**（FP16 ~2^-11 / BF16 ~2^-8，spec numerical_tolerance 注释）由上述混合容差承接；
- **grad_weight 大 BT 规约专项**：绝对误差随 BT 近似线性累积，SPC-BND-005（BT=8192）必须验证 max_abs_error 不越过硬上限（fp16 0.1 / bf16 1.0）；
- **golden 口径**：CPU 高精度实现（FP64/FP32 累加）按 §5 规则构造，输出与算子输出同 dtype 后比对；
- **NaN-aware 比对**（SPC-EXT-001~003）：同位 NaN 视为匹配，NaN 位置须符合传播语义。

## 5. 数据构造规则与 golden 构造（两模式）

> **SPEC_REVIEW 附加提示① 承接**：ST golden 必须两模式分别构造 P。
> golden 按 REQUIREMENTS §4.2.3 统一语义（= spec `math_semantics.formula`）实现，spec formula 以省显存模式为 canonical，高性能模式 P 直通。

### 5.1 统一语义（golden 计算式）

```
# 中间量 P ∈ R^{BT×V}（每行合法概率分布）
高性能模式：P[i,j] = softmaxOptional[i,j]                    # 按值原样直通，不做再归一化
省显存模式：P[i,j] = exp((input·weight^T)[i,j] − logitsMax[i]) / sumExp[i]
                # 必须使用给定的全局 max/sum（all-reduce 结果），不得本地重算行 max/sum

U[i,j] = (P[i,j] − 1{j == maskedTarget[i]}·(1 − targetMask_bit[i]))·grad[i]
                # 乘序（v1.3 修订，对齐库上权威语义）：先 one-hot 减法、后整行乘 grad——
                # 减项随行乘 grad；grad[i]=1 时与旧式 P·grad − onehot 等价，≠1 时不等价
inputGradOut[i,h]  = Σ_j U[i,j]·weight[j,h]        # dgrad，K=V
weightGradOut[j,h] = Σ_i U[i,j]·input[i,h]         # wgrad，K=BT（大 K 规约）

targetMask_bit[i]：LSB-first 解包第 i 个 bit（i < BT；bit=1 ⟺ 越出本卡分片 → update=0 不减 1）
```

### 5.2 数据构造规则（D 规则，供测试工程实现）

| 规则 | 内容 |
|------|------|
| **D-1 一致链构造（默认）** | 正常精度用例：先随机生成 input/weight（按 dtype 温和幅度，见 03 value_range），CPU 侧 FP32/FP64 重算 `logits = input·weight^T` → 行 max / 行 exp 和 → 产出 **同源** 的 `logitsMax`/`sumExp`/`softmaxOptional`（模拟上游 all-reduce 与前向链路）。两模式在一致链下输出理论等价（支撑 SPC-ADD-003 两模式等价验证）；同时若实现误将省显存模式的"给定 max"替换为本地重算行 max，一致链数据下不可观测——**暴露该缺陷需 D-2** |
| **D-2 给定 max 偏置构造** | 省显存模式专项（**锚定用例 SPC-ADD-006**，TEST_REVIEW 问题 2 修复）：logitsMax 传入与本地行 max 有偏置的同源合法值（全局 max 跨卡聚合后 ≥ 本地 max，如 Δ=+2.0）、sumExp 携带他卡贡献（> 本卡部分和，如本卡部分和×2）——若实现错误地本地重算 max/sum 替代给定值，softmax 重建结果整行缩放（e^Δ 或给定和/本卡和）偏差超出容差即被捕获（spec numerical_stability.given_max_subtraction 反模式 AP-004 检测） |
| **D-3 maskedTarget 值域** | 范围内样本 ∈ [0, V)（随机均匀采样）；越界样本（对应 bit=1）填 0（上游契约：合法下标、减 0 无副作用） |
| **D-4 targetMask 位图打包** | LSB-first：字节 k 打包 bit 8k~8k+7（bit0 为最低位）；alignNum=(BT+7)//8*8，**padding bit（BT ≤ p < alignNum）置 1**（越界语义）；算子仅读前 BT 个 bit。掩码位随机混合 0/1（范围内样本）与 1（越界样本，maskedTarget 配对填 0） |
| **D-5 掩码极性** | bit=0 ⟺ 在本卡分片范围内 → update=1 在 maskedTarget 位置减 1（标准 CE 梯度 one-hot 减法）；bit=1 ⟺ 越出范围 → update=0 本卡不减。极性来自上游 `aclnnFusedLinearOnlineMaxSum`（REQUIREMENTS §11） |
| **D-6 BT 非 8 倍数** | 位图字节数 = ceil(BT/8)（如 BT=13 → 2 字节），尾部 padding bit 置 1；用例数据须覆盖 padding 位不参与计算（SPC-BND-004） |
| **D-7 空 tensor（BT=0）** | grad/input/maskedTarget/logitsMax/sumExp/softmaxOptional 均为 numel=0 的合法空 tensor（targetMask 可 [0]），weight/weightGradOut 为正常 [V,H]；断言见 SPC-BND-001 |
| **D-8 高性能模式 softmax** | 一致链产出（每行和≈1）；SPC-ADD-005 变体专门构造行和 ≠ 1 的非归一化 softmax 验证"按值原样消费"直通语义 |
| **D-9 grad 幅度** | 温和量级 O(1)（[-1,1] 为主）；NaN/全零等极端由 spec extreme 用例锚定，不在正常随机池 |

### 5.3 两模式 golden 构造差异（必读上下文①承接汇总）

| 维度 | 高性能模式 golden | 省显存模式 golden |
|------|-----------------|-----------------|
| P 来源 | `softmaxOptional` 直通（不再归一化/再稳定化） | `exp(重算 logits − 给定 logitsMax) / 给定 sumExp` |
| input 参与度 | 不参与 P 计算（无前向重算）；仅进入 wgradGemm | 参与 P 计算（前向重算）+ wgradGemm |
| logitsMax/sumExp | 被忽略（传入任意值不影响输出，SPC-ADD-002 验证） | 必须与 input/weight 数值一致（D-1）或按测试意图偏置（D-2） |
| NaN 传播形态（SPC-EXT-003） | input NaN 仅污染 weightGradOut | input NaN 污染两输出 |

## 6. 用例分级设计

### 6.1 L0 门槛用例（≤200 条）

- **自动生成**：`aclnnFusedLinearCrossEntropyLossGrad_L0_test_cases.csv` 8 条，单因子覆盖 80/80（100%）；已覆盖 4 组 dtype 组合、两模式、BT∈{1,3,8,13,64,65}、V∈{129,256,512,1024,2048,4096}；
- **spec 锚定**（spec_boundary_cases.csv，L0 部分）：
  - SPC-BND-001 空 tensor BT=0（**含 weightGradOut [V,H] 全 0 显式断言**——spec case 文字"weightGradOut 为 [V,H]（对 0 行求和，数学上为全 0）"的断言补全，SPEC_REVIEW 附加提示②承接；returns_empty 语义扩展为 returns_empty_with_zero_wgrad）；
  - SPC-BND-002 BT=1、SPC-BND-003 V=128 下界、SPC-BND-004 BT=13 位图尾块、SPC-BND-005 大 BT=8192（精度重点）；
  - SPC-DTYPE-001~008 dtype 矩阵逐格直通（4 组合 × 2 模式）。
- **空 tensor 派生说明**：generate_test_cases.py 内联空 tensor 派生存在 TTK 列名兼容缺陷（`case_name` vs `testcase_name`），已以 `--skip-empty` 规避——BT=0 由 SPC-BND-001 显式锚定且断言更强，无覆盖缺口。

### 6.2 L1 功能用例（500~700 条）

- **自动生成**：`aclnnFusedLinearCrossEntropyLossGrad_L1_test_cases.csv` 500 条，两两组合覆盖 48/60（80%；12 个未覆盖对为 dtype 依赖链下不可行组合，如 input.dtype×output.dtype 被推导约束固定）；两模式分布：高性能 255 / 省显存 245；shape 全部来自实用池（§3.4）；
- **spec 锚定**（spec_extreme_cases.csv 7 条 + spec_supplement_cases.csv 部分）：
  - SPC-EXT-001~007：NaN 传播 ×3、fp16 上溢边界（AP-004）、掩码极性全 0/全 1、全零输出；
  - SPC-ADD-001 **非连续输入**（DESIGN_REVIEW MED-4 承接：基线全参数非连续 √，补 1 条 stride 切片锚定）；
  - SPC-ADD-002 **高性能模式 + logitsMax/sumExp 非空 → 被忽略不报错**（SPEC_REVIEW 附加提示③承接：正向验证输出与不传时一致，不生成报错用例）；
  - SPC-ADD-003 两模式数学等价（一致链 D-1）；
  - SPC-ADD-004 确定性双跑（bitwise 一致）；
  - SPC-ADD-005 高性能直通语义（非归一化 softmax 不再归一化）；
  - SPC-ADD-006 **省显存模式给定 max 偏置**（TEST_REVIEW 问题 2 修复：D-2 落例——logitsMax=本地行 max+Δ 且 sumExp 含他卡贡献，golden 按给定值重建 P；实现误用本地重算 max/sum 即超容差暴露，AP-004 反模式检测）。

### 6.3 L2 异常用例（≤50 条）

- **自动生成**：`aclnnFusedLinearCrossEntropyLossGrad_L2_test_cases.csv` 6 条（dtype 不支持 / dtype 组合 / 维度超限 / 格式不支持 / shape 不匹配 / 空 tensor）；
  - 语义重定向声明：第 6 行 `empty_tensor`（grad=[0,3]）在本算子语义中 **BT=0 合法**，且该行 grad 为 2 维违反 1 维约束、实际路径为 161002 shape 报错——验收时按"参数校验报错（161002）"解释，**不得**作为"空 tensor 是异常"的证据；权威空 tensor 用例为 SPC-BND-001；
  - 命名口径说明（TEST_REVIEW 问题 5 修复）：L2 自动行名称（dtype/dim/format/shape 等）仅表构造时的违规倾向（如 grad_dim/format_exception/shape_dim_error 实际均以 rank/shape 违规路径收敛），错误码统一按 **161002** 断言，不以行名推断错误类别；
- **spec 锚定**（spec_boundary_cases.csv L2 部分，10 条错误语义用例，错误码断言精确）：

| 用例 | 场景 | 期望错误码 |
|------|------|-----------|
| SPC-ERR-001 | V=127 < 128 | 161002 |
| SPC-ERR-002 | H 维不匹配（input[8,4] vs weight[128,5]） | 161002 |
| SPC-ERR-003 | softmaxOptional 第 2 维 120 ≠ V=128 | 161002 |
| SPC-ERR-004 | maskedTarget 长度 6 ≠ BT=8 | 161002 |
| SPC-ERR-005 | targetMask 7 字节 56 bit < BT=64 | 161002 |
| SPC-ERR-006 | 省显存模式 logitsMax 空指针 | **161001** |
| SPC-ERR-007 | 省显存模式 sumExp 空指针 | **161001** |
| SPC-ERR-008a~e | 非可选输入逐个空指针（grad/input/weight/targetMask/maskedTarget，5 子用例） | **161001** |
| SPC-ERR-009 | labelSmoothing=0.1 | 161002 |
| SPC-ERR-010 | input/weight/输出 FP32 | 161002 |

> spec 语义类别对照：`null_input` → 161001（3 条 spec case，ST 展开 7 条执行）；`shape_mismatch`（5 条）+ `attribute_value_out_of_range`（1 条）+ `dtype_not_supported`（1 条）→ 161002。合计 spec **10 条 raises_error case** 全覆盖。361001（平台不支持）在 A5 目标平台不触发、不生成用例。

### 6.4 spec 覆盖矩阵（boundary 15 + extreme 7 对账）

| spec case | spec_ref | 用例 | check |
|---|---|---|---|
| 空 tensor BT=0 | boundary[1] | SPC-BND-001 | returns_empty_with_zero_wgrad |
| BT=1 | boundary[2] | SPC-BND-002 | matches_oracle |
| V=128 下界 | boundary[3] | SPC-BND-003 | matches_oracle |
| BT=13 位图尾块 | boundary[4] | SPC-BND-004 | matches_oracle |
| 大 BT=8192 | boundary[5] | SPC-BND-005 | matches_oracle（max_abs_error 硬上限） |
| V<128 | boundary[6] | SPC-ERR-001 | raises_error 161002 |
| H 不匹配 | boundary[7] | SPC-ERR-002 | raises_error 161002 |
| softmax dim1≠V | boundary[8] | SPC-ERR-003 | raises_error 161002 |
| maskedTarget 长度 | boundary[9] | SPC-ERR-004 | raises_error 161002 |
| 位图不足 | boundary[10] | SPC-ERR-005 | raises_error 161002 |
| 省显存缺 logitsMax | boundary[11] | SPC-ERR-006 | raises_error 161001 |
| 省显存缺 sumExp | boundary[12] | SPC-ERR-007 | raises_error 161001 |
| 非可选输入空指针 | boundary[13] | SPC-ERR-008a~e | raises_error 161001 |
| labelSmoothing≠0 | boundary[14] | SPC-ERR-009 | raises_error 161002 |
| dtype 不支持 | boundary[15] | SPC-ERR-010 | raises_error 161002 |
| grad NaN | extreme[1] | SPC-EXT-001 | nan_propagates |
| logitsMax NaN | extreme[2] | SPC-EXT-002 | nan_propagates |
| input NaN | extreme[3] | SPC-EXT-003 | nan_propagates |
| fp16 上溢边界 | extreme[4] | SPC-EXT-004 | matches_oracle（AP-004） |
| targetMask 全 0 | extreme[5] | SPC-EXT-005 | matches_oracle |
| targetMask 全 1 | extreme[6] | SPC-EXT-006 | matches_oracle |
| 全零输出 | extreme[7] | SPC-EXT-007 | equals 0.0 |

## 7. 前序阶段必读上下文承接对账

| # | 必读上下文 | 承接位置 |
|---|-----------|---------|
| 1 | ST golden 两模式分别构造 P（HP=softmax 直通；MS=logits 重算） | §5.1/§5.2/§5.3（D-1/D-2/D-8）+ SPC-ADD-003；全部 matches_oracle 用例 golden 按模式构造 |
| 2 | BT=0 用例补全 weightGradOut 全 0 断言 | SPC-BND-001（check_kind=returns_empty_with_zero_wgrad，断言②逐元素全 0）+ D-7 |
| 3 | 高性能模式+logitsMax 非空=被忽略不报错，不生成报错用例 | §2 测试来源边界声明 + SPC-ADD-002（唯一相关用例为正向验证）；L2 表中无该组合报错用例 |
| 4 | 非连续 Tensor 补 1 条锚定用例（MED-4） | SPC-ADD-001（input/weight/softmaxOptional stride 非连续视图） |
| 5 | 错误码 10 条 raises_error case | §6.3 SPC-ERR-001~010（161001/161002 精确断言） |

## 8. 性能验收标准（可选）

- spec/基线未设定量化性能指标（REQUIREMENTS §7：LOG.md 性能达标为可选项）；**定性目标**：A5 整体效率与 A2/3 相当或更优、无明显回退；
- 如后续主 Agent 设定量化验收（利用率/带宽/延迟基线），按 ops-profiling 技能采集，本设计不自行编造指标；
- 建议性能采集负载：BT=8192、V=16384（128K/8 卡）、H=4096（REQUIREMENTS §10.1 画像）。

## 9. 验收标准汇总

1. **功能**：L0（8）+ spec 锚定 L0（SPC-BND/SPC-DTYPE）+ L1（500）+ spec extreme/supplement 全部 matches_oracle/特殊 check 用例通过；
2. **精度**：两输出混合容差（§4）全部通过；SPC-BND-005 大 BT 用例 max_abs_error ≤ 硬上限；
3. **边界**：spec boundary 15 条 + extreme 7 条逐条执行通过（§6.4 矩阵对账）；
4. **错误语义**：SPC-ERR-001~010 错误码断言全部命中（161001/161002）；
5. **确定性**：SPC-ADD-004（含 SPC-BND-005 双跑变体）bitwise 一致；
6. **模式语义**：SPC-ADD-002（被忽略不报错）、SPC-ADD-003（两模式等价）、SPC-ADD-005（HP 直通）、SPC-ADD-006（MS 给定 max 偏置/AP-004）通过；
7. **隔离回归**（工程交付项，随实现阶段）：A2/3 双 soc 构建 binary diff 为空（不属于 ST 用例，记录于 PLAN.md 迭代三）。

## 10. 测试工程消费说明

- **C++ aclnn ST**：L0/L1/L2 TTK CSV（tensor_view_shapes/tensor_dtypes/attributes/input_data_ranges 列）+ 三张 spec 锚定 CSV（shapes/data_pattern/check_kind/expect_error_code 列）→ 用例构造按 §5 D 规则生成数据，golden 按 §5.1 统一语义 CPU 实现，断言按 §4 容差与 check_kind；
- **PyTorch L0+L1**：spec 锚定表与自动 L0/L1 直接映射为 python 用例（torch CPU 侧构造 golden）；
- 可选 tensor 槽位约定：TTK 中省显存模式用例输入张量数=9（softmaxOptional 省略=传 nullptr）、高性能模式=10；
- **spec 锚定 CSV 可选 tensor 编码约定**（TEST_REVIEW 问题 1 修复）：`softmaxOptional` 存在性以 **mode 列**为准——`memorySaving` 行 shapes 中**省略 softmax 字段**（⟺ 传 nullptr，如 SPC-DTYPE-002/004/006/008、SPC-EXT-002~004、SPC-ADD-006、SPC-ERR-006/007），`highPerf`/`both` 行必须携带（`both` 行的省显存变体执行时 softmax 置 nullptr，logitsMax/sumExp 按 D-1 一致链同源提供）；`logitsMax`/`sumExp` 存在性以 **shapes 中省略=nullptr** 为准（省略即空指针，仅 SPC-ERR-006/007 报错用例构造该状态）；
- **tolerance_dtype 命名口径**（TEST_REVIEW 问题 4 修复）：spec 锚定 CSV 的 tolerance_dtype 统一为 spec `numerical_tolerance.per_dtype` 键名（float16/bfloat16）；raises_error 用例无精度比对、该列置空；测试工程消费侧如遇 fp16/bf16 等历史别名按等价映射处理（fp16⟷float16、bf16⟷bfloat16）；
- 后续白盒测试（TilingKey 8 模板分发、BT=0 短路路径等）由 PLAN.md wave2 UT 承接，本设计不重复展开。

## 11. 黑盒用例目标数（blackbox_case_targets，机器可读）

> v1.2 新增。四方对账锚点：本节目标数 ↔ tests/st/testcases/ TTK CSV 行数 ↔
> tests/st/case_manifest.json 用例数 ↔ tests/st/results/st_dev_result.json passed 数
> （工作流黑盒门禁校验器 cp2/cp3 逐级比对，全部相等方可通过）。
> case_manifest.json 由 tests/st/gen_case_manifest.py 从 TTK CSV 生成（--check 幂等校验）；
> CSV 全量驱动执行入口：`bash run.sh --csv`（并行分片 + case_id 级 JSONL 汇总），
> 映射口径见源码 [13] 节注释与 EXECUTION_LIST.md §8（既有 52 条 spec 锚定用例保留，CSV 驱动为全量补充）。

blackbox_case_targets:
  - L0: 8
  - L1: 500
  - L2: 6
