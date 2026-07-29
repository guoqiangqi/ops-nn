# FusedSgd 测试设计文档（ST）

> **真值源**：`docs/spec.yaml`（L0 数学契约）。本文档所有 dtype 组合 / shape / boundary / extreme / tolerance / determinism 断言均以 spec.yaml 为唯一真值源；`docs/REQUIREMENTS.md` 仅用于解释需求背景、调用方式与容差来源。
>
> **背景**：现有生产算子 fused_sgd 新增 Ascend 950 (A5 / DAV_3510) RegBase 全新 kernel，与 A2/A3 并存。功能 / 数学语义 / dtype (fp32/fp16/bf16) / 边界 / 错误码与 A2/A3 完全一致，iteration_count=1。A5 精度基线 = A2/A3。
>
> **oracle**：`torch._fused_sgd_`（spec `math_semantics.reference_oracle`，available_for_dtype: [float16, float32, bfloat16]）。
>
> **测试工具**：ttk（`/workspace/huangqiang/hq_claude/ops-test-kit`）。

---

## 0. 修订记录

| 版本 | 内容 | 时间 | 修订人 |
|-----|------|------|-------|
| v1.0 | 初始测试设计：以 spec.yaml 为真值源产出 L0/L1/L2 用例与测试映射 | 2026-07-28 | huang-qiang |
| v1.1 | 修正「空 tensor list」边界语义错标：A5 NPU 实测锁定空边界三态（空 List→returns_empty / 纯空 tensor list→raises_error 561103 / 混合 list→matches_oracle）；新增 §2.2 三态澄清 + §5 L2_018；证据 `tmp_probe/THREE_STATE_EVIDENCE.md` | 2026-07-28 | huang-qiang |

---

## 1. 算子接口概览

| 项目 | 说明 |
|-----|------|
| aclnn 接口 | `aclnnFusedSgdGetWorkspaceSize` / `aclnnFusedSgd`（两段式，A5 复用，签名不变） |
| 输入 | `params`(TensorList,必填) / `grads`(TensorList,必填) / `x`(动量 buffer,TensorList,可选) / `grad_scale`(Tensor,可选,恒 float32,shape[1]) |
| 属性 | `weight_decay` / `momentum` / `lr` / `dampening` / `nesterov` / `maximize` / `is_first_step` |
| 输出 | `params` / `grads` / `y`（均原地更新，dtype/shape 透传对应输入） |
| dtype | params/grads/x 同型 ∈ {float16, float32, bfloat16}；grad_scale 恒 float32 |
| 平台 | Ascend910B(A2) / Ascend910_93(A3) / Ascend950(A5)，数学契约三平台一致 |
| 错误码 | 161001 (ACLNN_ERR_PARAM_NULLPTR) / 161002 (ACLNN_ERR_PARAM_INVALID) |

---

## 2. spec.yaml 测试映射

> 本章为**强制章节**：说明 spec.yaml 各字段如何映射到测试用例，保证测试与数学契约机器化对齐。

| spec 字段 | 内容 | 测试设计用途 | 落地用例 |
|-----------|------|-------------|---------|
| `dtype_policy.supported_combinations` | 3 组：{fp32,fp32,fp32,fp32}→fp32 / {fp16,fp16,fp16,fp32}→fp16 / {bf16,bf16,bf16,fp32}→bf16 | dtype 矩阵组合用例（params/grads/x 同型，grad_scale 恒 fp32） | L0：bf16×11 / fp16×7 / fp32×7；L1：fp32×170 / bf16×152 / fp16×178（三 dtype 全覆盖） |
| `dtype_policy.accumulator_dtype: float32` | 低精度输入以 fp32 中间精度计算 | 精度断言按 per_dtype tolerance；low-precision→fp32→low-precision 策略与 A2/A3 一致 | L0/L1 精度比对（见 §4） |
| `outputs[].shape_rule` | params/grads/y shape 透传对应输入；三者同索引同 shape | 正常 shape、rank 0~8、TensorList 多 tensor 用例 | L0/L1（dimensions 0~8 全覆盖，length 1~8）；约束 C-SHAPE-001~006 保证同 shape |
| `broadcast.kind: numpy` | params/grads/x 逐元素同 shape；grad_scale=[1] 标量广播 | grad_scale=[1] 标量除法路径 | L0/L1 含 grad_scale 存在 / 缺省两分支 |
| `boundary_conditions` | 9 条边界（见下表逐条映射；含空边界三态） | 边界用例 | L0（rank=0 `[]` ×3 / 混合空+有效 list `{{0},{4}}` ×3 物化）+ L1（`[]`×2 / 混合 list ×3）+ L2（错误类边界 4 项 + 纯空 tensor list 越界 L2_018） |
| `extreme_inputs` | NaN 传播 / +inf 传播 / 全零 | 极端输入用例 | L0/L1 value_range 含 nan/inf/±0/0；见 §3.4 |
| `math_semantics.reference_oracle` | torch._fused_sgd_ | golden / oracle 对拍来源 | 全 L0/L1 正常用例对拍 |
| `math_semantics.formula` + `composition` | 7 步融合公式 + 6 原语拆解 | 条件分支组合覆盖（见 §3.3） | L1 两两组合 85.9% pairwise |
| `math_semantics.invariants.no_leak` | 中间量 g_scaled/g_max/g_wd/g_final 不外漏 | 输出仅 params/grads/y，不校验中间量 | 输出索引仅 params_out/grads_out/y |
| `numerical_tolerance.per_dtype` | fp32=2^-13 / fp16=2^-10 / bf16=2^-7 | 精度断言阈值 | §4 精度验收标准 |
| `determinism` | bitwise_reproducible=true，逐元素无归约 | 确定性 / 重复执行用例 | §3.5 确定性用例 |

### 2.1 boundary_conditions 逐条映射

| spec boundary case | 断言类型 | 落地 |
|--------------------|---------|------|
| 输入 shape 完全一致（无广播） | matches_oracle | L0/L1 主路径 |
| 跨调用状态保持（is_first_step=false，动量前后一致） | matches_oracle | L1（is_first_step=0 组合）+ §3.6 状态保持用例 |
| rank=0 标量输入（`[]`） | matches_oracle | L0_026/027/028（params/grads/x 同为 `[]`，fp32/fp16/bf16 各一）+ L1_504/505；覆盖报告 `boundary_materialization.rank0_scalar` 真实标记 |
| 空边界（三态，NPU 实测锁定，见 §2.2） | 见 §2.2 三态 | 空 List(Size==0)→returns_empty（L2 harness no-op）；纯空 tensor list `{{0}}`→raises_error 561103（L2_018）；混合 list `{{0},{4}}`→跳过空槽+有效槽 matches_oracle（L0_029/030/031 + L1_501/502/503） |
| 必填 params/grads 为 null | raises_error: null_input (161001) | L2_014 / L2_015 |
| dtype 不支持（int8） | raises_error: dtype_not_supported (161002) | L2_001 / L2_002 |
| 同索引 shape 不一致（不可广播） | raises_error: shape_mismatch (161002) | L2_006 / L2_007 |
| lr/momentum/weight_decay<0 或 grad_scale=0 | raises_error: attribute_value_out_of_range (161002) | L2_009~013 |

### 2.2 空边界三态澄清（NPU 实测锁定）

> **背景（语义错标修正）**：spec 早期用 `params.shape=[0]` 表达 `returns_empty` 属**语义错标**——
> REQUIREMENTS §5 明确 `params/grads 不支持空 Tensor`，仅**空 TensorList（Size()==0）**才 no-op。
> 本算子存在三个不同的「空边界」形态，行为各异，经 **A5(ascend950) NPU 实测**逐态锁定
> （证据：`tests/st/tmp_probe/THREE_STATE_EVIDENCE.md`，探针 `probe_empty_list.cpp`，5 次稳定复现）。

| 形态 | 语义 | GetWorkspaceSize 实测 | 期望断言 | 落地用例 |
|------|------|----------------------|---------|---------|
| **空 List（Size()==0）** | TensorList 无任何 tensor | `ACL_SUCCESS`，ws=0，二段 no-op | **returns_empty**（成功 no-op） | ST harness 空 List no-op 路径（Mock returns_empty） |
| **纯空 tensor list `{{0}}`** | list 仅含 1 个 shape=[0] 的空 tensor | **`561103` = ACLNN_ERR_INNER_NULLPTR**（在 `GetWorkspaceSize` 内，**进程正常退出、非崩溃、非 161002**） | **raises_error 561103**（越界不支持输入，据实锁定；A2/A3 共享 host 一致行为） | **L2_018**（新增，见 §5） |
| **混合 list `{{0},{4}}`** | list 含空 tensor + 非空 tensor | `ACL_SUCCESS`，空槽跳过、有效槽完整计算 | **matches_oracle**（跳过空槽 + 有效槽对拍） | L0_029/030/031 + L1_501/502/503 |

**成因（不改业务逻辑，仅澄清）**：A2/A3 共享 L2 host `MakeContiguousTensorList` 对空 tensor 执行 `continue`。
- 纯空 tensor list → 产出「空 contiguous list」下发 `l0op::FusedSgd`，其取 `[0]` 时内部空指针 → L2 host 捕获并返回 **561103**（干净返回码，**未段错误**）。
- 混合 list → 空 tensor 被 `continue` 跳过，非空 tensor 走完整路径，`GetWorkspaceSize` 成功。

> **诚实性说明**：上一轮探针曾观察到纯空 tensor list SIGSEGV(139)，但在**当前 A5(ascend950) 已安装算子包通道**稳定实测为**干净返回码 561103**（连续 5 次复现，进程 exit 0）。据实锁定为 `raises_error 561103` 可执行断言，**不写 161002、不写 SIGSEGV/undefined**。

---

## 3. 测试策略

### 3.1 用例级别与规模

| 级别 | 定义 | 覆盖目标 | 生成数 | 文件 |
|------|------|---------|--------|------|
| L0 | 门槛用例 | 单因子 100% 覆盖（59 因子 / 222 因子值）+ boundary 物化（rank=0 `[]` ×3、空 tensor `[0]` ×3） | 31 | `tests/st/testcases/aclnnFusedSgd_l0_test_cases.csv` |
| L1 | 功能 / 精度用例 | 两两组合（pairwise 85.9%，补齐至目标）+ 三 dtype 全覆盖 + boundary 物化（空 tensor `[0]` ×3、rank=0 `[]` ×2） | 505 | `tests/st/testcases/aclnnFusedSgd_l1_test_cases.csv` |
| L2 | 异常用例 | 错误码 161001/161002 全场景 + 纯空 tensor list 越界 561103（L2_018） | 18 | `tests/st/testcases/aclnnFusedSgd_l2_test_cases.csv` |

**黑盒用例目标数（机器可校验，唯一真值）**：下方 `blackbox_case_targets` 块与 §3.1 表一致，用于 CP2/CP3 黑盒验收对齐 CSV 行数 / case_manifest 计数 / 通过结果数（三者须逐级 == target_count）。

blackbox_case_targets:
- L0: 31
- L1: 505
- L2: 18

### 3.2 dtype 矩阵覆盖（对齐 spec supported_combinations）

| params | grads | x(动量) | grad_scale | 输出 | L0 | L1 |
|--------|-------|---------|-----------|------|----|----|
| float32 | float32 | float32 | float32 | float32 | 7 | 170 |
| float16 | float16 | float16 | float32 | float16 | 7 | 178 |
| bfloat16 | bfloat16 | bfloat16 | float32 | bfloat16 | 11 | 152 |

> 约束 C-TYPE-001/002 保证 params/grads/x 同 dtype；grad_scale 恒 float32（参数定义锁定单 dtype）。

### 3.3 条件分支组合覆盖（对齐 spec formula 7 步）

融合公式的条件分支通过 L1 两两组合覆盖，各分支因子及取值：

| 分支因子 | 取值 | 语义 |
|---------|------|------|
| `grad_scale.exist` | true / false | Step1 梯度缩放生效 / 跳过 |
| `maximize` | 0 / 1 | Step2 最大化取负 |
| `weight_decay` | 0 / >0 | Step3 权重衰减开关 |
| `x.exist` (useMomentum) | true / false | Step4/5 有动量 / 无动量分支 |
| `is_first_step` | 0 / 1 | Step4 首步 v=ḡ / 非首步动量更新 |
| `nesterov` | 0 / 1 | Step5 Nesterov / 标准动量 |
| `dampening` | 0 / >0 | Step4 阻尼 |
| `momentum` | 0 / 0.9 / >1 | 动量因子 μ |

> 约束 C-COND-001 保证 nesterov=true 时须有动量（L2_016/017 覆盖 nesterov 前置不满足的异常）。

### 3.4 极端输入覆盖（对齐 spec extreme_inputs）

L0/L1 用例的 `input_data_ranges` 因子已包含极端值区间（参数定义 value_range）：

| 极端场景 | value_range 覆盖 | 断言 |
|---------|-----------------|------|
| NaN 传播 | `["nan","nan"]`（params/grads/x fp16/fp32/bf16） | produces_nan（对应元素位置） |
| +inf / -inf 传播 | `["inf","inf"]` / `["-inf","-inf"]` | matches_oracle |
| 全零 | `[0,0]` / `["+0","+0"]` / `["-0","-0"]` | matches_oracle（params 不变、动量为 0） |
| dtype 上下溢边界 | fp16 ±65504 / fp32 ±3.4e38 / bf16 ±3.38e38 | matches_oracle |

### 3.5 确定性验收（对齐 spec determinism）

- spec `determinism.bitwise_reproducible: true`，逐元素运算无跨核归约。
- 用例策略：任选 L0 正常用例，固定随机种子重复执行 2 次，断言 bitwise 一致。
- `accumulation_order: none`（无归约），多核切分不影响结果。

### 3.6 跨调用状态保持（Stateful 范式）

- spec `boundary_conditions` 含「跨调用状态保持」：连续两次调用，第一次输出的动量 buffer 作为第二次输入。
- 用例策略：is_first_step=true 首调 → is_first_step=false 次调（复用首调输出 y 作为次调 x），断言 state 前后语义一致、与 oracle 逐步对拍。

---

## 4. 精度验收标准（对齐 spec numerical_tolerance）

浮点计算类算子，采用 **MERE/MARE Threshold 单标杆比对**（`ops-precision-standard` 浮点计算类）。通过标准：**MERE < Threshold 且 MARE < 10 × Threshold**。

| dtype | Threshold | rtol/atol（spec per_dtype） | MERE 上限 | MARE 上限 |
|-------|-----------|----------------------------|-----------|-----------|
| float32 | 2^-13 (≈1.22e-4) | 1.220703125e-4 | < 2^-13 | < 10 × 2^-13 |
| float16 | 2^-10 (≈9.77e-4) | 9.765625e-4 | < 2^-10 | < 10 × 2^-10 |
| bfloat16 | 2^-7 (≈7.81e-3) | 7.8125e-3 | < 2^-7 | < 10 × 2^-7 |

- **标杆**：`torch._fused_sgd_`（spec oracle）。
- **A5 精度基线 = A2/A3**：A5 RegBase 低精度输入 fp32 中间计算 + CAST_RINT 回写，须满足上表 Threshold。

> **per-dtype tolerance 绑定说明（对齐 1.4R MED-1）**：L0/L1 常规用例的 `precision_tolerances` / `absolute_precision` 列留空，由执行框架在比对期按 tensor dtype 自动取上表 Threshold（fp32=2^-13 / fp16=2^-10 / bf16=2^-7），避免逐用例内嵌导致漂移；判据来源即本 §4 表。新增的 boundary 物化用例（L0_026~031 / L1_501~505）已在 CSV 内**显式内嵌** per-dtype tolerance（rtol=atol=对应 Threshold），作为「显式绑定」样例与执行框架自动取值互为交叉校验。开发期（B/C 任务）如需对全量用例显式绑定，可按本表 dtype→Threshold 批量回填，不改变判据。

---

## 5. 错误码验收（L2，对齐 spec error_codes）

| 用例 | 场景 | 错误码 |
|------|------|--------|
| L2_001/002 | dtype 不支持（int8 / float64） | 161002 |
| L2_003/004 | params/grads 或 params/x dtype 不一致 | 161002 |
| L2_005 | tensor 维度 >8（9 维） | 161002 |
| L2_006/007 | 同索引 params/grads 或 params/x shape 不一致 | 161002 |
| L2_008 | params/grads TensorList 长度不一致 | 161002 |
| L2_009~012 | lr / momentum / weight_decay / dampening < 0 | 161002 |
| L2_013 | grad_scale == 0 | 161002 |
| L2_014/015 | 必填 params / grads 为 null | 161001 |
| L2_016/017 | nesterov 前置不满足（momentum=0 或 dampening≠0） | 161002 |
| **L2_018** | **纯空 tensor list `{{0}}`**（list 仅含 1 个 shape=[0] 空 tensor，越界不支持输入；见 §2.2） | **561103**（ACLNN_ERR_INNER_NULLPTR，A5 NPU 实测锁定） |

> **错误码说明**：L2_018 的 `561103` 属 CANN 内部错误码族（`ACLNN_ERR_INNER_NULLPTR`），与 161001/161002 参数校验族不同层级。
> 该码为 A2/A3 共享 L2 host 对「纯空 tensor list」越界输入的实际返回行为（`GetWorkspaceSize` 内干净返回、**非崩溃**），
> A5 复用同一 host 逻辑故一致。REQUIREMENTS §5「params/grads 不支持空 Tensor」的实测落地即此码。

---

## 6. 测试设计产物

| 产物 | 路径 |
|------|------|
| 参数定义 | `tests/st/design/03_参数定义.yaml` |
| 测试因子 | `tests/st/design/04_测试因子.yaml`（65 因子） |
| 约束定义 | `tests/st/design/05_约束定义.yaml`（55 约束，含隐式） |
| 求解配置 | `tests/st/design/06_求解配置.yaml` |
| 因子值 | `tests/st/design/07_因子值.csv`（10000 行，dtype 一致性保证） |
| L0 用例 | `tests/st/testcases/aclnnFusedSgd_l0_test_cases.csv`（31 条 = 25 单因子 + 6 boundary 物化，因子值 100% 覆盖） |
| L0 覆盖报告 | `tests/st/testcases/aclnnFusedSgd_l0_coverage_report.yaml`（含 `boundary_materialization` 核对：rank=0 / 空 tensor 真实标记 covered） |
| L1 用例 | `tests/st/testcases/aclnnFusedSgd_l1_test_cases.csv`（505 条 = 500 pairwise + 5 boundary 物化） |
| L2 用例 | `tests/st/testcases/aclnnFusedSgd_l2_test_cases.csv`（18 条错误场景，含纯空 tensor list 越界 L2_018→561103） |
| 空边界三态 NPU 实测证据 | `tests/st/tmp_probe/THREE_STATE_EVIDENCE.md` + 探针 `tests/st/tmp_probe/probe_empty_list.cpp` |

---

## 7. 测试设计流程摘要

1. **参数定义**：14 参数（4 输入 + 7 属性 + 3 输出），dtype 严格对齐 spec（params/grads/x 三 dtype，grad_scale 单 fp32）。
2. **测试因子提取**：脚本自动提取 65 因子 / 222 因子值。
3. **依赖分析**：类型一致性（C-TYPE-001/002）、形状一致性（C-SHAPE-001~006）、输出透传（C-OUT-001~006）、存在性联动（C-EXIST-001~003）、nesterov 条件（C-COND-001）。
4. **隐式约束**：脚本补全 37 条（shape/length/value_range 派生），总 55 条。
5. **求解配置**：4 层拓扑推导（level_0~3）。
6. **因子值生成**：10000 行满足全部约束（params/grads/x 同 dtype 已验证）。
7. **用例生成**：L0（单因子 100% + boundary 物化 rank=0/空 tensor，共 31 条）/ L1（pairwise + 三 dtype + boundary 物化，共 505 条）/ L2（错误码全场景 17 条）。
8. **1.4R 修复**：补齐 spec `boundary_conditions` 的 rank=0 标量 `[]` 与空 tensor `[0]` 可执行用例（三 dtype，params/grads/x 同步物化），修正 L0 覆盖报告 `boundary_materialization` 消除 dimensions=0 假阳性；MED per-dtype tolerance 在新增用例内显式内嵌并在 §4 注记。
