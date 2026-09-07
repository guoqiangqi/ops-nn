# lp_norm_reduce 测试设计文档

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
| ---- | -------- | -------- | ------------- |
| v1.0 | 1.4 测试设计：参数定义 / 测试因子 / 约束关系 / L0-L1-L2 用例 / spec 锚定 / 精度标准 / golden 规范 / UT 与 GEIR 看护规划 | 2026-09-04 | raoliang_sac |
| v1.1 | issue_20260904 决议同步（Option 2，空输入×±inf 语义口径修正）：(0,4)×[-1]×p=±inf 改判"正常返回空 Tensor"不报错，L2 #5/#6 迁入 L1（600→602 条，编号 601/602，b8c 锚定），L2 11→9 条；spec.yaml 补 b8 ±inf boundary case ×2（returns_empty，11-stage 校验全 PASS）；§4 C-MAN-005 / §6.2 / §6.3 / §7 / §10.2 及 L1 coverage report 同步 | 2026-09-04 | raoliang_sac |
| v1.2 | TEST_REVIEW MED-1/2/3 修正（Option 2 决议同步遗漏）：§9 golden 伪代码注释 #2 报错条件改为决议口径「任一归约维长度==0 或（axes 为空且 totalNum==0），且 p∈{INT_MAX,INT_MIN}」；05_约束定义.yaml C-MAN-005 condition 同步（报错域剔除"totalNum==0 即报错"旧口径）；L1 补全 b8c 全 dtype 锚定 4 条（603-606，fp32/bf16 × ±inf，602→606 条），§1/§2/§6.2/§6.4/§7/§13 计数与 L1 coverage report 同步 | 2026-09-04 | raoliang_sac |
| v1.3 | 迭代二 B 轨道执行记录：§12.3 迭代二批次已实现（ttk CSV 202 行 = 迭代一 9 + 迭代二 193，构成与 provenance 见该节）；§12.4 联调确认点 ①② 闭环（0 维 ((),) 输入解析支持确认，b2 留 CSV；TTK kernel 模式无 error 断言字段确认，L2 #1-#4 以 is_enabled=False 落 CSV、报错断言由 arch35 tiling UT 看护）；证据入 tests/reports/{golden_selftest_iter2.log, ttk_csv_validate_iter2.log} | 2026-09-04 | raoliang_sac |
| v1.4 | 迭代三 B 轨道执行记录：§12.3 迭代三全量批次已实现（ttk CSV 661 行 = L0 46 + L1 606 + L2 9 设计池一一对应，原 202 行保留 + 追加 459；L2 #5-#9 启用为预期契约拒绝证据行）；真机全量执行 657 启用（正常功能行 L0+L1 652/652=100%，4 FAIL 均为 L2 #5/#6/#7/#8 预期契约拒绝且机制吻合，L2 #9 为 TTK kernel 模式无 GE 图层 shape 契约检查的已知边界（golden shape 替换，kernel 值正确），真失败 0）；GEIR 证据 examples 正式样例双腿 10/10（static 5/5 + dynamic 5/5，InferShape/InferDataType 看护，A1-Main 落地后测试执行侧复跑）+ probe 双腿 8/8 + 显式矩阵 16/16；证据入 tests/reports/{ttk_csv_validate_iter3.log, ttk_kernel_iter3_result.csv, ttk_kernel_iter3_analysis.txt, ttk_kernel_iter3_crossrun_check.txt, ttk_geir_examples_iter3_run.log, iter3-st-development-report.md} | 2026-09-06 | raoliang_sac |

## 1. 测试对象与范围

| 项 | 内容 |
| --- | --- |
| 算子 | `lp_norm_reduce`（IR 名称 `LpNormReduce`），Lp 范数归一化两段式计算链的**归约段**：`y = Σ|x|^p`，不开 p 次根、不夹 epsilon |
| 平台 / 架构 | Ascend950PR / Ascend950DT（DAV_3510 / arch35，仅 950，平台隔离红线） |
| 调用形态 | **仅 GEIR 图模式**（静态/动态 shape）。无 aclnn 公开接口（`ACLNNTYPE aclnn_exclude`），**无 aclnn 级测试**；ST 以 **kernel 级 TTK 测试为主**，GEIR 样例看护 InferShape/InferDataType |
| 真值源 | `docs/spec.yaml`（L0 数学契约：dtype / shape / boundary / extreme / tolerance 唯一真值源）；REQUIREMENTS.md / DESIGN.md 用于背景与实现承接理解 |
| 测试分层 | ① ST：TTK kernel 级 CSV（本设计产物，`tests/st/testcases/`，B 任务落点 `tests/ttk/ttk_kernel_lp_norm_reduce.csv`）+ golden（`tests/assets/golden.py`）；② GEIR 静/动态图样例（迭代三）；③ UT（op_host InferShape + arch35 tiling，阶段二 A2 任务，本文仅规划） |
| 范围外 | 性能验收（需求未设硬性指标，REQUIREMENTS §7）；A2/A3 平台行为；aclnn 接口测试 |

**测试设计产物清单**（本设计输出，对齐 ascendc-st-design 目录规范）：

```text
tests/st/
├── design/                          # 测试设计中间产物
│   ├── 03_参数定义.yaml              # x/y/p/axes/keepdim/epsilon 参数与取值域
│   ├── 04_测试因子.yaml              # generate_test_factors.py 自动提取（24 因子）
│   ├── 05_约束定义.yaml              # 隐式约束 ×9 + 手工约束 C-MAN-001~005
│   ├── 06_求解配置.yaml              # 因子依赖图与拓扑层级（generate_solver_config.py）
│   └── 07_因子值.csv                 # 因子值池（1228 行，确定性构造，见 §5.5）
└── testcases/                       # 最终测试用例（下游 B 任务直接消费）
    ├── lp_norm_reduce_l0_test_cases.csv            # 门槛用例 46 条
    ├── lp_norm_reduce_l0_coverage_report.yaml
    ├── lp_norm_reduce_l1_test_cases.csv            # 功能用例 606 条
    ├── lp_norm_reduce_l1_coverage_report.yaml
    └── lp_norm_reduce_l2_test_cases.csv            # 异常用例 9 条
```

CSV 格式为仓约定 kernel 级 TTK 格式（`testcase_name, op_name, input_shapes, ...`，对齐同仓 `norm/lp_norm_update/tests/ttk/` 家族格式，另加 `remark` 列承载 spec 锚定与预期语义，TTK 公共字段原生支持）。

## 2. spec.yaml 测试映射

| spec 字段 | 测试设计用途 | 承接位置 |
| --- | --- | --- |
| `dtype_policy.supported_combinations`（fp16→fp16 / fp32→fp32 / bf16→bf16，x≡y） | dtype 矩阵与组合用例：**3 dtype × 7 p 分支全矩阵**（27 格，P_OTHER 取 4/-1/-2 三个代表值）；输出 dtype 恒等于输入（L2 锚定 y dtype ≠ x 报错） | §5.1 分支矩阵；03 参数定义 `x.dtype`/`y.dtype`；L0/L1 全量 dtype 交叉；L2 #10 |
| `outputs[].shape_rule`（`np.reduce_shape(x.shape, axis=有效轴集, keepdims)`）/ `broadcast: none` | 正常 shape、动态 shape、keepdim、负轴、全轴、重复 axes、0 维标量、空 Tensor 用例；无广播场景（不设计广播用例） | §5.2 场景表（56 场景覆盖 rank 0-8 / 全轴 / 负轴 / 多轴 / keepdim 两态 / 重复 axes / 空与 0 维）；约束 C-MAN-002 |
| `boundary_conditions`（19 case） | 边界用例：b1-b3/b6/b8-b11 → L1 锚定行（全 dtype）；b8c（非归约维空×±inf → 空输出，v1.1 决议新增）→ L1 迁移锚定行（fp16×±inf，601/602）+ 补全锚定行（fp32/bf16×±inf，603-606，v1.2 TEST_REVIEW 修正）；b4/b5/b7（空 Tensor×全量 reduce / 归约维长度 0 ×±inf 报错）→ L2 异常用例 | §7 锚定表；L1 `*_b1~_b11`、`*_b8c` 行；L2 #1-#4 |
| `extreme_inputs`（5 case） | 极端输入用例：NaN 传播 / 全零 / 负 p 含 0 → +inf / fp16 上溢 60000 → +inf / 重复 axes 去重 | §7 锚定表；L1 `*_e1~_e5` 行（全 dtype，e4 仅 fp16） |
| `math_semantics.reference_oracle`（torch：有限 p 时 `vector_norm(x, ord=p, dim, keepdim)**p`） | golden 对拍来源：有限 p 分支以 torch 组合式为 oracle 交叉校验；**p=0 / ±inf / 重复 axes 不能用 torch 直拍**（vnorm 在这些 ord 下不等于归约段；torch 对重复 dim 抛 RuntimeError），由 golden.py 按 spec formula 独立实现 | §9 golden 设计 |
| `numerical_tolerance.per_dtype`（fp16 1e-3/1e-3、bf16 5e-3/5e-3、fp32 1e-4/1e-4，metric=max_relative；混合容差 + matched_ratio ≥ 0.99 + max_abs_error ≤ 1e-3） | 精度断言：CSV 逐行 `precision_tolerances`/`absolute_precision` 按 dtype 填写 | §8 精度验收标准 |
| `determinism`（required / stable_in_axis / bitwise_reproducible） | 确定性 / 重复执行用例：同一用例重复执行结果 bitwise 一致（TTK 重复运行比对）；batchInvariant 由 `GetDeterministicLevel()==3` 触发（UT 断言） | §8.4；§10 tiling UT 用例点 |

## 3. 参数定义与测试因子

### 3.1 参数定义（03_参数定义.yaml）

本算子无 aclnn 接口，参数即 REG_OP 契约（`p/axes/keepdim/epsilon` 为属性型参数）：

| 参数 | 类型 | io | 取值域 / 枚举 | 依据 |
| --- | --- | --- | --- | --- |
| x | Tensor | input | dtype {float16, float32, bfloat16}；format ND；rank 0~8（含 0 维标量）；数据模式见 §5.3 | spec `inputs.x`（dtype_set / rank_range / layout） |
| p | Int 属性（int64） | attr | 枚举 {2147483647, -2147483648, 0, 1, 2, 3, 4, -1, -2}，覆盖 7 分支；默认 2 | spec `attributes.p`（±inf 经 INT_MAX/INT_MIN 映射，machine_constraint [-2^31, 2^31-1]） |
| axes | ListInt 属性 | attr | 元素 ∈ [-rank(x), rank(x))（全域 [-8, 7)）；长度 0~8；空 = 全轴归约 | spec `attributes.axes`（machine_constraint: list_of_int_in_range_relative_to_rank） |
| keepdim | Bool 属性 | attr | {False, True}；默认 False | spec `attributes.keepdim` |
| epsilon | Float 属性 | attr | {1e-12(默认), 0, 1e-7, 1.0}；**不参与计算**（对齐 REG_OP 契约保留） | spec `attributes.epsilon` |
| y | Tensor | output | dtype 恒等于 x；format ND；shape = reduce_shape(x.shape, 有效轴集, keepdim) | spec `outputs[].dtype_rule / shape_rule` |

### 3.2 测试因子（04_测试因子.yaml，脚本自动提取）

24 个因子：x（exist/format/dimensions/dtype/value_range×3 dtype）、p（exist/dtype/value 枚举）、axes（exist/dtype/length_ranges/value_range）、keepdim（exist/dtype/value_range）、epsilon（exist/dtype/value_range）、y（exist/format/dimensions/dtype）。

**语义因子集**（L0/L1 覆盖统计口径，见 §6）：`x.dtype(3)` × `x.dimensions(0~8)` × `p.value(9)` × `axes.value(14 种)` × `keepdim.value(2)` × `epsilon.value(4)` × `x.value_range(9 种)`，共 50 个因子值。

## 4. 约束关系（05_约束定义.yaml）

隐式约束 9 条（`generate_implicit_constraints.py` 生成：shape←dimensions、value_range←dtype、axes 长度/值派生等；`IMPLICIT-SHAPE-y` 对归约算子不适用，由手工链替换）+ 手工约束 5 条：

| ID | 类型 | 语义 | 测试承接 |
| --- | --- | --- | --- |
| C-MAN-001 | calculate | `y.dtype = x.dtype`（V1 契约红线，无 V2 的 x=FP16→y=FP32） | 全部用例输出 dtype 断言；L2 #10 反向锚定 |
| C-MAN-002 | calculate | `y.shape = reduce_shape(x.shape, axes 有效轴集, keepdim)`（axes 空→全轴；负轴 a%rank 归一；重复去重；keepdim 保留/删除） | 全部用例 output_shapes；L2 #11 反向锚定 |
| C-MAN-003 | calculate | `y.dimensions = len(y.shape)` | 输出维度断言 |
| C-MAN-004 | calculate | axes 契约域投影 `[-rank, rank)`；**域外行为未定义，不作异常断言**（spec machine_constraint） | 因子值构造保证域内；不设 axes 域外 L2 用例（§6.4） |
| C-MAN-005 | conditional | **空输入 × p=±inf → 报错** `attribute_value_out_of_range`，报错域收窄为**任一归约维长度==0 或（axes 为空且 totalNum==0）**（issue_20260904 决议 Option 2，tiling 期 `OP_LOGE`+`GRAPH_FAILED`）；求和类分支空输入 → 0；非归约维 0（**含 ±inf 分支**）→ 输出空 Tensor，不报错 | L2 #1-#4；L1 b3/b6/b8/b8c 正向锚定；UT 断言（§10.2） |

求解配置（06）：锚点因子 = dtype/dimensions/p.value 等独立因子 → 拓扑推导 x.shape → axes.value → y.shape → y.dimensions（5 级）。

## 5. 测试场景设计

### 5.1 dtype × p 分支矩阵（3 dtype × 7 分支 = 21 格，27 行）

p 分支语义（spec `math_semantics.formula`，7 个 TemplateNum）与代表值：

| 分支 | p 取值 | 语义 | 代表值（枚举） |
| --- | --- | --- | --- |
| P_INF | 2147483647（INT_MAX，+inf 映射） | y = max\|x\| | 2147483647 |
| P_NINF | -2147483648（INT_MIN，-inf 映射） | y = min\|x\| | -2147483648 |
| P0 | 0 | 非零元素计数（0^0 按计数语义记 0） | 0 |
| P1 | 1 | Σ\|x\| | 1 |
| P2 | 2（默认） | Σx² | 2 |
| P3 | 3 | Σ\|x\|³ | 3 |
| P_OTHER | 其他整数（≥4 及负 p） | Σ\|x\|^p（Power 路径，负 p 数学正确） | 4、-1、-2 |

**矩阵完整性**：3 dtype × 9 个 p 代表值 = 27 格全部落在 L0（门槛：每个分支在每个 dtype 上直通，覆盖报告 `dtype_p_branch_matrix: 27/27`）与 L1（两两组合因子对全覆盖）。

### 5.2 shape / axes / keepdim 场景表（56 场景）

因子值池按场景模板 × dtype × p 构造。场景分类：

| 类别 | 数量 | 场景 | 覆盖目标 |
| --- | --- | --- | --- |
| 1D 基础 | 6 | (4,)/(8,) 全轴、(8,) keepdim、[0] 显式轴、[-1] 负轴、单元素 (1,) | 1D 全轴/显式/负轴；shape=1 退化（TensorMove）路径 |
| 2D 归约形态 | 11 | 全轴（0 维输出）/全轴 keepdim/尾轴 [1]（AR）/首轴 [0]（ARA）/负轴 [-1]/双轴 [0,1]/重复轴（[-1,1] 同轴异写、[1,1] 字面）/[1] keepdim/非对齐尾轴 (3,7)×[1]（非 32B 对齐）/(100,100)×[1] | AR/ARA pattern；负轴归一；重复 axes 去重；DataCopyPad 非对齐；多核 A 切分 |
| 2D keepdim 补全 | 4 | [0]/[-1]/[-1,1]/[1,1] × keepdim=True | axes×keepdim 两两组合完备（14×2 全实现） |
| 2D 大规模分载 | 2 | (128,512)×[0]（大 A ARA 多核）、(1,65536)×[1]（大 R 分载） | R > ubFactorR 分载 chunk 循环；A 轴多核均衡 |
| 3D 多轴 | 17 | 全轴/[0,1]/[0,1]kd/[0,-2]kd/中轴 [1]/负中轴 [-2]/尾轴 [2]/全显式 [0,1,2]/混合负轴 [0,1,-1]kd/**(2,1,3)×[1] reduce 轴长 1**（spec b1）/[2]kd/[0,1,2]kd/(4,8,16)×[1]/全 1 shape (1,1,1)/[-2]kd、[0,-2]、[0,1,-1]（keepdim 补全） | 多轴归约（ARAR）；reduce 轴长 1 契约已知精度差；shape=1 退化 |
| 空与 0 维 | 4 | **(2,0,3)×[1] 归约维长 0**（spec b6）、**() 0 维标量**（spec b2，storage shape {1}）、**(0,4) 全空**（spec b3，±inf→L2 #1/#2）、**(0,4)×[-1] 非归约维空→输出空**（spec b8/b8c：p=2 与 ±inf 均输出空 Tensor，±inf 按决议不报错） | Empty pattern（sum 类填 0）；0 维标量；空输出（含 ±inf 分支） |
| 4D~8D | 9 | 4D 全轴 / 4D 非连续轴 [0,2]（NDDMA）/ 4D [0,2] keepdim；5D 全轴、5D [0,1]；6D 全轴；7D [3]、7D [3] keepdim；8D 全轴 | ≥5 维 PadDimOne（ARARARAR/ARARARARA）；非连续轴 NDDMA 搬运 |
| group 路径（限定交叉） | 2 | (1,2^20)×[1]（分载深水区/group 触发域）、(1,2^24)×[1]（group 两阶段，DESIGN §3.5 锚点 shape=[1,2^24]） | groupR>1 workspace 两阶段归约（Phase1 partial → SyncAll → Phase2 RA 合并） |
| 锚定专用 | 1 | (2,) 全轴（spec b16 立方和锚定） | spec b16 |

- 场景共 56 个，**distinct axes 取值 14 种**：`[] / [0] / [-1] / [1] / [0,1] / [-1,1] / [1,1] / [0,-2] / [-2] / [2] / [0,1,2] / [0,1,-1] / [0,2] / [3]`。
- 全部场景 × 3 dtype × 9 p 全交叉（全空×全量、归约维空 ×±inf 共 12 组剔除进 L2；非归约维空 ×±inf 6 组按 issue_20260904 决议属正常输出域，以 L1 b8c 锚定行看护），限定交叉场景（group 路径）按代表性 dtype×p 白名单。

### 5.3 数据模式（x.value_range，9 种）

| 模式 | CSV 表示（input_data_ranges） | 用途 | spec 来源 |
| --- | --- | --- | --- |
| 常规随机 | `((-100,100),)` | 基线（全交叉） | — |
| 定值 2.5 | `((2.5,2.5),)` | ±inf 分支精确期望（max/min=2.5） | b12/b13 |
| 定值 1.5 | `((1.5,1.5),)` | p=0 计数=4.0（全非零） | b14 |
| 定值 -2.5 | `((-2.5,-2.5),)` | p=1 绝对值和=10.0（负值验证 abs） | b15 |
| 定值 2.0 | `((2.0,2.0),)` | p=3 立方和=16.0 / 负 p=2.0 / 重复 axes=12.0 | b16/b17/e5 |
| 全零 | `((0,0),)` | 全零输入→0；负 p 含 0→+inf | e2/e3 |
| NaN 必现 | `((-100,100,nan),)` | NaN 归约传播（整张量） | e1 |
| ±inf 必现 | `((-100,100,inf,-inf),)` | 输入含 ±inf 的归约行为（家族风格补充） | 补充 |
| fp16 上溢 | `((60000.0,60000.0),)` | 60000²累加超 fp16 域→输出 +inf | e4（仅 fp16） |

### 5.4 epsilon 不敏感性

epsilon 在 reduce 段**不参与任何计算**（功能红线，开根与夹紧是 LpNormUpdate 职责）。L1 含 9 条 epsilon 变体用例（`*_ep0/_ep7/_ep1`：epsilon ∈ {0, 1e-7, 1.0} × 3 dtype，同配置基线 (2,3)×[1]×p2），期望输出与默认 1e-12 完全一致。

### 5.5 因子值池构造（07_因子值.csv，1228 行）

**构造规则**（确定性生成，规则可复现）：核心场景（43）全交叉 3 dtype × 9 p = 1161 行，剔除空×±inf 18 组（全空×全量 6 + 归约维空 6 → L2 异常看护；totalNum==0 非归约维空 6 → 按 issue_20260904 决议（Option 2）属正常输出域，改由 L1 b8c 锚定行看护，因子值池行数维持不变）→ 1143 行（其中 24 行标记为 spec 边界锚定 b1/b2/b3/b6/b8/b9/b10/b11 × 3 dtype）；加 keepdim 补全（11 场景 × p2 × 3 dtype = 33）+ spec 特殊数据模式锚定 31（b12-b17 ×3、e1-e3/e5 ×3、e4 仅 fp16）+ 限定场景交叉 9（group 路径）+ ±inf 输入补充 3 + epsilon 变体 9 = **1228 行**。

**未采用 `generate_factor_values.py` 随机求解的原因**（设计决策）：
1. axes 取值域与 rank 耦合（`[-rank, rank)` 相对约束），通用随机采样无法保证域内有效性（域外行为未定义）；
2. spec boundary / extreme 锚定需要精确 shape 与数据模式（空 Tensor、0 维、定值、上溢边界），随机 shape 生成不可达；
3. 分载 / group 路径需特定规模 shape（[1,2^20]/[1,2^24]）。
06 求解配置的拓扑关系（x.shape → axes.value → y.shape → y.dimensions）由构造脚本等价承接，逐行校验（axes 域内、y.shape 与 reduce_shape 一致、空×±inf 剔除、无重复行）。

## 6. 用例分级设计

按 ascendc-st-design 默认目标：L0 门槛（≤200）/ L1 功能（500~700）/ L2 异常（≤20）。

### 6.1 L0 门槛用例（46 条）

- **策略**：语义因子集**单因子覆盖**（50 个因子值全覆盖：dtype 3 / dimensions 0~8 / p 9 / axes 14 / keepdim 2 / epsilon 4 / value_range 9）+ **dtype×p 分支矩阵补全**（27/27 格，基线场景 (2,3)×[1]）。
- **门槛语义**：每个 p 分支在每个 dtype 上核心功能直通；每个 axes 形态、keepdim 态、数据模式至少出现一次。
- 覆盖报告：`lp_norm_reduce_l0_coverage_report.yaml`（coverage_rate 100.00%，matrix 27/27）。

### 6.2 L1 功能用例（606 条）

- **策略**：**spec 锚定强制包含**（61 锚定行 + 3 ±inf 补充 + 9 epsilon 变体 = 73 条）→ **语义因子两两组合覆盖**（{x.dtype × p.value × axes.value × keepdim.value} 全 247 对，100%）→ **确定性补齐**至 600（seed=42）；**+2 条 b8c 迁移行**（issue_20260904 决议：原 L2 #5/#6 改判"正常返回空 Tensor"迁入，fp16×±inf，编号 601/602）；**+4 条 b8c 锚定补全行**（v1.2 TEST_REVIEW 修正：fp32/bf16 × ±inf，编号 603-606，b8c 锚定补齐 3 dtype × ±inf 全 6 组合）。
- dtype 分布：fp16 241 / fp32 184 / bf16 181；大规模/分载/group/多核路径相关用例 50 条（(100,100)×[1] 12、(128,512)×[0] 11、(1,65536)×[1] 11、(4,8,16)×[1] 11、group 限定 5）。
- 覆盖报告：`lp_norm_reduce_l1_coverage_report.yaml`（pairwise 247/247，spec_anchor_mapping 全量映射含 b8c）。

### 6.3 L2 异常用例（9 条，全部预期报错）

| # | 用例名 | 配置 | 预期错误 | spec 来源 |
| --- | --- | --- | --- | --- |
| 1 | `..._fp16_pinf_empty2d_full_b4_001` | x=(0,4) fp16, axes=[], p=INT_MAX | tiling 期报错 `attribute_value_out_of_range` | spec b4（空 Tensor×+inf） |
| 2 | `..._fp16_pninf_empty2d_full_b5_002` | x=(0,4) fp16, axes=[], p=INT_MIN | 同上 | spec b5（空 Tensor×-inf） |
| 3 | `..._fp16_pinf_emptyred3d_ax1_b7_003` | x=(2,0,3) fp16, axes=[1], p=INT_MAX | 同上（归约维长 0） | spec b7 |
| 4 | `..._fp16_pninf_emptyred3d_ax1_b7x_004` | x=(2,0,3) fp16, axes=[1], p=INT_MIN | 同上 | b7 对称补全 |
| 5 | `..._int32_p2_2d_ax1_005` | x=(2,3) **int32** | 类型检查报错（TensorType 仅 FP16/FP32/BF16） | REG_OP 契约 |
| 6 | `..._fp64_p2_2d_ax1_006` | x=(2,3) **float64** | 同上 | REG_OP 契约 |
| 7 | `..._fp16_p2_9d_full_007` | x=(2,)×9（rank 9） | 契约域外（rank_range [0,8]），预期被拒绝 | spec `inputs.x.rank_range` |
| 8 | `..._fp16_p2_2d_ax1_008` | x fp16 → y **fp32** | 违反 `y.dtype = x.dtype` 契约红线 | spec `dtype_rule` |
| 9 | `..._fp16_p2_2d_ax1_009` | x=(2,3)×[1]，y 声明 **(3,)**（正确为 (2,)） | 与 InferShape 推导不符 → 编译/执行报错 | spec `shape_rule` |

**空输入 × p=±inf 语义口径（已决议，v1.1）**：totalNum==0 但归约维非空（(0,4)×[-1]）×±inf **正常返回空 Tensor，不报错**——issue_20260904 决议 Option 2（对齐 canndev 契约原文枚举的两类报错场景与 torch 2.7.1 实测），tiling 报错条件收窄为 `任一归约维长度==0 OR (axes 为空 AND totalNum==0)`。原 L2 #5/#6（`..._emptybatch2d_axneg_b8c_005/006`）据此改判并迁入 L1（编号 601/602，spec b8c 锚定，fp16×±inf），与 L1 b8（同 shape × p=2 → 空输出）构成同族正向对照；L2 仅保留全量 reduce（#1/#2）与归约维长度 0（#3/#4）两类报错形态。详见 `issues/issue_20260904_empty_inf_semantics_1.md`。

**未设 L2 的域外项**（spec 判"行为未定义"，不作断言）：axes 越界（≥rank 或 <-rank）；p 超出 int32 域（machine_constraint 域外）；format 契约外（layout=ND 由 GEIR 样例看护，kernel 模式下 format 不参与校验）。

### 6.4 与 ascendc-st-design 脚本管线的关系

| 步骤 | 脚本 | 结果 |
| --- | --- | --- |
| 03→04 因子提取 | `generate_test_factors.py` | ✅ 24 因子 |
| 04→05 隐式约束 | `generate_implicit_constraints.py` | ✅ 生成 10 条；`IMPLICIT-SHAPE-y`（y.dimensions→随机 y.shape）不适用于归约算子，由 C-MAN-002/003 的 reduce 语义链替换（终版 9 条） |
| 05→06 求解配置 | `generate_solver_config.py` | ✅ 5 级拓扑 |
| 06→07 因子值 | `generate_factor_values.py` | 未采用（§5.5 三点理由），确定性构造等价承接 |
| 07→L0 | `generate_test_cases.py --level L0` | ✅ 管线校验通过：脚本因子集 59 值单因子覆盖 100%（21 条）；**最终 L0 在此基础上扩展语义因子集（axes.value/keepdim.value/epsilon.value，脚本离散因子过滤不覆盖属性值因子）+ dtype×p 矩阵，得 46 条** |
| 07→L1 | `generate_test_cases.py --level L1 --target-count 600` | ✅ 管线校验通过（脚本离散因子对 118/168 后补齐 600）；**最终 L1 按语义因子对 247/247 全覆盖 + spec 锚定强制包含，得 600 条；v1.1 增补 b8c 决议迁移行 2 条（601/602）；v1.2 补全 b8c 全 dtype 锚定 4 条（603-606），现 606 条** |
| 07→L2 | `generate_test_cases.py --level L2` | ⚠️ 脚本在 aclIntArray 属性（axes.value=[1,2]）上触发 pandas notna 向量化歧义（脚本已知限制）；L2 按手工锚定（§6.3，脚本可生成的 dtype/维度异常已含） |

## 7. spec 边界与极端输入锚定表

spec `boundary_conditions` 19 case + `extreme_inputs` 5 case 的完整锚定（用例名见 `lp_norm_reduce_l1_coverage_report.yaml: spec_anchor_mapping`；L1 每锚定 ×3 dtype，e4 仅 fp16；b8c 为 v1.1 决议迁移行（fp16×±inf，601/602）+ v1.2 TEST_REVIEW 补全行（fp32/bf16×±inf，603-606），共 6 条）：

| spec case | 语义 | machine_check | 锚定用例（L1，每 dtype 一条） |
| --- | --- | --- | --- |
| b1 | reduce 轴长度 1（契约已知精度差） | matches_oracle | `*_p2_3d_ax1_len1_b1` |
| b2 | rank=0 标量 + axes 空 → 0 维标量 | matches_oracle | `*_p2_0d_b2` |
| b3 | 空 Tensor（全空）+ p=2 → 0 | equals 0.0 | `*_p2_empty2d_full_b3` |
| b4 | 空 Tensor + p=+inf → 报错 | raises_error | **L2 #1** |
| b5 | 空 Tensor + p=-inf → 报错 | raises_error | **L2 #2** |
| b6 | 归约维长度 0 + p=2 → 0 | equals 0.0 | `*_p2_emptyred3d_ax1_b6` |
| b7 | 归约维长度 0 + p=+inf → 报错 | raises_error | **L2 #3**（#4 为 INT_MIN 对称补全） |
| b8 | 非归约维为 0 → 输出空 Tensor | returns_empty | `*_p2_emptybatch2d_axneg_b8`（±inf 变体见 b8c，v1.1 起同在 L1） |
| b8c | 非归约维为 0 × p=±inf → 输出空 Tensor（不报错，v1.1 决议 Option 2 新增 spec case ×2） | returns_empty | `*_pinf_emptybatch2d_axneg_b8c_601` / `*_pninf_emptybatch2d_axneg_b8c_602`（fp16，迁自原 L2 #5/#6）；`*_fp32_pinf_emptybatch2d_axneg_b8c_603` / `*_fp32_pninf_emptybatch2d_axneg_b8c_604` / `*_bf16_pinf_emptybatch2d_axneg_b8c_605` / `*_bf16_pninf_emptybatch2d_axneg_b8c_606`（fp32/bf16 补全，v1.2 TEST_REVIEW MED-3 修正，b8c 锚定补齐全 dtype） |
| b9 | 负轴归一（axes=-1） | matches_oracle | `*_p2_2d_axneg_b9` |
| b10 | keepdim=true 归约维保留 1 | matches_oracle | `*_p2_2d_ax1_kd_b10` |
| b11 | axes 空 → 全轴归约（0 维输出） | matches_oracle | `*_p2_2d_full_b11` |
| b12 | p=INT_MAX → max\|x\| = 2.5 | equals 2.5 | `*_pinf_1d_full_b12`（vr=2.5 定值） |
| b13 | p=INT_MIN → min\|x\| = 2.5 | equals 2.5 | `*_pninf_1d_full_b13` |
| b14 | p=0 → 非零计数 = 4.0 | equals 4.0 | `*_p0_1d_full_b14`（vr=1.5 定值） |
| b15 | p=1 → Σ\|x\| = 10.0 | equals 10.0 | `*_p1_1d_full_b15`（vr=-2.5 定值） |
| b16 | p=3 → Σ\|x\|³ = 16.0 | equals 16.0 | `*_p3_1d2_full_b16`（vr=2.0 定值） |
| b17 | 负 p → Σ\|x\|^-1 = 2.0 | equals 2.0 | `*_pm1_1d_full_b17`（vr=2.0 定值） |
| e1 | 含 NaN → 归约传播 NaN | produces_nan | `*_p2_1d8_full_e1`（vr 含 nan 必现） |
| e2 | 全零输入 + p=2 → 0 | equals 0.0 | `*_p2_1d8_full_e2`（vr=0） |
| e3 | 负 p + 含 0 元素 → +inf 不报错 | equals +inf | `*_pm1_1d_full_e3`（vr=0） |
| e4 | fp16 上溢 60000 → +inf | equals +inf | `*_p2_1d_full_e4`（仅 fp16，vr=60000） |
| e5 | 重复 axes [-1,1] 去重 → 12.0 | equals 12.0 | `*_p2_2d_axdup_e5`（vr=2.0；**期望值锚定去重后归约结果，不能用 torch oracle**，见 §9） |

## 8. 精度验收标准

### 8.1 容差口径（spec `numerical_tolerance.per_dtype`，唯一真值源）

判定：`|actual - golden| ≤ atol + rtol × |golden|`，且 **matched_ratio ≥ 0.99**、**max_abs_error ≤ 1e-3**：

| 输出 dtype | rtol | atol | CSV precision_tolerances | absolute_precision |
| --- | --- | --- | --- | --- |
| float16 | 1.0e-3 | 1.0e-3 | `((0.001,0.001),)` | 0.001 |
| bfloat16 | 5.0e-3 | 5.0e-3 | `((0.005,0.005),)` | 0.001 |
| float32 | 1.0e-4 | 1.0e-4 | `((0.0001,0.0001),)` | 0.001 |

来源：家族先例 `norm/lp_norm_v2` arch35 ST 实测口径，均严于 `ops-precision-standard` 浮点计算类基线（FP16 1.95e-3 / BF16 1.56e-2 / FP32 9.77e-4）。

### 8.2 分支特殊口径

| 分支/场景 | 口径 |
| --- | --- |
| P0（非零计数） | 输出为精确非负整数，**逐位一致（bitwise）** |
| P_INF / P_NINF | max/min 选择语义无累加误差，误差仅来自升精度与输出 cast 舍入 |
| P_OTHER（含负 p） | `Vec::Power` 路径固有精度损失（arch35 V2 同款）；验收按 §8.1，**超差 case 单独评估**（README 保留"负 p 时可能有精度差"caveat） |
| axes 含 shape=1 维 | canndev 契约原文注明的已知精度差（契约内行为，如实保留），验收口径不变 |
| 负 p + 含 0 元素 | 输出 +inf（0 的负幂），**不报错** |
| fp16 上溢 | 结果超输出 dtype 表示域按 IEEE 取 ±inf |

### 8.3 中间精度机制（误差来源）

FP16/BF16 输入内部升 FP32 计算累加（`accumulator_dtype: float32`），最终 cast 回原 dtype（RINT）；误差主导项为最终一次输出 cast 舍入（FP16 尾数 10bit / BF16 尾数 7bit 量级）。

### 8.4 确定性（spec `determinism`）

- **重复执行用例**：同一用例（固定输入数据）连续执行 ≥2 次，输出 bitwise 一致（TTK 重复运行 + dump 比对；求和类分支切分与累加顺序由框架 tiling 固定，`accumulation_order: stable_in_axis`）。
- P0/P_INF/P_NINF 计数/选择语义天然确定；`batchInvariant` 在确定性 level==3 时置 1（tiling UT 断言，§10）。

## 9. golden 设计（tests/assets/golden.py 语义规范）

golden 为 B 任务交付件（DESIGN §6），本节锁定其语义规范（实现按 spec `math_semantics.formula` 独立完成，numpy 实现，7 分支）：

```python
def lp_norm_reduce_golden(x, *, p=2, axes=[], keepdim=False, epsilon=1e-12, **kwargs):
    # 1) 有效归约轴集：axes 空 → None（全轴）；否则归一(a % rank) + 去重
    #    （等效 tuple(dict.fromkeys)，[-1,1] 同轴异写归一后亦去重）
    # 2) 空 × ±inf 前置检查：任一归约维长度==0 或（axes 为空且 totalNum==0），且 p∈{INT_MAX,INT_MIN}
    #    → raise（与 tiling 期报错行为一致，TTK 侧由 L2 用例看护，golden 侧防御性抛错）
    # 3) 分支计算（numpy，FP32 域）：
    #    p==INT_MAX  → np.max(|x|, axis, keepdims)
    #    p==INT_MIN  → np.min(|x|, axis, keepdims)
    #    p==0        → np.sum((|x| != 0).astype(x.dtype), axis, keepdims)   # 0^0 记 0
    #    else        → np.sum(|x|**p, axis, keepdims)                        # 含负 p
    # 4) 输出 cast 回 x.dtype（对照 kernel 的 RINT 舍入）
```

**关键约束**：
1. **重复 axes 不能直接用 torch 求和类 API**：实测 torch 2.7.1 对重复 dim 抛 `RuntimeError`（"dim 1 appears multiple times"），与 canndev 去重语义分歧——golden 的轴处理必须独立实现（归一 + 去重后再归约），期望值按去重后结果锚定（e5 → 12.0）。
2. **oracle 对照关系**（spec `reference_oracle`）：有限 p 时归约段 = `torch.linalg.vector_norm(x, ord=p, dim=axes, keepdim)**p`（axes=[] 映射 dim=None），作为 golden 的交叉校验（开发期对拍，不进用例断言）；**p=0 / ±inf / 重复 axes 三类不以 torch 为 oracle**（vnorm 在这些 ord 下不等于归约段 / 直接报错）。
3. epsilon 不参与计算（golden 忽略 epsilon 参数值）。

## 10. UT 规划（阶段二 A2 交付，本文仅规划用例点）

### 10.1 InferShape UT（`tests/ut/op_host/test_lp_norm_reduce_infershape.cpp`）

| 用例点 | 期望 |
| --- | --- |
| axes 空 → 全轴归约（keepdim false → 0 维标量；true → 全维保留 1） | 输出 shape 断言 |
| 负轴归一（axes=[-1]/[-2]） | 等价正轴 |
| keepdim true/false | 保留 1 / 删除 |
| 重复 axes（[-1,1]、[1,1]） | 不影响输出 shape |
| 0 维输入 + axes 空 | 输出 0 维标量 |
| 空 Tensor（(0,4) 全轴 / (2,0,3)×[1] / (0,4)×[-1]） | shape 推导正常（0 维 / (2,3) / (0,)） |
| 输出 dtype 恒等于输入（InferDataType） | y.dtype == x.dtype |

### 10.2 arch35 tiling UT（`tests/ut/op_host/arch35/test_lp_norm_reduce_tiling_arch35.cpp`，照 V2 UT 形态）

| 用例点 | 期望 |
| --- | --- |
| **空 Tensor × p=±inf 报错断言**（(0,4)×[]×INT_MAX/INT_MIN 全量 reduce；(2,0,3)×[1]×±inf 归约维长度 0） | `GRAPH_FAILED`（C-MAN-005；决议后报错域仅此两类） |
| **非归约维空 × p=±inf 正常断言**（(0,4)×[-1]×INT_MAX/INT_MIN，totalNum==0 但归约维非空） | tiling 正常、输出空 Tensor，**不报错**（issue_20260904 决议 Option 2，v1.1 修正原报错断言） |
| **p=INT_MAX / INT_MIN 边界**（GetInt int64 读取无溢出、分派 P_INF/P_NINF） | TemplateNum 正确 |
| p∈{0,1,2,3} 与其他（含负）分派 | P0/P1/P2/P3/P_OTHER |
| 7 分支 × 3 dtype 实例化矩阵 | tiling data 生成成功 |
| 重复 axes 归一 + 去重（[-1,1]） | 等效 [1] |
| 0 维输入（EnsureNotScalar storage shape {1}） | tiling 正常 |
| batchInvariant（GetDeterministicLevel()==3） | TilingKey BatchInvariant 位 = 1 |
| 求和类空输入（p=2 空输入） | tiling 正常（kernel Empty 路径填 0） |

## 11. GEIR 样例看护（迭代三，`examples/test_geir_lp_norm_reduce.cpp`）

- **静态图样例**：静态 shape 构图（覆盖 fp16/fp32/bf16 × 代表 p 分支），端到端数值比对（golden 对拍）。
- **动态图样例**：动态 desc 构图（axes=[]/[-1]、keepdim true/false），看护 **InferShape / InferDataType**（动态图推导与静态一致；这是算子自身 InferShape/InferDataType 唯一的端到端看护点，desc 全 -1）。
- 0 维标量与 layout=ND 契约由样例看护兜底（TTK CSV 对 0 维 `((),)` 的支持需 B 任务联调确认，见 §12）。

## 12. 测试执行说明（阶段二 B 任务承接）

1. **TTK csv 落点**：本设计 `tests/st/testcases/` 的 L0/L1/L2 CSV 为设计产物；B 任务将其（去重合并/按迭代分批）落至仓约定 `tests/ttk/ttk_kernel_lp_norm_reduce.csv`，并交付 `tests/assets/golden.py`（§9 规范）。
2. **执行方式**：`ttk kernel -i ttk_kernel_lp_norm_reduce.csv`（kernel 级，op_name=lp_norm_reduce）；L2 用例以"预期报错"验收（执行报错 = 通过；其中空×±inf 断言同时落在 arch35 tiling UT）。
3. **迭代映射**（PLAN.md）：迭代一 = L0 的 P2×fp16/fp32 子集冒烟（9 条，已交付）；迭代二 = 7 分支 × bf16 + 边界（b3-b8、b8c/e1-e5 锚定行）；迭代三 = L1 全量 + L2 + GEIR 样例。
   **迭代二批次已实现**（B 轨道，2026-09-04）：`tests/ttk/ttk_kernel_lp_norm_reduce.csv` 共 202 行 = 迭代一 9 + 迭代二 193（启用 189 + `is_enabled=False` 报错映射 4）。迭代二构成：分支矩阵基线 24（8p 代表值 × 3 dtype，(2,3)×[1]，L0 矩阵行优先 / L1 补 fp16 / L0 等价行兜底）+ 每 cell 多 shape 扩展（keepdim 两态 18 / 全轴 0 维 10 / 负轴 13 / 首轴 18 / 重复 axes 23 / rank·多轴变体 48，每格 4-8 shapes）+ 边界锚定 35（b2/b3/b6/b8/b8c/b12-b17/e1-e5）+ L2 报错映射 4（b4/b5/b7/b7x，禁用）；L1 606 条池中其余行（大规模/分载/group/b1/epsilon/vinf 变体与全 pair 组合）由迭代三承接。行级 provenance 记录在 remark 列（`iter2{组}: …; 源=L0/L1/L2#行号`）。开发期自测证据：`tests/reports/golden_selftest_iter2.log`（158/158 PASS，含迭代一 50/50 无回归）与 `tests/reports/ttk_csv_validate_iter2.log`（ttk list 202 raw 全解析 / 198 列出 / 字段级+语义级 202/202）。
   **迭代三全量批次已实现**（B 轨道，2026-09-06）：CSV 扩展为 **661 行 = L0 46 + L1 606 + L2 9 设计池一一对应**（原 202 行字节级保留，追加 459 = L0 24 + L1 430 + L2 5；L2 #1-#4 报错档维持禁用留档，#5-#9 启用为预期契约拒绝证据行，remark `iter3全量: …; 源=#行号`，生成器 `tmp/gen_iter3_fullbatch.py`）。校验：`ttk list` 661 raw 全解析 / 657 列出，`--validate` 657/657 valid（vendor 通路）。真机执行（vendor 通道，binary-only，seed=42，657 例约 20.5 分钟）：**正常功能行 L0+L1 652/652 = 100.00%**（dtype×分支 21 格无空格、b1-b17+b8c+e1-e5+epsilon/vinf 全锚定 0 FAIL、group 两阶段 [1,2^24] PASS、BINARY_MATCH 654、tiling key 50 个、无内存越界、mare TOP1 1.09e-06 远优于阈值）；4 FAIL = L2 #5/#6/#8（契约外 dtype / y-dtype 违反 → BINARY_MATCH_FAILURE）与 #7（rank 9 → INVALID_TILING），拒绝机制与 §6.3 预期逐例吻合，真失败 0；L2 #9 PASS 属 TTK kernel 模式已知边界（无 GE 图层 shape 契约检查，golden shape 被框架替换后比对，kernel 值正确 mare=0，报错证据归 GEIR/examples 层）；与 iter2 同 case 198 条 10 关键列逐例 0 差异（无回归）。GEIR 证据：**examples 正式样例双腿 10/10**（static 5/5 + dynamic 5/5，动态腿 InferShape/InferDataType 显式断言全对，max_abs_err=0；A1-Main 落地后测试执行侧 g++ 直编复跑，首次 EZ3003 为跨会话环境残留误因、同进程 source vendor 环境后全过）+ probe_geir_dyn 双腿 8/8 + 显式动静矩阵 16/16（iter2 probe 证据归档 `probe/probe_geir_dyn/reports_iter2_archive/`）。详见 `tests/reports/iter3-st-development-report.md`。
4. **B 任务联调确认点**：① **已闭环（迭代二）**：0 维 shape `((),)`（输入与输出）在 TTK kernel CSV 均可解析——`ttk list` 解析 202 raw 全通过，5 条 0 维输入行（b2 ×3 + 0d rank 变体 ×2）均在列；**b2 锚定保留在 CSV，无需改由 GEIR 看护**；② **已闭环（迭代二）**：核对 TTK kernel 模式 `TestcaseOp` 全部字段（9 公共 + 17 专有，`complete_headers`），**无原生 error-expected/报错断言字段**（执行侧仅 precision PASS/FAIL 判定）→ 空×±inf 报错用例（L2 #1-#4，spec b4/b5/b7/b7x）以 **`is_enabled=False` 落 CSV 留档**，**报错断言由 arch35 tiling UT 看护**（§10.2，`GRAPH_FAILED` 断言；golden 侧防御性抛错同步验证，见 golden_selftest_iter2 I2-ERR 组），GEIR 样例迭代三补充；L2 其余 5 条（#5-#9 契约外 dtype/rank/shape）迭代三随 L2 全量落 CSV；③ 大规模 group 用例（[1,2^24]）执行时长与优先级标注——迭代三处理。
5. **禁止项**：golden 不得使用 torch 求和类 API 直拍重复 axes；不得引入 `ChechReduceAxisIsOne→P1` 捷径的等价假设（设计红线）。

## 13. 验收清单

- [x] 测试场景覆盖正常/边界：spec boundary_conditions 19 case + extreme_inputs 5 case 全锚定（§7，含空 Tensor×±inf 报错（仅全量 reduce/归约维长度 0 两类）、非归约维空×±inf 空输出（b8c，决议口径）、负 p、重复 axes、scalar、keepdim、负轴、全轴）
- [x] 用例分级完成：L0 门槛 46 条（≤200）/ L1 功能 606 条（500~700）/ L2 异常 9 条（≤20），按 ascendc-st-design 默认目标
- [x] 精度标准已定义（§8，spec `numerical_tolerance.per_dtype`：fp16 1e-3 / bf16 5e-3 / fp32 1e-4，matched_ratio ≥ 0.99，max_abs_error ≤ 1e-3）
- [x] spec.yaml 测试映射章节（§2）
- [x] dtype × p 分支矩阵设计完整（§5.1，3 dtype × 7 分支 27 格全覆盖于 L0/L1）
- [x] golden 语义规范（§9，含重复 axes torch 分歧处理）
- [x] UT 用例点规划（§10，阶段二 A2 承接）
- [x] 设计产物：03-07 + L0/L1/L2 CSV + 覆盖报告（§1 清单）

## 14. blackbox_case_targets

黑盒设计池目标数（与 tests/st/testcases/*.csv 行数一致，机器可校验）：

blackbox_case_targets:
- L0: 46
- L1: 606
- L2: 9

> L2 共 9 例：#1-#4 报错档（TTK kernel 模式不支持报错断言，断言由 arch35 tiling UT 看护，
> route=ut_host）；#5-#9 预期契约拒绝/边界证据行（route=st_real，错误码断言口径见 §6.3）。
> 执行证据映射见 tests/st/case_manifest.json + tests/st/results/st_dev_result.json +
> tests/st/blackbox_exec_evidence.log。
