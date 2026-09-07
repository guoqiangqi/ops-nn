# lp_norm_reduce 测试设计评审报告（TEST_REVIEW）

- **评审对象**: `docs/TEST.md` v1.1 + `tests/st/testcases/`（L0 46 / L1 602 / L2 9 CSV + 覆盖报告×2）+ `tests/st/design/`（03-07 中间产物）
- **真值源**: `docs/spec.yaml`（含 b8c 新增 2 条 ±inf 空输出 case）；背景：`issues/issue_20260904_empty_inf_semantics_1.md`（resolved Option 2）
- **评审日期**: 2026-09-04 | **评审者**: ascendc-ops-test-design-reviewer
- **核验方法**: 全量 657 条 CSV 用例脚本化语义校验（shape 推导 / axes 域 / dtype 规则 / 容差逐行 / 空×±inf 报错域剔除 / 重名检测）+ 57 条 spec 锚定行逐字段比对 + pairwise 247 对独立复算 + 07 因子值池（1228 行）构造规则复核 + 家族先例（lp_norm_v2 / lp_norm_update / mvnv2）格式比对

---

**状态**: ✅通过

**条款总数**: 7 | 通过: 7 | 发现问题(HIGH): 0 | 需关注(MED): 3

> 判定依据：全部测试用例经脚本核验无逻辑错误、无覆盖缺口、无 spec 一致性违规；3 项 MED 均为文档同步/覆盖加强类（其中 MED-1 须在 B 任务 golden 实现前修正），不构成 CP2 阻塞。

**spec.yaml 测试映射核对**:

| spec 字段 | TEST.md 承接位置 | 状态 |
|-----------|-----------------|------|
| dtype_policy.supported_combinations（fp16/fp32/bf16，x≡y） | §5.1 分支矩阵；§3.1 参数定义；L0/L1 全量交叉；L2 #10（#8）反向锚定 | ✓ |
| outputs[].shape_rule / broadcast:none | §5.2 场景表（56 场景）；C-MAN-002；L2 #9 反向锚定；无广播用例（正确，broadcast:none） | ✓ |
| boundary_conditions（19 case） | §7 锚定表；L1 `*_b1~_b11/_b8c` 行（57 锚定行）；L2 #1-#4 | ✓ |
| extreme_inputs（5 case） | §7 锚定表；L1 `*_e1~_e5` 行（e4 仅 fp16，与 spec 钉死 dtype 一致） | ✓ |
| math_semantics.reference_oracle | §9 golden 设计（spec formula 独立实现 + torch 有限 p 交叉校验 + 三类排除） | ✓（附 MED-1） |
| numerical_tolerance.per_dtype | §8.1 精度标准；CSV 逐行 precision_tolerances/absolute_precision | ✓ |
| determinism | §8.4 重复执行 bitwise；§10.2 batchInvariant UT 断言 | ✓ |

**用例覆盖核对**:

| spec 项 | 期望覆盖 | 实际用例数 | 覆盖状态 |
|---------|---------|-----------|---------|
| dtype×p 矩阵: fp16（9 p 代表值） | L0 门槛 | L0 9 + L1 241 | ✓ |
| dtype×p 矩阵: fp32（9 p 代表值） | L0 门槛 | L0 9 + L1 182 | ✓ |
| dtype×p 矩阵: bf16（9 p 代表值） | L0 门槛 | L0 9 + L1 179 | ✓ |
| dtype×p 27 格（脚本复算） | 27/27 | 27/27 | ✓ |
| boundary: b1 reduce轴长1 | L1 ×3 dtype | 3 | ✓ |
| boundary: b2 rank=0 标量 | L1 ×3 dtype | 3 | ✓ |
| boundary: b3 全空×p=2 | L1 ×3 dtype | 3 | ✓ |
| boundary: b4 空×+inf 报错 | L2 | 1（L2 #1） | ✓ |
| boundary: b5 空×-inf 报错 | L2 | 1（L2 #2） | ✓ |
| boundary: b6 归约维0×p=2 | L1 ×3 dtype | 3 | ✓ |
| boundary: b7 归约维0×+inf 报错 | L2 | 1 + 1 对称补全（INT_MIN） | ✓ |
| boundary: b8 非归约维0×p=2 空输出 | L1 ×3 dtype | 3 | ✓ |
| boundary: b8c 非归约维0×+inf 空输出 | L1 ≥1 | 1（#601，fp16） | ✓（附 MED-2） |
| boundary: b8c 非归约维0×-inf 空输出 | L1 ≥1 | 1（#602，fp16） | ✓（附 MED-2） |
| boundary: b9 负轴归一 | L1 ×3 dtype | 3 | ✓ |
| boundary: b10 keepdim=true | L1 ×3 dtype | 3 | ✓ |
| boundary: b11 axes空全轴 | L1 ×3 dtype | 3 | ✓ |
| boundary: b12-b17（p 分支精确值 ×6） | L1 ×3 dtype each | 18 | ✓ |
| extreme: e1 NaN 传播 | L1 ×3 dtype | 3 | ✓ |
| extreme: e2 全零×p=2 | L1 ×3 dtype | 3 | ✓ |
| extreme: e3 负p含0→+inf | L1 ×3 dtype | 3 | ✓ |
| extreme: e4 fp16上溢60000 | L1（spec 钉 fp16） | 1（fp16） | ✓ |
| extreme: e5 重复axes去重→12.0 | L1 ×3 dtype | 3 | ✓ |
| L1 语义因子 pairwise | 247/247 | 247/247（脚本独立复算确认） | ✓ |
| L1 报错域形态混入检查 | 0 | 0（(0,4)×[]/（2,0,3)×[1]×±inf 仅存在于 L2） | ✓ |

**问题清单**:

| 条款 ID | 严重度 | 证据(TEST.md 位置) | spec.yaml 依据 | 修复建议 |
|---------|--------|--------------------|---------------|----------|
| TEST-SPEC-5 | MED | TEST.md §9 golden 伪代码注释 #2：「空 × ±inf 前置检查：numel==0 或任一归约维长度==0 且 p∈{INT_MAX,INT_MIN} → raise」 | spec boundary b8c（returns_empty）+ issue_20260904 决议 Option 2：报错域 = `任一归约维长度==0 OR (axes 为空 AND totalNum==0)`。注释条件缺「axes 为空」限定，(0,4)×[-1]×±inf（numel==0 但归约维非空）会被误判报错 | 将注释 #2 条件改为决议口径：「任一归约维长度==0 或（axes 为空且 totalNum==0）且 p∈{INT_MAX,INT_MIN} → raise」。**须在 B 任务 golden.py 实现前修正**：若按现文字面实现防御性检查，golden 将对 L1 #601/602（b8c）误抛错 → 假失败。注：§9 开头已声明"按 spec formula 独立完成"且 spec formula 对 b8c 天然返回空输出，故风险有界，但注释与其自述"与 tiling 期报错行为一致"自相矛盾，属 v1.1 决议同步遗漏（修订记录未列 §9） |
| TEST-SPEC-3 | MED | TEST.md §7 b8c 行 + L1 coverage report spec_anchor_mapping.b8c | spec b8c 2 条 case 的 synthesize 未钉 dtype（适用全 dtype）；TEST.md 自身惯例"每锚定 ×3 dtype"（e4 因 spec 钉 fp16 除外） | b8c 仅 fp16×±inf 两条（迁自原 L2 #5/#6 保留原 dtype），fp32/bf16 变体缺失。语义（tiling 不报错 + 空输出）与 dtype 无关、b8(p=2) 已 ×3 dtype、P_INF/P_NINF 分支 dtype 行为由 27/27 矩阵承担，可接受；建议 B 任务合并 CSV 时补 fp32/bf16 ×±inf 共 4 行，或在 §7 注明 fp16-only 的充分性理由 |
| TEST-SPEC-1 | MED | `tests/st/design/05_约束定义.yaml` C-MAN-005 condition：「且输入总元素数为 0（全空 Tensor）或任一归约维长度为 0」 | 同 MED-1（Option 2 决议口径） | 中间产物 05 未随 v1.1 同步（TEST.md §4 C-MAN-005 已正确，修订记录列出的同步范围不含 05）。最终 CSV 已验证不受影响（L1 无报错域形态混入），但为防后续从 05 再推导用例时污染，建议同步该条件文本为决议口径 |
| —（B 任务联调） | LOW | TEST.md §12.4（3 项确认点） | spec e1 produces_nan / §4.6 matched_ratio≥0.99 | 建议确认清单增补第 ④ 项：e1（NaN）用例的 TTK 比对语义（golden 与实际均 NaN 时判 match，equal_nan）及 matched_ratio≥0.99 在 TTK 侧的落点字段/默认值。家族 lp_norm_v2 已有 nan 用例先例（`*_3d_inf_nan_*`），风险低 |
| —（B 任务联调） | LOW | L2 #7/#8/#9（rank 9 / y dtype 不符 / y shape 不符） | spec rank_range [0,8] / dtype_rule / shape_rule | 三条依赖 kernel 模式下框架对 desc 一致性的拒绝机制；§12.4② 的 is_enabled + UT 断言兜底机制已覆盖该模式，执行期确认即可 |

---

## 评审详情（按条款）

### TEST-SPEC-1 spec 测试映射章节 — ✓ 通过

- TEST.md §2「spec.yaml 测试映射」章节存在，7 个 spec 字段（dtype_policy / shape_rule+broadcast / boundary / extreme / oracle / tolerance / determinism）逐项映射且给出承接位置，与实际产物核对一致。
- 映射表中 boundary 行的分层承接（b1-b3/b6/b8-b11→L1、b4/b5/b7→L2、b8c→L1 迁移行）与 CSV 实际内容完全吻合。
- 扣分项：中间产物 05_约束定义.yaml 的 C-MAN-005 条件文本未随 v1.1 决议同步（MED-3）；TEST.md 本文正确。

### TEST-SPEC-2 dtype 覆盖 — ✓ 通过

- spec `dtype_policy.supported_combinations` 3 组合（fp16→fp16 / fp32→fp32 / bf16→bf16）全覆盖：
  - L0：dtype×p 分支矩阵 27/27（3 dtype × 9 个 p 代表值，含 P_OTHER 的 4/-1/-2），脚本复算确认，与覆盖报告 `dtype_p_branch_matrix: 27/27` 一致；
  - L1：语义因子 pairwise（dtype×p×axes×keepdim）247/247，脚本独立复算确认（dtype×p 27、dtype×axes 42、dtype×keepdim 6、p×axes 126、p×keepdim 18、axes×keepdim 28）；
  - 全部 657 行（L0+L1+L2 正常用例）y.dtype==x.dtype 脚本验证通过；L2 #8（fp16→fp32）反向锚定。
- BF16 支持面红线（REQUIREMENTS §4.4/§8.1.4）：bf16 179 条 L1 用例 + 9 p 值全矩阵，满足。
- 未覆盖项：无（L2 #5/#6 以契约外 dtype int32/fp64 反向看护支持面边界）。

### TEST-SPEC-3 边界/极端覆盖 — ✓ 通过

- spec boundary 19 case + extreme 5 case 逐一映射（见上方用例覆盖核对表），每项 ≥1 条用例：
  - L1 57 条锚定行逐字段（shape/attrs/数据模式/dtype）与 spec synthesize 比对**全部一致**（b12-b17/e5 的定值数据模式 `((2.5,2.5),)` 等逐一核对无误）；
  - 空×±inf 报错域 4 形态（(0,4)×[]×±inf、(2,0,3)×[1]×±inf）正确落于 L2 #1-#4，L0/L1 经脚本扫描**零混入**；
  - b8c（Option 2 决议）2 条迁移行 #601/602 配置正确（(0,4)×[-1]×±inf → 输出 (0,) 不报错），remark 完整记录决议出处；
  - e4 仅 fp16 与 spec `dtype: float16` 钉死一致。
- 扣分项：b8c 锚定仅 fp16×2 条，未按"×3 dtype"惯例覆盖 fp32/bf16（MED-2，不构成覆盖缺口——每条 spec case 均已有 ≥1 用例）。
- 附加确认：L1 中 pair-wise 驱动产生的空 shape 变体行（(2,0,3)×[1]×p∈{0,1,3,4,-1}、(0,4)×[]/[-1]×求和类 p、0 维×±inf 等 27 行）均落在正常输出域（求和单位元/空输出/标量极值），与决议语义一致，属设计内行为。

### TEST-SPEC-4 精度判据 — ✓ 通过

- CSV 逐行核验与 spec `numerical_tolerance.per_dtype` **完全一致**：float16 `((0.001,0.001),)`/0.001、bfloat16 `((0.005,0.005),)`/0.001、float32 `((0.0001,0.0001),)`/0.001（absolute_precision 即 max_abs_error ≤1e-3 口径），无自行设定值；L2 契约外 dtype 用例容差留空（预期报错，合理）。
- TEST.md §8.1 表与 spec 逐项一致（含混合容差公式与 matched_ratio≥0.99）；§8.2 分支特殊口径（P0 bitwise、±inf 选择语义、P_OTHER caveat、axes shape=1 契约已知精度差）与 REQUIREMENTS §4.6 分支说明一致。
- matched_ratio≥0.99 的 TTK 侧落点为 B 任务确认项（LOW-1），设计文档口径本身无误。

### TEST-SPEC-5 oracle 一致性 — ✓ 通过（附 MED-1）

- spec `reference_oracle`（torch：有限 p 时 `vector_norm(x,ord=p,dim,keepdim)**p`，absent=false）承接正确：TEST.md §9 golden 按 spec `math_semantics.formula` 独立 numpy 实现（7 分支 + 归一去重 + FP32 域 + cast 回原 dtype），torch 组合式仅作开发期有限 p 交叉校验。
- 三类排除（p=0 / ±inf / 重复 axes 不以 torch 为 oracle）与 spec formula 注释逐条对应：vnorm 在 p=0/±inf 下不等于归约段、torch 2.7.1 对重复 dim 抛 RuntimeError（实测依据记录在 spec extreme e5 注释）；e5 期望值 12.0 锚定去重后归约结果，符合「重复 axes 不能用 torch 求和类 API 直拍」红线。
- golden 语义规范 7 分支伪代码与 spec formula 一致（含 0^0 计数语义、负 p 含 0 → +inf 不报错）。
- 扣分项：§9 注释 #2 空×±inf 前置检查条件为决议前口径（MED-1，详见问题清单）——spec formula 本身对 b8c 天然正确（返回空输出），缺陷仅在防御性检查的描述文本。

### TEST-COV-1 用例分级 — ✓ 通过

- L0 46 条（≤200）：dtype×p 27/27 矩阵 + 语义因子集 50/50 单因子覆盖（dtype 3 / dimensions 0-8 / p 9 / axes 14 / keepdim 2 / epsilon 4 / value_range 9，与覆盖报告一致）——关键路径（核心 dtype × 全 p 分支 × 基线 shape）在 L0 ✓；
- L1 602 条（500~700）：69 条强制锚定（57 spec 锚定 + 3 ±inf 输入补充 + 9 epsilon 变体）+ pairwise 247/247 + 确定性补齐 + b8c 迁移 2 条；dtype 分布 241/182/179、大规模/分载/group 50 条（12+11+11+11+5）均与声明吻合（脚本复核）；
- L2 9 条（≤20）全部预期报错，且仅含报错域形态（脚本验证）+ 契约边界反向锚定（dtype/rank/dtype_rule/shape_rule）；
- 边界/extreme 正确分配至 L1（正向）与 L2（报错），分级合理。

### TEST-REQ-1 需求承接 — ✓ 通过

REQUIREMENTS 验收口径逐项追溯：

| 需求项 | 测试承接 | 状态 |
|---|---|---|
| §4.4/§8.1.4 dtype 支持面（BF16 红线） | 3 dtype 全矩阵 + L2 #5/#6 契约外反向 | ✓ |
| §4.5 7 分支语义 | dtype×p 27 格 + b12-b17 精确值锚定 | ✓ |
| §4.6 精度（混合容差+分支口径） | §8 + CSV 逐行 | ✓ |
| §8.1.1 不开根不夹 epsilon | golden §9 无 sqrt/maxs + §5.4 epsilon 不敏感 9 变体 | ✓ |
| §8.1.2 禁用 V2 捷径 | §12 禁止项显式列出 | ✓ |
| §8.1.3 输出 dtype 恒等 | C-MAN-001 + 全行断言 + L2 #8 | ✓ |
| §8.1.5 ±inf INT_MAX/INT_MIN 映射 | pinf/pninf 全套用例 + §10.2 UT（int64 读取无溢出） | ✓ |
| §8.1.6 axes shape=1 精度差 | b1 锚定 ×3 dtype | ✓ |
| §8.1.7 空输入边界（Option 2 决议口径） | b3-b8c + L2 #1-#4 + §10.2 UT 断言（报错域仅两类） | ✓ |
| §8.1.8 负 p 数学正确 | pm1/pm2 + e3（含 0→+inf 不报错） | ✓ |
| §8.1.9 中间精度机制 | §8.3 误差来源分析 | ✓ |
| §8.3 确定性 | §8.4 重复执行 bitwise + §10.2 batchInvariant UT | ✓ |
| §3 调用形态（仅 GEIR，无 aclnn） | kernel 级 TTK 为主 + §11 GEIR 静/动态图样例看护 InferShape/InferDataType（**无 aclnn 级测试为正确设计，非缺陷**） | ✓ |
| §9 风险 2/4（INT_MIN 读取、负 p 精度） | §10.2 UT 用例点 + ST 覆盖 p=-1/-2 | ✓ |

### CSV 列格式可执行性（重点核对项）

- 三份 CSV 均 13 列（家族 12 列 + remark），列数全行统一；`remark` 为 TTK 原生公共字段（ttk-how-write-case 公共字段表确认），承转可行；
- `input_data_ranges` 的 `nan`/`inf`/`-inf` 必现值与 `min==max` 定值模式均有家族先例（lp_norm_v2 `((-100, 100, -inf, inf, -0, nan),)`、mvnv2 `((nan,nan,),)`），TTK 解析支持；
- attributes 字典（`{'p': 2147483647, 'axes': [-1], 'keepdim': True}`）格式与家族一致，可 eval；INT_MIN/-2147483648 以 int64 传递无误；
- 全部 657 行 output_shape 与 reduce_shape 推导一致、axes 域内、无重名（脚本验证）；
- B 任务联调确认点（§12.4：0 维 `((),)` 解析、L2 预期报错验收机制、group 用例时长）已在设计中显式列出并配有兜底方案（GEIR 看护 / UT 断言 / is_enabled），风险处置合规。

---

## 结论

测试设计（TEST.md v1.1 + L0/L1/L2 CSV + 覆盖报告 + 03-07 中间产物）与 spec.yaml 及 issue_20260904 决议（Option 2）**总体一致、覆盖完整、可执行**：dtype×p 27/27、boundary 19 + extreme 5 全锚定、pairwise 247/247、容差逐行一致、报错域与正常域分层无混入，关键红线（golden 重复 axes 处理、无 aclnn 形态、BF16 支持面、空输入决议口径）全部落实。

3 项 MED 均为决议同步遗漏/覆盖加强类，不阻塞 CP2；其中 **MED-1（TEST.md §9 golden 空×±inf 检查条件）须在 B 任务 golden.py 实现前修正**，MED-2/MED-3 可随下次 TEST.md 修订（v1.2）或 B 任务合并时一并处理。修复由 ascendc-ops-tester 执行，本评审不修改 TEST.md。
