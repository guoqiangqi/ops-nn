# ForeachSubScalar ST 用例修改记录（2026-10-22）

依据：`subgraphs/st-review/artifacts/final-report.md` 评审发现。目录根：
`/mnt/workspace/gitCode/cann/code repo/operator-artifacts/cannbot-simt/ForeachSubScalar/deliverables/testcase`

原件备份：`testcase/originals-20261022/`（修改前 3 个被改文件的原始字节）。GEIR companion 与基线（非 `_fix`）文件未改动。

## 1. 修改的既有文件

### aclnn_foreach_sub_scalar_fix.csv（25→37 行；CRLF 行尾保持）
- **修复 `aclnnForeachSubScalar_20`**：scalar dtype `bfloat16`→`float32`（契约：scalar 仅 fp16/fp32/int32，x=bf16 时 scalar=fp32；评审 F1/FMTEX-002/F8）。仅此一行变化，其余存量行字节不变。
- **追加 `_26`–`_37` 功能补充**（评审 aclnn 值/秩/规模/结构缺口）：scalar=0 恒等、x=0、scalar ±inf/nan（VALUES.F1/F2/F7）、rank5/rank8/混合 rank 列表（shape-layout F2）、large 1048578 元素（shape-layout F4）、空 tensor、空列表 len=0（structure F1）、rank-0 scalar（structure F6）。

### 03_foreach_sub_scalar_blackbox_l1_tse.csv（154→167 行）
追加 `bb_l1_154`–`166` 功能补充：rank2–7 单张量（四 dtype 轮转）、列表内混合 rank（structure/shape-layout F1）、rank-0 scalar、空列表 len=0、large/huge 规模、原地别名（`output_inplace_indexes=(0,)`，VALUES.F5）、混合空张量列表（implementation mixed-empty 缺口）。

### 03_foreach_sub_scalar_blackbox_l2_tse_fix.csv（236→247 行）
追加 `bb_l2_236`–`246`：
- 拒绝用例（remark 前缀 `negative-expect-reject-`）：rank9、scalar numel=2、scalar 空、列表内混合 dtype、列表长度 257、int64 不支持 dtype、bf16-x+fp16-scalar 非法组合（FMTEX-001、structure F2/F3/F4/F5）
- 固定极值（`fixed_extreme-`）：int32 min/max 回绕定向、fp16/fp32 最大值固定（VALUES.F3）

## 2. 新增文件

- **aclnn_foreach_sub_scalar_l2_exceptions.csv**（10 行，`_ex_01`–`_10`）：aclnn 路由拒绝用例（评审 F2：aclnn 仅 L0 无异常层）。含 scalar bf16/float64 不支持、x float64 等。
- **aclnn_foreach_sub_scalar_v2.csv**（12 行，V2_01–12）：V2 路由原始用例（评审 GAP：交付件缺 V2 用例）。**草案**：沿用 aclnn CSV 10 列结构，scalar 经 `attributes={'scalar':v}`＋`scalar_dtypes` 列表达、`output_tensor_indexes=(1,)`；该表示未经 TTK 实测确认，上板前需以真实加载为准。

## 3. 有意未改动项

- **out shape 相关用例预期**：文档“size≥x”与 V2 实现逐维相等冲突（静态 DOC.04/CODE.04 待确认项），契约裁定前不改。
- **-0.0、次正规数**：公开文档未定义能力（VALUES.F1/F4），留待资料确认，不虚构预期。
- **GEIR companion 三个文件**：未随基线新增行补 companion（评审 GEIR 缺口属能力确认类，新增 companion 无设计依据）。
- 基线版 `..._blackbox_l2_tse.csv`、`aclnn_foreach_sub_scalar.csv`、`torch_*.csv` 及 `blackbox_tse(200)` 套件：维持不导入/不修改状态。

## 4. 校验

- 5 个文件全部通过结构校验：列数一致、`testcase_name` 文件内唯一、单接口、tuple 字段可解析、非负向行 x/dtype/shape/range 计数一致、输出镜像输入、ori 列同步。
- 与备份 diff 确认：存量行仅 `_20` 一处修改，其余均为追加。
- **未上板**：新增行为静态声明，未经 TTK 执行；拒绝用例的错误预期匹配依赖执行侧机制，CSV 内以 remark/命名标记。

## 7. TTK npusim 验证与二次修订（2026-10-22 晚）

环境：ops-test-kit `--backend npusim --sim-cores 0 --compare close --plugin 交付golden.py`；被测包为 ops-nn `fix/foreach_sigmoid_subscalar_report`（cc0315e9）单算子私有安装（`/tmp/opencode/fss-install`）。证据：`ttk-sim-evidence-20261022/`。

**二次修订（3 处，均因 TTK 无法表达/解析）**
- 删除 `bb_l1_162`、aclnn `_36`、V2 `_12`（空列表 len=0）：TTK 校验 `KeyError: ()`/`PARAM_TYPE_MISMATCH`，CSV 模式无法表达空 TensorList；该义务保留为缺口（与 MISSING_REQUIRED 同类）。
- `bb_l1_160/166` dtype/format 改嵌套风格 `(('float32',...), 'float32')`：扁平风格触发 `CASE_FIELD_AMBIGUOUS`。
- V2 文件：`scalar_dtypes` 加引号（`'float32'`），attributes 键 `scalar`→`alpha`（V2 API 参数名）。

**执行结果分类**
| 类别 | 结果 |
| --- | --- |
| kernel L1 新增单张量行 | 154/155/157/158/159/161 PASS；163（1M）/164（16.7M）PASS（仿真可执行）；165 原地别名 PASS |
| kernel L2 新增 | 243/244 int32 回绕、245/246 极值 PASS；236 rank9 编译期拒绝；237/238 scalar numel、239 混合 dtype、240 len257、241 int64、242 bf16+fp16 均 tiling 拒绝（fix 分支新增校验生效，消息逐条命中） |
| aclnn 单张量行 | 11 PASS（含修复的 `_20`、rank-0 scalar `_37`、scalar 0/±inf/nan、large） |
| 多张量列表行（**预存限制**） | 原有 `_01/_02`、`bb_l2_32`、`bb_l1_24` 与新增 160/166/_33 全部不可执行：L1 扁平风格 `CASE_FIELD_AMBIGUOUS`（原有行同样触发），嵌套风格 tiling 输入映射错位（scalar 收到第 2 张量 numel）——当前 ttk 版本与已发布套件布局不兼容，非本轮引入；需上板或修复 ttk TensorList 映射 |
| bf16 行（**预存限制**） | 156 GOLDEN_FAILURE（numpy 无法转换 bfloat16），原有 bf16 行 `bb_l1_153` 同样失败——交付 golden 工具链限制 |
| aclnn 拒绝层 ex_01~10 | 全部 N/A：aclnn 模式 API 阶段拒绝在 npusim 下错误码为空（`execute failed: `），无法区分拒绝与仿真失败；保留用例，待真机取证 |
| aclnn V2 | 6 FAIL（交付 golden 不支持 V2 调用：`_foreach_sub() missing`，即评审 GOLDEN 键名/V2 覆盖问题的实证）＋5 N/A；保留草案定位 |

**结论**：单张量功能/边界/拒绝与 int32 回绕类共 20+ 行获得真实 TTK 证据；多张量与 bf16 两类为套件级/工具链预存限制（已定位证据），aclnn 拒绝与 V2 golden 需上板或 golden 侧支持，均如实记录不视为通过。
