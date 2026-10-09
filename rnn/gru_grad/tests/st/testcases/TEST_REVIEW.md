# aclnnGRUBackward 泛化 ttk 测试用例集 — 测试设计评审报告（TEST_REVIEW.md）

| 项 | 内容 |
|----|------|
| 评审对象 | `tests/st/testcases/`：kernel.csv（510 条）、TEST.md、golden文件/gru_grad.py、coverage_summary.csv |
| 评审场景 | ops-registry-invoke 1.4R 测试设计评审（只评审、不修改被评审文件；修复由 ascendc-ops-tester 执行） |
| 评审基准 | 设计要求 1–6（用例数 500–800 / 五因子正交泛化 / 大 shape 200–300 / 数值因子≥60 / cross_check L2 / 11 项分支映射）+ PR #357 基线 + `rnn/gru_grad` 当前源码 |
| 评审方法 | 全量脚本校验（510 条逐条 14 槽位自洽 + 数据域 + 命名 + 统计比对）+ 分层抽样 34 条明细 + 基线逐字节/逐值比对 + 实现代码行号核对 |
| 评审日期 | 2026-09-03 |

**状态**: ❌失败

**条款总数**: 18 | 通过: 15 | 发现问题(HIGH): 1 | 需关注(MED): 2 | 低风险(LOW): 5

> 失败面很窄：唯一阻塞项为 4 条 `_ovf/_ovf_ne` 用例数据域未按 TEST.md §8 落实（kernel.csv:485–488，修复 4 行 `input_data_ranges` 即可）。主体结构（用例数、继承一致性、五因子覆盖、11 项分支锁定、golden 兼容性、统计一致性）全部核实通过，修复后复核可转 ✅。

---

## 1. S1 用例逻辑正确性（槽位自洽）— 抽样与全量核验

**S1-a 形状/长度自洽 ✅（510/510）**
全量逐条校验通过：`params/dparamsOut` 长度 = `hasBias?(bidir?8:4):(bidir?4:2)×L`（如 bias1 L1 unidir=4、bias1 L1 bidir=8、bias1 L2 bidir=16、bias0 L1 bidir=4）；门控 r/z/n/hn/h 各 `L·D` 组且元素恒 `(T,B,H)`（bf1 用例亦不随动，如 `gru_bw_float32_T7B3I37H43_bias1bf1_bi1` 门控 `(7,3,43)`）；`dh=(L·D,B,H)`；`dx` 与 `x` 同形（bf1 时同为 `(B,T,I)`）；`dw=(3H,I或D·H)`、`wh=(3H,H)`、`db=(3H,)`（w_ih 行数链 (3H,I)→(3H,D·H) 在 L2 用例核验，如 `gru_bw_float32_T64B31I1024H1024_bias0bf0_L2` 第 2 层 w_ih=(3072,2048)）；双向 dy 末维 = 2H（如 `gru_bw_float32_T7B3I37H43_bias1bf0_bi1` dy=(7,3,86)，2×43 ✓）；`output_tensor_indexes` 恒 (11,12,13)、`scalar_dtypes` 恒 ()。

**S1-b 数据域自洽 ❌（506/510 通过，4 条失败）**
- r/z 域 ⊆ (0,1)、n/hn/h 域 ⊆ (-1,1)：全部通过（含端点因子 r0/r1/z0/z1/n1/nm1/h1/hm1/hn1/hnm1）。
- `_dz`（dy=dh=(0,0)）、`_dh1`（dy=(0,0)）、`_dy1`（dh=(0,0)）、`_b1`（bias=(−0.1,0.1)）、`_tin`（x/w/hx=(−0.01,0.01)、dy/dh=(−0.001,0.001)，kernel.csv 首条 _tin 实测一致）、`_hx1`、`_dyl`（dy=(−100,100)）：域均与 §8 声明一致。
- **❌ `_ovf`×3、`_ovf_ne`×1（kernel.csv:485–488）：input_data_ranges 全为 normal 域（x=(-1,1)、w=(-0.1,0.1)、hx=(-0.1,0.1)、dy=(-1,1)、dh=(-0.1,0.1)），与 TEST.md §8（TEST.md:143）声称的 x∈(-8,8)、w∈(-2,2)、hx∈(-2,2)、dy∈(-32,32)、dh∈(-8,8) 完全不符。** "fp16 上溢逼近档"数值因子未落实，4 条实为普通域用例（仅 `_ovf_ne` 的 n=(1,1)、h=(1,1) 端点生效）。详见问题清单 ❌-1。

**S1-c dtype 全链一致 ✅（510/510）**
14 槽 dtype 全链同一（float32 或 float16），packed 行槽 10 为 int64、定长行槽 10 为 None，与基线写法一致。

**S1-d 输出槽与容差结构 ✅**
`precision_tolerances` 新行恒 3 组（dx 对、dhPrev 对、dparams P 对，P=(2|4)·L·D，如 bidir bias1 L1=8 对）；继承 100 行中 bias0 行仅 2 组（基线原样保留，PR 基线 L0 100/100 PASS 历史佐证 ttk 兼容）——见 LOW-5。

**S1 分层抽样 34 条明细**（inherited 10 / mode 8 / large 8 / numerical 8 / reduce-bnd 4 / packed 4，全部通过除 4 条 ovf 域问题）：
inherited：T43B11I37H103_bias1bf0、T24B6I96H192_bias1bf0、T11B17I67H89_bias0bf0、T11B5I51H57_bias1bf0、T16B4I128H256_bias1bf0、T7B3I37H43_bias1bf0/bias0bf0、float16 两条同 shape、T8B1I64H128_bias1bf0 — OK；mode：T7B3I37H43_bias1bf1_bi1_L2、T1B3I37H43_bias1bf0、T23B7I37H67_bias1bf0_bi1、T11B17I67H89_bias1bf1、T1B3I37H43_bias1bf0_L2 — OK；large：T512B128I1024H1024（fp32/fp16）、T64B31I4096H4096_bias1bf0_bi1、T128B31I2048H2048_bias0bf0_bi1、T256B128I1024H1024 — OK；numerical：_dz/_hm1/_nm1/_L2_b1/_dy1 — OK；reduce-bnd：H42/H129/H128（fp32/fp16）— OK；packed：4 条全 OK（2D 预留契约 x=(161,37)、dy=(161,67)、门控 (161,67)、hx=(1,7,67)、batchSizes=(23,)/int64）。

## 2. S2 覆盖完整性

**S2-a 五因子两态 + 关键交叉 ✅**
dtype 280/230、hasBias 435/75、bidirection 397/113、batchFirst 462/48、numLayers 465/45，两态均非空且与 TEST.md §12 逐项一致；交叉组合非空：bi1∩bf1=25、bi1∩L2=24、bf1∩L2=17、bi1∩bf1∩L2=8、fp16∩bi1∩L2=11、bias0∩bi1∩L2=4（含具名落例 `gru_bw_float32_T23B7I37H67_bias1bf1_bi1_L2` 等）。

**S2-b 11 项分支映射逐项核实 ✅（代表名 4 处失实 → ⚠-2）**
对照实现代码行号逐项验证锁定条件真实存在，且 branch_tags 行级计数与 §7/§12 声称一致：

| # | 分支（代码证据） | 锁定核实 |
|---|------|---------|
| 1 | 时间逆序 gru_grad_vector.h LoadGradH 调用处逆序主循环；T=1 退化 | BR1_TIME_REVERSE 510 行、BR1_T1_DEGENERATE 15 行 ✓（T=1 全名单核验 15 条，含 dh1/dy1/L2 变体） |
| 2 | grad_h 来源切换 gru_grad_vector.h:148-156（`tIdx==T-1` 读 dhGm，否则 dhPrevWsGm） | BR2_GRADH_SRC_TLAST_DH 510 / TOTHER_DHPREV 495（510−15 条 T=1）✓；`_dh1` 12 条含 T2↔T1 对照（kernel.csv:455 `gru_bw_float32_T2B3I37H43_bias1bf0_dh1` 与 T1 版本）✓ |
| 3 | 层逆序+层间 h 重构 aclnn_gru_backward.cpp:605-621（`for l=numLayers-1..0`）+ GetLayerInput :538-556 | BR3 两标签各 45 行 = L2 用例 45 条 ✓ |
| 4 | 双向 dx Add :618 与 dy Slice :558-576 | BR4 两标签各 113 行 = bidir 113 条 ✓（dy 末维 2H 已核） |
| 5 | fp16 needCast :508-514 / 写回降精度 :578-596 | BR5 两标签各 230 行 = fp16 230 条 ✓ |
| 6 | bias reduce 钳制 gru_grad_tiling.cpp:418-430（DEFAULT_REDUCE_N_LIMIT=128，:38） | BR6_BIAS_REDUCE_128CLAMP 435 行 = hasBias 全体 ✓；跨档专项：H=43(3H=129 最小跨档，经 inherited 52 条 H43 用例)、H=42 对照、85/86/128/129/170/171 专项 14 条 ✓ |
| 7 | D_tile 二次切分 gru_grad_tiling.cpp:128-150（DEFAULT_ELEMENTS_PER_PART=4096，:41；B_tile_max<1 ⇔ D_aligned>4096） | BR7_DTILE_SPLIT 22 行（H=4097/4100/4104）+ NOSPLIT 46 行（H=4095/4096）括弧 ✓ |
| 8 | GetCoreRows 不均分 gru_grad.h:451-468（rem 分支） | BR8_GETCORE_ROWS_UNEVEN 175 行；B∈{31:78, 33:30, 63:29, 65:21, 127:8, 129:9} 全非零 ✓ |
| 9 | batchFirst 仅定长 aclnn_gru_backward.cpp:466-474（`batchFirst && batchSizes==nullptr` 才转置） | BR9_BATCHFIRST_TRANSPOSE 47 + BR9_PACKED_BF_IGNORED 1 = bf1 48 ✓；packed+bf1 探针 `..._bias1bf1_bi1_pk` 形状与 bf0_pk 相同（忽略路径）✓ |
| 10 | hx 必填 + format 白名单 ND/NCL aclnn_gru_backward.cpp:59-75（CheckNotNull(hx)、FORMAT_SUPPORT_LIST） | BR10 510 行；全体 hx=(L·D,B,H) 非空 ✓ |
| 11 | packed 预留分支 | BR11 4 行（§10 声称 4 条 ✓），remark 均含"预留通路/不作为 L2 验收主体"标注 ✓ |

**S2-c 大 shape / 数值因子数量 ✅（数值因子有效性受 ❌-1 影响）**
- 大 shape（category=large）237 条 ∈ [200,300] ✓；H 分布 1024:61 / 2048:48 / 4096:40 / 4097:6 / 4100:10 / 4104:6 / 4095:6 / 512:45 等；T∈{128:72, 256:37, 512:33}；B∈{31,33,63,65,127,128,129} 齐备；双向 30、L2 大 shape 11。
- 数值因子 67 ≥ 60 ✓（b1 10、dh1 12、dy1 6、dz 8、r0/r1/z0/z1 各 4、n1/nm1/h1/hm1/hn1/hnm1 各 1、ovf 3、ovf_ne 1、tin 2、hx1 2、dyl 1）；其中 `_ovf/_ovf_ne` 4 条域未落实（❌-1），实际有效 63，仍满足 ≥60。

**S2-d reduce 跨档取值正确性 ✅**
3H 跨 128 档：H=43→3H=129（LIMIT=128 钳制生效最小档，代码 gru_grad_tiling.cpp:419-423）、H=42→126 对照、85→255、86→258、128→384、129→387、170→510、171→513；H 档取值与 §4/§7 声明一致。

**S2-e T 退化对照 ✅**：T=1（15 条，tIdx==T-1==0 恒读 dh）、T=2（9 条，最小"读 dh / 读 dhPrevWs"双路对照）。

## 3. S3 golden 正确性

**S3-a 与 PR 基线兼容性 ✅**
对基线 diff（tool-output 基线 `gru_grad/golden文件/gru_grad.py`）与现文件逐行 diff：仅 3 处变更——①docstring 判定口径 L0（门 10/2/2）→ L2（门 2.0/1.2/1.2）；②新增 5 行泛化用例集配套声明；③`tolerance` level L0→L2（float16/float32 两处，现文件 :209-212）。`__spec__`、`AclnnGRUBackwardTestSpec.golden`（numpy 逆推）、`GRUBackwardTorch`（`torch._VF.gru` + autograd）、`_gru_bwd_single` 逐函数零改动。与 TEST.md §13 声称完全一致。

**S3-b py_compile ✅**：`python3 -m py_compile` 基线版与现版均通过。

## 4. S4 一致性

**S4-a TEST.md 声称统计 vs 实际 ✅**
§1/§12 全部声称逐项核实一致：总数 510；category inherited 100/mode 88/large 237/numerical 67/reduce-bnd 14/packed 4；dtype 280/230；hasBias 435/75；bidir 397/113；bf 462/48；L 465/45；T 23 档、B 20 档、H 27 档分布；data_factor 20 项分布；branch_tags 16 项按行计数（BR3/BR4/BR5 在产物中为分离双标签，数值 45/45、113/113、230/230 与合并记法一致）。coverage_summary 与 kernel.csv 用例名集合及宽表因子（category/dtype/五因子/TBISH/data_factor/packed）全量一致。

**S4-b 命名规则 ✅（510/510）**
按 §6 骨架+按序后缀（_bi1→_L2→_pk→因子后缀）对全部 510 条反推名称逐一吻合（含 `..._bias1bf0_L2_b1` 后缀顺序、unidir/L1/bf0/normal 不加后缀约定）。

**S4-c L2 超门候选清单 ✅**
基线 `kernel_mare_summary.csv`（PR #357）mare>2.0 恰 **35 条（fp32 27 + fp16 8）**，与 TEST.md §11 声称一致；§11 清单 35 个用例名与基线集合一一对应、数值逐条相符（抽核 6 条：5.169、5.588、4.916、3.581、2.039、2.038，其中 5.169/5.588 两条 L1 门 5.0 已超，与 risk_flag `L1_FAIL(5.0门)` 标记一致）。新增候选 risk_flag=`L2_mare_risk_candidate(...)` 共 131 条、全部 fp32、最小 TB3H=344064>30 万，与 §11 "131 条 large fp32" 声称一致。

**S4-d 继承一致性 ✅**：前 100 行与 PR 基线 kernel.csv 逐字段（逐字节）一致；表头 10 列与基线一致。

## 5. S5 可执行性

**S5-a schema/写法 ✅**：510 行全部 10 列可解析；None 写法（batchSizes/ranges 槽 10）、元组/字典格式与基线同构；用例名唯一、api_name 全为 aclnnGRUBackward。

**S5-b packed 探针 ✅（1 处名称笔误 → ⚠-2）**：4 条（≤5）位于 kernel.csv:508–511，remark 均含"预留通路/支持面待确认；当前仅开放空tensor；不作为 L2 精度验收主体"标注；按预留契约 2D 化（x=(161,37)、dy=(161,134)双向）；batchSizes 数据域实际为 3 条 (1,23) 全域 + 1 条 (23,23) 全满（§10 表述见 LOW-4）。

**S5-c workspace 预算 ⚠**
- fp32：ws_GB 与 §9 公式 `(TS·3H·2+TS·H+TS·I+B·H·2)·4B`（双向×2，GB=10⁹）逐条吻合（偏差≤0.02GB）；单条最大 2.216GB（`gru_bw_float32_T512B33I4096H4096_bias1bf0`）= §9 声称 2.22GB ✓，未超 3.2GB 硬约束。
- **fp16 口径风险**：ws_GB 按 elsize=2 估算（与公式吻合），但 fp16 走 needCast（aclnn_gru_backward.cpp:508-514）内部全 fp32；按 elsize=4 实算最大 `gru_bw_float16_T512B65I4096H4096_bias1bf0` ≈ **4.36GB**，超过 §9 的 fp16≤2.5GB 乃至 fp32≤3.2GB 口径。建议执行前以 GetWorkspaceSize 实测校验 fp16 大 shape 单条真实占用，或在 §9 补充口径说明（⚠-3）。

---

## 设计基准映射核对（6 项要求）

| 设计要求 | TEST.md 承接位置 | 核验结果 |
|-----------|-----------------|------|
| 1. 用例数 500–800 | §1（510 条） | ✓ 510（kernel.csv 511 行含表头） |
| 2. 五因子正交泛化+关键分支锁定 | §4/§5/§12 | ✓ 两态全覆盖+交叉组合非空；反向无 train/hx 因子的说明与接口一致（hx 必填 aclnn:59-75） |
| 3. 大 shape/单轴大值 200–300 | §9 | ✓ 237 条；H{1024,2048,4096,4100…}、B{31,33,63,65,128…}、T{128,256,512}、3H 跨 128 档均落实 |
| 4. 数值因子≥60 | §8 | ✓ 67 条（有效 63：ovf 4 条域未落实 ❌-1） |
| 5. cross_check L2 + packed≤5 不入验收主体 | §3/§10/§11 + golden:209-212 | ✓ L2（mare 2.0/mere 1.2/rmse 1.2，与 golden docstring 一致）；packed 4 条 remark 标注 |
| 6. 11 项分支映射每项≥1 条锁定 | §7 | ✓ 逐项对代码行号核实命中（代表用例名 4 处笔误 ⚠-2，不影响覆盖本身） |

## 用例覆盖核对（关键项）

| spec/基准项 | 期望覆盖 | 实际 | 状态 |
|---------|---------|------|------|
| dtype 组合 fp32/fp16 全链 | 两态非空 | 280/230 | ✓ |
| hasBias / bidir / bf / L 两态 | 两态非空 | 435/75、397/113、462/48、465/45 | ✓ |
| 交叉 bi1∩bf1∩L2、fp16∩bi1∩L2、bias0∩bi1∩L2 | ≥1 | 8 / 11 / 4 | ✓ |
| boundary: D_tile 括弧 H=4095/4096 vs 4097/4100/4104 | 两档均覆盖 | 46 / 22（tag 实测） | ✓ |
| boundary: reduce 3H 跨 128（H=43→129 最小跨档、42 对照） | ≥1 | H43×52（inherited）+ H42×2 对照 + 85~171 专项 12 | ✓ |
| boundary: B 不均分 {31,33,63,65,127,129} | 每档 ≥1 | 78/30/29/21/8/9 | ✓ |
| extreme: 门控端点 r/z/n/hn/h | 每端点 ≥1 | r0/r1/z0/z1 各 4，n/hn/h 各 1+1 | ✓ |
| extreme: fp16 上溢逼近档 `_ovf/_ovf_ne` | 域按 §8 放大 | 4 条存在但域为 normal | ❌（问题 ❌-1） |
| extreme: 梯度退化 dz/dh1/dy1 | ≥1 | 8/12/6（T1↔T2 对照齐备） | ✓ |
| 小值域/大值域 tin/hx1/dyl | ≥1 | 2/2/1 | ✓ |
| packed 预留探针 | ≤5 且标注 | 4 条，remark 全标注 | ✓ |
| determinism/重复执行 | 本场景基准未要求 | 未单列（由 L2 判收口径覆盖） | —（信息项） |

---

## 问题清单

### ❌ 阻塞（须修复后复核）

| # | 条款 | 严重度 | 证据 | 依据 | 修复建议（由 ascendc-ops-tester 执行） |
|---|------|--------|------|------|------|
| 1 | S1-b / S2-c / S4 | HIGH | kernel.csv:485 `gru_bw_float16_T64B31I128H256_bias1bf0_ovf`、:486 `T128B16I256H512_bias1bf0_ovf`、:487 `T32B8I128H256_bias1bf0_bi1_ovf`、:488 `T64B31I128H256_bias1bf0_ovf_ne` — input_data_ranges 实为 x(-1,1)/w(-0.1,0.1)/hx(-0.1,0.1)/dy(-1,1)/dh(-0.1,0.1) | TEST.md §8（TEST.md:143）声明 `_ovf/_ovf_ne`：x∈(-8,8)、w∈(-2,2)、hx∈(-2,2)、dy∈(-32,32)、dh∈(-8,8)（fp16 上溢逼近档，dw_hh ~1e4 逼近 65504） | 推荐：按 §8 声明域改写 4 行 ranges（槽 0/1/2/3/4 及 dparams 镜像槽 13 的 w 位置同步；bias 槽与门控槽不动；`_ovf_ne` 保留 n/h 端点）；或改 TEST.md §8 为实际域并降级该因子定位（削弱设计意图，不推荐）。修复后仅需复核 S1-b 与 §8 一致性 |

### ⚠ 建议（不阻塞，可与 ❌-1 同批处理）

| # | 条款 | 严重度 | 证据 | 依据 | 修复建议 |
|---|------|--------|------|------|---------|
| 2 | S2-b / S5-b | MED | ①§7 BR3 首代表 `gru_bw_float32_T7B3I37H43_bias1bf0_L2` 不存在（T7 锚无 unidir-L2，实际 L2 共 45 条含 T1/T23_b1/T32/T64 等）；②§7 BR6 "129 最小跨档"代表 `gru_bw_float32_T16B5I64H43_bias1bf0` 不存在（reduce-bnd 14 条为 H{42,85,86,128,129,170,171}，H=43 覆盖在 inherited 52 条）；③§7 BR8 `gru_bw_float16_T64B127I256H512_bias1bf0` 实为 float32（kernel.csv:395）；④§7 BR9/§10 `gru_bw_float32_T23B7I37H67_bias1bf1_pk` 实为 `..._bias1bf1_bi1_pk`（kernel.csv:509） | §7（TEST.md:116-126）、§10（TEST.md:171）；分支功能覆盖本身均不受影响 | 更正 §7/§10 具名：BR3 改引 `gru_bw_float32_T1B3I37H43_bias1bf0_L2`（或 T32B7I512H512_bias1bf0_L2）；BR6 改引 inherited `gru_bw_float32_T7B3I37H43_bias1bf0`（或新增 1 条 T16B5I64H43）；BR8 改为 float32；BR11/§10 补 `_bi1` |
| 3 | S5-c | MED | fp16 按 elsize=4 实算最大 4.36GB（`gru_bw_float16_T512B65I4096H4096_bias1bf0`）> §9 fp16≤2.5GB / fp32≤3.2GB 口径；ws_GB 列按 elsize=2 与公式吻合 | §9（TEST.md:152）；needCast aclnn_gru_backward.cpp:508-514 | 执行前以 GetWorkspaceSize 实测 fp16 大 shape 单条占用；或在 §9 补充"fp16 预算按片上 elsize=2 估算、needCast 后内部 fp32，实际以接口返回为准"的口径说明 |

### LOW（记录在案）

| # | 证据 | 说明 |
|---|------|------|
| 1 | coverage_summary.csv：12 条 reduce-bnd 行 `BR6_REDUCE_BOUNDARY_3H_MOD128` 行内重复、4 条 pk 行 `BR11_PACKED_RESERVED` 行内重复（如 `gru_bw_float32_T23B7I37H67_bias1bf0_pk`） | 行级去重后计数（245/4）与 TEST.md §12 一致，属生成瑕疵，建议去重 |
| 2 | TEST.md §12 合并记法 vs 产物分离标签（BR3/BR4/BR5）；§12 未列 BR6_REDUCE_ALIGNED_128(265)/BR6_REDUCE_ALIGNED_128_CTRL(2)/BR7_DTILE_NOSPLIT(46) | 数值一致仅记法差异；§7 文字已述 46 档，建议 §12 补全三类标签 |
| 3 | `_ovf`×3/`_ovf_ne`×1/`_dyl`×1 的 risk_flag 为空，而 §11（TEST.md:203）称 "_dyl/_ovf 探针亦带同类风险" | 建议补 risk 标记或改为定性表述 |
| 4 | §10 称 batchSizes "2 条全域 (1,B)、1 条全满 (B,B)、1 条双向"；实际 rng10 = 3 条 (1,23) 全域 + 1 条 (23,23) 全满（双向探针两条，其一为全域） | 建议按实际构成更正表述；§5.2 "4 锚×2×2×2=48" 字面乘积为 32（实际 48 = 3 组合×L 两态），建议同步修正算式 |
| 5 | 继承 100 行中 bias0 行 precision_tolerances 仅 2 组、新增行恒 3 组（含 dparams P 对） | 基线原样保留所致，ttk 兼容（基线 L0 100/100 PASS 佐证）；建议在 §3 容差规则处注明该差异 |

---

## 给主 Agent 的摘要

- **判定：❌失败（1 项 HIGH），但失败面极小、修复成本低。** 唯一阻塞项：4 条 `_ovf/_ovf_ne` 用例（kernel.csv:485–488）的 `input_data_ranges` 仍为 normal 域，未按 TEST.md §8 的 fp16 上溢逼近域（x(-8,8)/w(-2,2)/hx(-2,2)/dy(-32,32)/dh(-8,8)）落实，"fp16 上溢边界"数值因子设计意图未实现。
- **主体结论全部为正向**：510 条 ∈ [500,800]；前 100 行与 PR #357 基线逐字节一致；五因子两态及关键交叉组合全覆盖；11 项分支映射逐项对照源码行号核实命中（gru_grad_vector.h:148-156、gru_grad_tiling.cpp:41,128-150,418-430、gru_grad.h:451-468、aclnn_gru_backward.cpp:59-75,466-474,508-514,538-596,605-621）；大 shape 237 条、数值因子 67 条（有效 63）；golden 与基线仅 tolerance L0→L2 与注释差异、py_compile 通过；TEST.md §1/§12 全部声称统计与 CSV/coverage_summary 实测一致；L2 超门候选清单（35 条继承 + 131 条 large fp32）与基线 mare 数据逐条相符；packed 4 条探针标注合规。
- **处置建议**：请 ascendc-ops-tester 完成 ❌-1（改 4 行数据域），并顺手处理 ⚠-2（§7/§10 四处具名笔误）与 ⚠-3（fp16 workspace 口径说明/实测）；LOW 项可择机。修复后仅须复核 S1-b 与文档一致性即可转 ✅，无需重跑全量评审。

---

## 复核记录（R1–R6）

| 项 | 内容 |
|----|------|
| 复核对象 | `tests/st/testcases/`：kernel.csv、TEST.md（v1.1）、coverage_summary.csv、golden文件/gru_grad.py |
| 复核场景 | ops-registry-invoke 1.4R 定点复核（只评审、不修改被评审文件；仅向本报告追加本章节） |
| 复核范围 | 仅验证修复闭环（原 ❌-1 及随批 ⚠/LOW 项），不重跑全量评审 |
| 复核方法 | ① 修复前快照逐字节 diff（`kernel_before.csv` 2026-09-03 09:47 / `coverage_before.csv`，评审会话持久化于 /tmp/opencode）② PR #357 基线提取件 `baseline_kernel.csv` 与继承 101 行比对 ③ kernel.csv 第 8 列程序化逐槽解析（ast.literal_eval）④ 全量槽位取值清单反查（510 条 × 4 关键槽）⑤ TEST.md §7/§9/§15 与 CSV 实名互查 ⑥ golden md5 + py_compile |

**状态**: ✅通过

**复核条款**: 6 | 通过: 6 | 发现问题(HIGH): 0 | 需关注(MED): 0 | 观察项(LOW): 1（不阻塞）

### R1 kernel.csv 行 485–488 数据域落实 — ✅

- **逐槽解析（第 8 列，ast.literal_eval）**：4 行均为 slot0 x=(-8,8)、slot2 hx=(-2,2)、slot3 dy=(-32,32)、slot4 dh=(-8,8)；slot1 权重位全为 (-2,2)（单向 4 元素：位 0/1 权重、位 2/3 偏置 (0,0) 不动；双向 8 元素：位 0/1/4/5 权重、位 2/3/6/7 偏置 (0,0)），与 TEST.md §8 逐项一致。
- **镜像槽同步**：slot11（dx 镜像 x）=(-8,8)、slot12（dhPrev 镜像 hx）=(-2,2)、slot13（dparams 镜像 params）与 slot1 逐元素相等（含双向 8 元素行），单向/双向 4 行全部成立。
- **487 行（`..._bi1_ovf`）**：slot1/slot13 均 8 元素，4 个权重位 (-2,2) 同步正确，4 个偏置位 (0,0) 未动；门控槽 5–9 每槽 2 元素（L·D=2）保持 normal 域。
- **488 行（`_ovf_ne`）**：n=(1,1)（slot7）、h=(1,1)（slot9）端点保留；r/z=(0,1)、hn=(-1,1) 未动。
- **其余 9 列未变**：与修复前快照逐列比对，4 行各自**仅第 8 列（input_data_ranges）变化**，其余 9 列逐字节相等；用例名与评审报告 ❌-1 记录逐一吻合（485 `gru_bw_float16_T64B31I128H256_bias1bf0_ovf`、486 `..._T128B16I256H512_bias1bf0_ovf`、487 `..._T32B8I128H256_bias1bf0_bi1_ovf`、488 `..._T64B31I128H256_bias1bf0_ovf_ne`），dtype 均 fp16，remark 保留 v1.0 echo 文案（与 §8 "remark 不回改，以本节为准" 一致）。修复前原值 = 评审报告记录的 normal 域（x(-1,1)/w(-0.1,0.1)/hx(-0.1,0.1)/dy(-1,1)/dh(-0.1,0.1)），逐一确认。

### R2 kernel.csv 整体一致性（除 485–488 外未动）— ✅

- **结构**：511 行（表头 + 510 数据行）不变；全部 510 数据行 10 列可解析；用例名 510 个全唯一；api_name 全为 aclnnGRUBackward。
- **逐字节 diff（修复前快照 vs 当前）**：差异**仅 `485,488c485,488`** 一处，其余 507 行（表头 + 506 数据行）逐字节一致——与修复声明完全相符。
- **继承 100 行与 PR #357 基线**：当前文件前 101 行 = 修复前快照前 101 行（逐字节）；CR 归一化后与 `baseline_kernel.csv`（PR 基线提取件，含 1 行 diff 头 `++ b/gru_grad/测试用例/kernel.csv`）**逐字节一致**（md5 e5a0df7c…，双侧验证）。基线提取件含 CRLF，仓库现文件为 LF，与原评审 S4-d 同口径归一化比对。
- **锚点行号稳定**：:176 `gru_bw_float32_T1B3I37H43_bias1bf0_L2`、:395 `gru_bw_float32_T64B127I256H512_bias1bf0`（float32 实证）、:455 `gru_bw_float32_T2B3I37H43_bias1bf0_dh1`、:509 `gru_bw_float32_T23B7I37H67_bias1bf1_bi1_pk`、packed 4 行仍居 :508–511——与评审报告及 TEST.md §15 记录逐一吻合，无行序漂移。
- **全量取值清单反查（防误伤）**：510 条 × {x, hx, dy, dh} 四槽取值分布 = x{(-1,1):504, (-8,8):4, (-0.01,0.01):2}、hx{(-0.1,0.1):502, (-2,2):4, (-0.01,0.01):2, (-1,1):2}、dy{(-1,1):483, (0,0):20, (-32,32):4, (-0.001,0.001):2, (-100,100):1}、dh{(-0.1,0.1):490, (0,0):14, (-8,8):4, (-0.001,0.001):2}，每个取值均可归因到 §8 具体因子，与 §12 data_factor 计数互推自洽；485–488 之外无任何放大域残留。
- 说明：原评审所用"基线 diff 文件第 3334 行起抽查"的工具产物未持久化于本环境；本次以快照全量逐字节比对替代抽查，覆盖强度高于原方法。

### R3 TEST.md 文档修复 — ✅

- **§7 四处更正与 CSV 一一对应**：BR3 首代表 → `gru_bw_float32_T1B3I37H43_bias1bf0_L2`（存在于 kernel.csv:176）；BR6 → 改引 inherited `gru_bw_float32_T7B3I37H43_bias1bf0`（存在，且 §12 H43:52 与"inherited 共 52 条"互证）；BR8 → `gru_bw_float32_T64B127I256H512_bias1bf0`（存在且实为 float32）；BR9/BR11 → `gru_bw_float32_T23B7I37H67_bias1bf1_bi1_pk`（存在，:509）。§7/§10 全部 36 个具名代表逐一在 CSV 中确认存在；修复前 4 个失实名（`..._bias1bf0_L2` 锚、`T16B5I64H43_bias1bf0`、`float16_T64B127I256H512_bias1bf0`、`..._bias1bf1_pk`）已全部不再出现。
- **§9 新口径块**：TEST.md:156 "fp16 实算口径说明（v1.1 补充）"存在，含峰值用例 `gru_bw_float16_T512B65I4096H4096_bias1bf0` ≈ 4.36GB（该用例在 CSV 中存在）及 GetWorkspaceSize 实测建议。
- **§15 v1.1 修订记录**：存在（TEST.md:255–271），8 条修复条目（❌-1、❌-1 连带、⚠-2、⚠-3、LOW-1…LOW-5）与本复核实测逐项吻合。
- **§8 探针表述替换证伪声明**：§8 `_ovf/_ovf_ne` 行已改为"fp16 上溢行为探针……依赖 cross_check 的 NaN/Inf 位置匹配规则……信息性探针"，并显式记载"v1.0 …经复算证伪，以本描述为准（kernel.csv remark 中该 echo 文案不回改）"；§6 后缀表、§11 风险段同步更新。

### R4 coverage_summary.csv — ✅

- 511 行（表头 + 510 数据行）、16 列；用例名集合与顺序和 kernel.csv 完全一致。
- **branch_tags 行内重复：0 行**（对比修复前快照：恰好 16 行去重 = 12 条 reduce-bnd（:494–499、:502–507）+ 4 条 pk（:508–511），去重前后标签集合不变、无增删）。
- **5 条探针 risk_flag 非空**：`_ovf`×3 + `_ovf_ne`×1 → `L2_mare_risk_probe(ovf_amp:…)`、`_dyl`×1 → `L2_mare_risk_probe(dy_amp:…)`（修复前均为空）。
- 与修复前快照 diff 恰为 21 行（4 risk + 1 risk + 16 dedup），且每行仅 branch_tags/risk_flag 两列（列 13/15）变化，用例名等其余 14 列未动；22 个分支标签行级去重计数与 TEST.md §12 全部一致，`L2_mare_risk_candidate` 131 条与 §11 一致。

### R5 golden 未动 + 可编译 — ✅

- `golden文件/gru_grad.py` md5 = `22af67071aa5ab5c2a63d64ca15ec685`（22af6707 开头，与修复声明一致；文件 mtime 仍为 2026-09-02 16:47）。
- `python3 -m py_compile` 通过。（说明：复核过程中 py_compile 在 golden 目录短暂生成 `__pycache__`，已即时清理；文件本体未动。）

### R6 结论 — 原阻塞项闭合

原 ❌-1（4 条 `_ovf/_ovf_ne` 数据域未按 §8 落实）**已闭合**：kernel.csv 行 485–488 第 8 列逐槽等于 §8 定义、镜像槽同步、双向权重位与 n/h 端点正确、其余 9 列逐字节未变；随批 ⚠-2/⚠-3/LOW×5 修复均实证落实；未引入任何新问题或误伤改动。

**状态**: ✅通过

**摘要**：kernel.csv 仅 485–488 四行第 8 列按 §8 改写（逐槽/镜像/端点全对、507 行逐字节未动、继承 100 行与 PR 基线一致），TEST.md §7/§8/§9/§15 与 coverage_summary 21 行修复全部实证落实，golden 未动且可编译，1.4R 评审阻塞项闭环、转 ✅。

### 观察项（不阻塞，记录在案）

| # | 严重度 | 说明 |
|---|--------|------|
| 1 | LOW | 原评审报告 LOW-5 措辞"继承 bias0 行 precision_tolerances **仅 2 组**"与实测不符：修复前快照即显示继承 bias0 行为 3 顶层组（dx 对/dhPrev 对/dparams 2 对），"仅 2"实为"dparams 组内 2 对"（TEST.md §3 v1.1 的表述"dparams 容差仅 2 对"与数据相符，且其"新增行恒 3 组"分句亦属实）。属原报告口径不精确，非数据变更；如需更严谨，可将 §3 差异说明收紧为"dparams 对数随 P=(hasBias?4:2)·L·D 取 2/4/8…，继承行不豁免"。不影响本次复核结论。 |
