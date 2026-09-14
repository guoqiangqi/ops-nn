# aclnnGRUBackward 泛化 ttk 测试用例集 — 测试设计（TEST.md）

| 版本 | 说明 | 日期 |
|------|------|------|
| v1.0 | 基于 PR #357 基线（100 条）扩展为泛化用例集；精度口径由 cross_check L0/L1 调整为 **L2**；分支映射对齐 `rnn/gru_grad` 当前源码（pr-8945-new A5 使能基线） | 2026-09-02 |
| v1.1 | 按 1.4R 评审意见（TEST_REVIEW.md，2026-09-03）修复：❌-1 阻塞项（4 条 `_ovf/_ovf_ne` 数据域落实）、⚠-2（§7/§10 具名代表用例 4 处更正）、⚠-3（§9 fp16 workspace 实算口径）、LOW×5；详见文末「修订记录」 | 2026-09-03 |

## 1. 概述与交付物

本设计为 GRU 反向算子 `aclnnGRUBackward` 生成泛化 ttk 测试用例集，覆盖：模式轴正交泛化（dtype × hasBias × bidirection × batchFirst × numLayers）、大 shape/单轴大值、数值因子（梯度退化/门控域端点/幅值边界）、bias reduce 跨 128 边界、D_tile 二次切分、T=1/T=2 时间逆序退化对照、packed 预留通路探针。

**交付物**（本目录 `tests/st/testcases/`）：

| 文件 | 说明 |
|------|------|
| `kernel.csv` | **510 条**完整用例（保留 PR 原 10 列 schema：`testcase_name, api_name, tensor_view_shapes, tensor_dtypes, attributes, output_tensor_indexes, scalar_dtypes, precision_tolerances, input_data_ranges, remark`） |
| `TEST.md` | 本文档 |
| `golden文件/gru_grad.py` | golden 插件：与 PR 版本逐函数兼容（numpy 反向展开 + torch autograd 三方），仅 `tolerance` level 由 L0 改为 **L2** |
| `coverage_summary.csv` | 逐用例因子宽表（category/dtype/五因子/TBISH/data_factor/packed/branch_tags/ws_GB/risk_flag） |

**用例总数：510 条**（继承 100 + 模式轴 88 + 大 shape 237 + 数值因子 67 + reduce 边界 14 + packed 探针 4；生成去重跳过 4 条与既有网格重合的组合）。

执行命令（与 PR 基线同口径）：

```bash
python3 -u -m ttk kernel -i tests/st/testcases/kernel.csv -o kernel_result.csv \
  --plugin tests/st/testcases/golden文件/gru_grad.py --compare cross_check \
  --xpu-perf --single-log --no-memory-check --process-count 1 --proc-timeout 600 --npu-timeout 60000
```

## 2. 与 PR #357 基线 100 条的继承关系

- 基线 `gru_grad/测试用例/kernel.csv` 的 **100 条 shape 泛化用例**（25 个 shape × bias{0,1} × dtype{fp32,fp16}，全部 unidir/seqFirst/L1）**原样继承**为本集前 100 行：名称、槽位、数据域、remark 完全不变（生成器已做逐字段重建比对，与基线 diff 逐字节一致）。
- 继承子集的角色：作为回归锚（L0 口径 100/100 PASS 的历史基线），并继续承担 shape 泛化（奇数 I/H、B=1、B=17、T=48 等长尾）覆盖。
- 变更点仅在**判定口径**：golden tolerance level L0 → L2（见 §9 风险说明，L2 下部分继承用例 mare 比值预计超门，已逐条列出）。
- 基线的 13 条"模式轴泛化"用例（多层/双向/batchFirst 首轮探路）在本集中被 §5 的系统性正交扩展（88 条）取代并超额覆盖。

## 3. 接口契约与槽位自洽规则

接口：`aclnnGRUBackwardGetWorkspaceSize(input, params, hx, dy, dh, r, z, n, hn, h, batchSizesOptional, hasBias, numLayers, bidirection, batchFirst, dxOut, dhPrevOut, dparamsOut, ...)`（`docs/aclnnGRUBackward.md`；hx 为必填入参，与前向 ACLNN GRU 的差异点之一；format 白名单 ND/NCL，ttk 数据通路固定 ND）。

kernel.csv 14 个槽位（0 基）：

| 槽 | 张量 | 形状规则 |
|----|------|---------|
| 0 | x（input） | 定长 `(T,B,I)`；batchFirst=1 时 `(B,T,I)`；packed 探针 `(T·B,I)` |
| 1 | params（list） | 长度 `P=(hasBias?4:2)·L·D`；逐层×方向排布：`w_ih(3H,cur_in)`（首层 cur_in=I，其后 D·H）、`w_hh(3H,H)`、bias 时 `b_ih(3H,)`、`b_hh(3H,)` |
| 2 | hx（必填） | `(L·D,B,H)` |
| 3 | dy | 定长 `(T,B,D·H)`；batchFirst=1 时 `(B,T,D·H)`；packed 探针 `(T·B,D·H)`；双向沿末维按前后向排布 |
| 4 | dh | `(L·D,B,H)` |
| 5–9 | r/z/n/hn/h（list） | 各长 `L·D`，元素 `(T,B,H)`（**不随 batchFirst 变**）；packed 探针 `(T·B,H)` |
| 10 | batchSizes | 定长 `None`（当前仅开放空 tensor）；packed 探针 `(T,)`/int64 |
| 11 | dx（出） | 与 x 同形 |
| 12 | dhPrev（出） | `(L·D,B,H)` |
| 13 | dparams（list，出） | 形状/排布与 params 完全一致（长度 P） |

- `output_tensor_indexes` 恒为 `(11, 12, 13)`（dx / dhPrev / dparams）；`scalar_dtypes` 恒 `()`。
- **槽位自洽校验**：生成器对全部 510 条逐条校验（§3 规则 + w_ih 行数链 (3H,I)→(3H,D·H) + dparams 长度组合 = hasBias?(bidir?8:4):(bidir?4:2) × L + 门控 (T,B,H) 五组 × L·D + dh=(L·D,B,H) + dx 与 x 同形 + dy 末维=D·H）。
- 精度容差列沿用基线风格：fp32 `((0.002,0.002), (0.002,0.002), (…P 组))`、fp16 `((0.05,0.003), (0.05,0.003), (…P 组))`（预筛容差，非正式验收口径）；正式判定以 golden 插件 `tolerance`（cross_check **L2**）为准。
- **继承行容差组数差异说明**：继承 100 行中 bias0 行（P=2）的 dparams 容差仅 2 对、新增行恒为 3 组（dx 对 / dhPrev 对 / dparams P 对）——系 PR 基线原样保留所致，ttk 兼容（基线 L0 口径 100/100 PASS 历史佐证）。

## 4. 因子定义与取值域

| 因子 | 取值域 | 说明 |
|------|--------|------|
| dtype | float32 / float16 | fp16 走 needCast 全链升精度（aclnn_gru_backward.cpp:511-514）与写回降精度（582-593） |
| hasBias | 0 / 1 | 1 时 params/dparams 含 b_ih/b_hh（基线数据恒零域，本集新增非零域 `_b1`） |
| bidirection | 0 / 1 | 1=双向：dy 特征维 Slice（562-576）、dx Add 累加（617） |
| batchFirst | 0 / 1 | 仅定长生效（468：batchSizes 非空时静默忽略）；x/dy/dx 槽位形状随动 |
| numLayers | 1 / 2 | 2 触发层逆序反传与层间前向 h 重构输入（541-553）；接口约束 L≥3 可能超时，故不取 3 |
| T（时间步） | 1 / 2 / 7~64 / 128 / 256 / 512 | 1=逆序退化；2=最小"读 dh / 读 dhPrevWs"对照 |
| B（batch） | 1 / 2 / 3 / 5 / 7 / 8 / 10 / 11 / 13 / 16 / 17 / 31 / 33 / 63 / 65 / 127 / 128 / 129 | 31/33/63/65/127/129 专门对齐 GetCoreRows 不均分（gru_grad.h:451-468） |
| I（input size） | 7 / 8 / 9 / 15 / 16 / 17 / 23 / 24 / 25 / 37 / 51 / 64 / 67 / 83 / 96 / 97 / 100 / 128 / 160 / 200 / 256 / 384 / 1024 / 2048 / 4096 等 | 8±1 / 16±1 对齐边界 |
| H（hidden） | 42 / 43 / 57 / 64 / 67 / 73 / 85 / 86 / 89 / 103 / 128 / 129 / 170 / 171 / 192 / 200 / 256 / 320 / 400 / 512 / 1024 / 2048 / 4095 / 4096 / 4097 / 4100 / 4104 | 3H 跨 128 边界（42 对照 / 43=3H129 最小跨档 / 85,86,128,129,170,171）；H=4095/4096（D_tile 不切分档）/ 4097 / 4100 / 4104（D_aligned>4096 触发二次切分，gru_grad_tiling.cpp:143-150） |
| 数据因子 data_factor | normal / b1 / dz / dh1 / dy1 / r0 / r1 / z0 / z1 / n1 / nm1 / h1 / hm1 / hn1 / hnm1 / ovf / ovf_ne / tin / hx1 / dyl | 见 §8 |

数据域约定（沿基线）：x∈(-1,1)、w∈(-0.1,0.1)、bias∈(0,0)（基线）或 (-0.1,0.1)（`_b1`）、hx∈(-0.1,0.1)、dy∈(-1,1)、dh∈(-0.1,0.1)、**门控中间量域：r,z∈(0,1) sigmoid 域、n,hn,h∈(-1,1) tanh/线性域**；输出槽 dx/dhPrev/dparams 域为占位（沿基线镜像输入域）。

## 5. 正交组合策略

反向无 train 开关、hx 必填，故无 hx 存在性因子；以 **dtype × hasBias × bidirection × batchFirst × numLayers** 五因子做 pairwise + 关键组合：

1. **继承锚（100）**：fp32/fp16 × bias{0,1} × (unidir, bf0, L1) 全组合（基线原样）。
2. **模式轴扩展（88）**：4 个锚 shape（T7B3I37H43 / T23B7I37H67 / T16B4I128H256 / T11B17I67H89）× dtype2 × bias1 × 6 组 (bi,bf,L) 组合 {(1,0,1),(1,0,2),(1,1,1),(1,1,2),(0,1,1),(0,1,2)} = 48；锚 A1/A2 × bias0 × 4 组合 = 16；T=1/T=2 退化组合 18；双向中大 shape + bf1 补充 6。
   - 覆盖矩阵：bidirection 两态 × batchFirst 两态 × L 两态 × dtype 两态 × bias 两态均有非空交集（bf1∩bi1∩L2∩fp16 组合示例：`gru_bw_float16_T23B7I37H67_bias1bf1_bi1_L2`）。
3. **大 shape（237）**：以 unidir/bias1 为主体网格（H×T×B），叠加双向 30 条、L2 11 条、bias0 若干（§7）。
4. **数值因子（67）**：在 N1=(T23B7I37H67)/N2=(T16B4I128H256) 锚上叠加 dtype × bidir 两态（§8）。
5. **reduce 边界（14）** + **packed 探针（4）**。

## 6. 命名规则

基线骨架：`gru_bw_{dtype}_T{T}B{B}I{I}H{H}_bias{0|1}bf{0|1}`，追加后缀（按序）：

| 后缀 | 含义 |
|------|------|
| `_bi1` | bidirection=True（unidir 不加） |
| `_L2` | numLayers=2（L1 不加） |
| `_pk` | packed 探针（batchSizes 非空） |
| `_b1` | bias 数据非零域（hasBias=1 且 b∈(-0.1,0.1)） |
| `_dz` | dy/dh 全零（梯度零退化） |
| `_dh1` | dy 全零、dh 非零（梯度仅自 t=T-1 经 dh 注入；"dy 仅末步非零"的等价表达，见 §8 注） |
| `_dy1` | dh 全零、dy 非零（"仅 dy 提供梯度"） |
| `_r0/_r1/_z0/_z1` | r 或 z 门控取域端点 0/1 |
| `_n1/_nm1` | n 取 +1 / -1 |
| `_h1/_hm1` | h 取 +1 / -1 |
| `_hn1/_hnm1` | hn 取 +1 / -1 |
| `_ovf/_ovf_ne` | fp16 幅值放大上溢行为探针（/叠加 n、h 端点） |
| `_tin` | 极小值域（小值域计数比路径） |
| `_hx1` | hx 大值域 (-1,1) |
| `_dyl` | dy 大值域 (-100,100)（mare 风险探针） |

remark 列 = 基线式 echo（`T{t}B{b}I{i}H{h}_{dtype}_bias{b}_bf{f}[_bi1][_L2][_因子]`）+ `;` 分隔的补充说明（分支锁定意图 / 预留通路声明）。

## 7. 分支场景 → 用例映射表（全覆盖）

| # | 分支场景（file:line，`ops-nn/rnn/gru_grad/`） | 锁定方式 | 代表用例（覆盖条数） |
|---|------|----------|----------------------|
| 1 | 时间步逆序 tIdx=T-1→0 递减（gru_grad.h:90）；T=1 退化 | 全部用例走逆序主循环；T=1 单独锁定 | 全体 510 条；T=1：`gru_bw_float32_T1B3I37H43_bias1bf0`、`gru_bw_float32_T1B5I37H43_bias1bf1_bi1`、`gru_bw_float32_T1B3I37H43_bias1bf0_bi1_L2` 等（15 条） |
| 2 | grad_h 来源切换：tIdx==T-1 读 dh、其余读 dhPrevWs（gru_grad_vector.h:149-153） | T=1 vs T>1 对照 + `_dh1` 单源锁定（dy 全零时若 t=T-1 误读全零 dhPrevWs 则输出全零，与 golden 非零 dhPrev 直接判异） | `gru_bw_float32_T2B3I37H43_bias1bf0_dh1` ↔ `gru_bw_float32_T1B3I37H43_bias1bf0_dh1`、`gru_bw_float16_T23B7I37H67_bias1bf0_dh1`、`gru_bw_float32_T16B4I128H256_bias1bf0_bi1_dh1`（dh1 共 12 条；dy1/dz 对照 14 条） |
| 3 | 层逆序反传 L-1..0、层间用前向 h 重构输入（aclnn_gru_backward.cpp:541-553） | L=2 用例（含 bidir 时 concat fwd/bwd h） | `gru_bw_float32_T1B3I37H43_bias1bf0_L2`、`gru_bw_float32_T23B7I37H67_bias1bf1_bi1_L2`、`gru_bw_float32_T64B31I1024H1024_bias1bf0_L2`、`gru_bw_float32_T32B7I256H512_bias1bf0_bi1_L2`（45 条） |
| 4 | 双向 dx Add 累加（aclnn_gru_backward.cpp:617）与双向 dy 特征维 Slice（562-576） | bidir 用例（dy 槽末维=2H） | `gru_bw_float32_T7B3I37H43_bias1bf0_bi1`、`gru_bw_float32_T32B8I256H512_bias1bf0_bi1`、`gru_bw_float32_T32B16I4100H4100_bias1bf0_bi1`（113 条） |
| 5 | fp16 needCast 全链升精度（511-514）与写回降精度（582-593） | 全部 fp16 用例 | `gru_bw_float16_T7B3I37H43_bias1bf0`、`gru_bw_float16_T32B8I256H512_bias1bf0_bi1`（230 条） |
| 6 | bias 梯度 reduce：baseReduceN≤128 钳制（gru_grad_tiling.cpp:418-430，LIMIT=128）、逐行累加（gru_grad_vector.h:429-455）；3H 跨 128 边界 | H=43(3H129)/85/86/128/129/170/171 边界档 + H=42 对照；基线 H=43 继承 | inherited `gru_bw_float32_T7B3I37H43_bias1bf0`（H=43→3H=129 最小跨档，inherited 共 52 条 H43 用例）、专项 `gru_bw_float32_T16B5I64H85_bias1bf0`、`gru_bw_float32_T16B5I64H42_bias1bf0`（对照）、`gru_bw_float16_T16B5I64H171_bias1bf0`（14 条专项 + 全体 hasBias 用例 435 条走 reduce 路径） |
| 7 | H>4096 → D_tile 二次切分（gru_grad_tiling.cpp:143-150，elementsPerPart=4096） | H=4095/4096（不切分档）vs 4097/4100/4104（切分档）括弧 | `gru_bw_float32_T64B31I4097H4097_bias1bf0`、`gru_bw_float32_T32B16I4100H4100_bias1bf0_bi1`、`gru_bw_float16_T128B31I4104H4104_bias1bf0`（切分 22 条；4095/4096 档 46 条） |
| 8 | B 不均分 3 向负载 GetCoreRows（gru_grad.h:451-468） | B∈{31,33,63,65,127,129} 对齐 40/48/50 核典型余数 | `gru_bw_float32_T16B31I128H256_bias1bf0`、`gru_bw_float32_T32B63I256H512_bias1bf0`、`gru_bw_float32_T64B127I256H512_bias1bf0`、`gru_bw_float32_T128B129I256H1024_bias1bf0`（175 条带 BR8 标签） |
| 9 | batchFirst 仅定长生效、packed 下静默忽略（aclnn_gru_backward.cpp:468） | bf1 定长用例（x/dy/dx 为 (B,T,·)）；packed+bf1 探针验证忽略路径 | `gru_bw_float32_T23B7I37H67_bias1bf1_bi1_L2`、`gru_bw_float16_T16B4I128H256_bias1bf1`、`gru_bw_float32_T40B10I160H320_bias1bf1_L2`（48 条）；packed bf1：`gru_bw_float32_T23B7I37H67_bias1bf1_bi1_pk` |
| 10 | hx 必填（与前向差异）、format 白名单 ND/NCL（aclnn_gru_backward.cpp:59-68,75） | 全部用例 hx 槽位必填且非空（(L·D,B,H)）；ttk 通路固定 ND（NCL 为 API 层白名单，由接口契约声明覆盖） | 全体 510 条（BR10 标签）；`_hx1` 大值域补充：`gru_bw_float32_T23B7I37H67_bias1bf0_hx1` |
| 11 | 反向 packed（batchSizes 非空）为预留分支（当前仅开放空 tensor；h_prev 混合搬运 gru_grad_vector.h:104-131 等属预留代码） | ≤5 条探针，remark 标注，不作 L2 验收主体 | `gru_bw_float32_T23B7I37H67_bias1bf0_pk`、`gru_bw_float32_T23B7I37H67_bias1bf1_bi1_pk`、`gru_bw_float16_T23B7I37H67_bias1bf0_pk`、`gru_bw_float16_T23B7I37H67_bias1bf0_bi1_pk`（4 条，见 §10） |

> 每 1 条 dy-only/dh-only 组合同时覆盖"grad_h = dy[t] + dh_next 合成"的两路注入；门控端点用例（22 条）进一步锁定 r(1-r)、z(1-z)、(1-n²)、hn·r 耦合项与 h_prev 取值的分支行为。

## 8. 数值因子清单（67 条）

| 因子 | 数据域变更 | 设计意图 | 规模 |
|------|-----------|----------|------|
| `_b1` | b_ih/b_hh∈(-0.1,0.1)（基线恒 (0,0)） | 偏置非零下 bias 梯度 reduce 数值有效性（基线 db 恒零） | 10 |
| `_dz` | dy=(0,0)、dh=(0,0) | 梯度零退化：全输出恒零的精确对拍 | 8 |
| `_dh1` | dy=(0,0)、dh∈(-0.1,0.1) | grad_h 来源切换锁定（dh 仅在 tIdx==T-1 被消费；T1/T2 对照）。注："dy 仅末步非零"与"dh 单源注入"的注入点同为 t=T-1，等价锁定该分支；per-element 屏蔽不在 range 表达能力内，若框架支持数据覆写可叠加 | 12 |
| `_dy1` | dy∈(-1,1)、dh=(0,0) | 仅 dy 提供梯度（t=T-1 无 dh 贡献，其余步纯递推） | 6 |
| `_r0/_r1` | r=(0,0) / (1,1) | 重置门端点：d_gh 第三块 = d_i_new·r 归零 / 满幅 | 8 |
| `_z0/_z1` | z=(0,0) / (1,1) | 更新门端点：dh_prev_from_h=grad_h·z、dn=grad_h·(1-z) 归零/满幅（z1 时 dx/dw_ih 恒零） | 8 |
| `_n1/_nm1` | n=(1,1) / (-1,-1) | 候选态端点：d_i_new=dn·(1-n²)→0 | 2 |
| `_h1/_hm1` | h=(1,1) / (-1,-1) | 前向 h（h_prev）端点：dz_raw=grad_h·(hp-n) | 2 |
| `_hn1/_hnm1` | hn=(1,1) / (-1,-1) | 候选态中间量端点：d_reset=d_i_new·hn·r(1-r) | 2 |
| `_ovf/_ovf_ne` | fp16：x∈(-8,8)、w∈(-2,2)、hx∈(-2,2)、dy∈(-32,32)、dh∈(-8,8) | fp16 上溢行为探针：放大域下 w∈(-2,2) 使时间逆推每步增益达数倍，dh/dw 在后段深度溢出（忠实复算实测 OV1 输出量级 ~1e48、OV2 ~1e114，fp32 内部计算即 inf，远超 fp16 上限 65504）。判定依赖 cross_check 的 NaN/Inf 位置匹配规则——NPU 与 golden 同为 fp32 内部计算、同源同量化输入，溢出位置预期一致；若 inf/nan 位置失配判 FAIL 并回溯域设计。定位为**信息性探针**（risk_flag=`L2_mare_risk_probe(ovf_amp)`），不作为 mare/mere/rmse 精度结论主体。v1.0 本行"dw_hh 量级 ~1e4 逼近 65504 但不溢出"的预期经复算证伪，以本描述为准（kernel.csv remark 中该 echo 文案不回改，以本节为准） | 4 |
| `_tin` | x,w,hx∈(-0.01,0.01)、dy,dh∈(-0.001,0.001) | 极小值域：走 cross_check 小值域计数比判定路径 | 2 |
| `_hx1` | hx∈(-1,1) | hx 大值域 | 2 |
| `_dyl` | dy∈(-100,100) | dy 幅值放大：mare 近零元素比值敏感风险探针 | 1 |

数值因子分布：N1/N2 锚 × dtype 两态 × bidir 两态（gate/bias/梯度类），L2 组合（`_b1`），T1/T2 对照（`_dh1/_dy1`），OV1/OV2/OV3（`_ovf`）。

## 9. 大 shape 清单与 workspace 预算（237 条）

估算公式（任务口径）：`workspace ≈ (TS·3H·2 + TS·H + TS·I + B·H·2)·elsize` 字节，TS=T·B，双向 ×2（多层顺序复用，不随 L 增长）。预算硬约束：fp32 ≤3.2GB、fp16 ≤2.5GB（生成器逐条校验），全集单条最大 **2.22GB**（`gru_bw_float32_T512B33I4096H4096_bias1bf0`），总量 ≈92GB（单卡分批执行）。

> **fp16 实算口径说明（v1.1 补充）**：上表 `ws_GB`（coverage_summary 同列）按器件 dtype elsize=2 估算（与公式一致）；但 fp16 走 needCast（aclnn_gru_backward.cpp:508-514）后**内部全链按 fp32（elsize=4）实算**，按 elsize=4 折算单条最大为 `gru_bw_float16_T512B65I4096H4096_bias1bf0` ≈ **4.36GB**，超出 fp16≤2.5GB / fp32≤3.2GB 的估算口径。fp16 大 shape 用例执行前建议先经 `aclnnGRUBackwardGetWorkspaceSize` 实测单条真实占用再申请显存（估算式不含框架侧中间 Cast 张量，仅作设计期预算参考）。

| 组 | 内容 | 条数 |
|----|------|------|
| C1/C2 | H{1024,2048,4096} × T{128,256,512} × B{31,33,63,65,128} 网格（I=H），fp32/fp16 各按预算过滤 | ~85 |
| C3 | H 边界档 {4095,4096,4097,4100,4104} × (T,B)∈{(64,31),(128,31),(128,33)} × dtype2 | 30 |
| C4 | 双向大 shape：H{1024,2048} × T{64,128} × B{31,63} × dtype2（bias1）+ bias0 补充 | 20 |
| C5 | I 对齐边界 {7,9,15,17} × H{1024,2048,4096} × (T,B) 两档（fp32 为主 + fp16 补充） | 27 |
| C6 | B 不均分 {31,33,63,65,127,129} × (T,H,I) 两档 × dtype2 | 24 |
| C7 | T 单轴大 {128,256,512} × B{1,3} × (H,I) 两档 × dtype2 | 24 |
| C8 | T·B 大：B{127,128,129} × T{64,128} × H{512,1024}（fp32 为主 + fp16 补充） | 13 |
| C9 | L2 大 shape：H{512,1024} × (T,B) 两档 × dtype2 + 双向 L2 补充 | 11 |
| C10 | 双向 × H 边界 {4096,4100} × (T,B) 两档 × dtype2 | 8 |

大 shape 组分布：H∈{1024:61, 2048:48, 4096:40, 4097:6, 4100:10, 4104:6, 4095:6, 512:36, 256:24}；双向 30 条、L2 11 条；workspace Top：2.22GB(T512B33I4096H4096 fp32)、2.18GB(T256B65I4096H4096 fp32 / T512B65I2048H2048 fp32)、2.15GB(T128B128I4096H4096 fp32) 等。

## 10. packed 预留通路说明

- 接口文档（`docs/aclnnGRUBackward.md` batchSizesOptional 行）声明**当前仅支持传入空 tensor**；反向 packed（batchSizes 非空）属预留分支：不定长 dy 2D 切分（aclnn_gru_backward.cpp:562-576 的 batchSizes 路径）、h_prev 混合搬运（gru_grad_vector.h:104-131）等代码尚未承诺开放。
- 本集保留 **4 条 packed 探针**（≤5）：定长 N1 形状按预留契约改 2D（x=(T·B,I)、dy=(T·B,D·H)、门控 (T·B,H)）、batchSizes=(T,)/int64（**3 条全域 (1,B) + 1 条全满 (B,B)；双向探针 2 条，其中全满 1 条（`..._bias1bf1_bi1_pk`）、全域 1 条（`..._bias1bf0_bi1_pk`）**），命名加 `_pk`，remark 标注 **"预留通路/支持面待确认；当前仅开放空tensor；golden 未支持 packed，不作为 L2 精度验收主体"**。
- golden 插件主体（batchSizes=None）与 PR 版本逐函数一致，不支持 packed——探针用例的预期结果是暴露支持面现状（拒绝/异常/结果不保证），不参与 L2 通过率统计。

## 11. 精度标准与 L2 风险说明

**判定口径**：`golden文件/gru_grad.py` 中 `tolerance = {"float16"/"float32": {"standard": "cross_check", "level": "L2"}}`——大值域（|g|≥small_value=6.1e-5）三方比值门 **mare_ratio≤2.0 / mere_ratio≤2.0→1.2 / rmse_ratio≤1.2**，小值域绝对误差计数比 ≤2（门限与 ttk cross_check 2.1 L2 预设一致）。CSV 内 `precision_tolerances` 沿用基线预筛容差（fp32 (0.002,0.002)、fp16 (0.05,0.003)），不覆盖 L2 判定。

**风险定性（沿基线测试报告结论）**：mare 为逐输出**最大**相对误差比值，由 w_hh（dw_hh=Σ_K d_gh·h_prev，K=T·B）近零元素的分母敏感性主导；基线 L1（mare 门 5.0）下已有 2 条 fp32 用例超门（5.169 / 5.588），mere/rmse 比值 ≤0.033/0.020，定性为**口径敏感而非计算缺陷**（PR #357 gru_grad 测试报告 2026-09-01 wave1 B 记录）。L2 mare 门收紧至 2.0 后超门面扩大。

**预期超门候选清单（继承用例，基线 mare>2.0，共 35 条：fp32 27 + fp16 8）**：

| 用例 | 基线 mare | 用例 | 基线 mare |
|------|-----------|------|-----------|
| gru_bw_float32_T40B10I160H320_bias1bf0 | **5.169**（L1 门 5.0 已超） | gru_bw_float32_T11B5I51H57_bias1bf0 | **5.588**（L1 门 5.0 已超） |
| gru_bw_float32_T37B7I83H57_bias1bf0 | 4.916 | gru_bw_float32_T11B17I67H89_bias0bf0 | 4.087 |
| gru_bw_float32_T16B8I100H200_bias0bf0 | 3.863 | gru_bw_float32_T8B1I64H128_bias0bf0 | 3.816 |
| gru_bw_float32_T17B3I83H89_bias0bf0 | 3.646 | gru_bw_float32_T43B11I37H103_bias0bf0 | 3.357 |
| gru_bw_float32_T16B1I96H192_bias1bf0 | 3.313 | gru_bw_float32_T23B7I37H67_bias1bf0 | 3.322 |
| gru_bw_float32_T8B1I64H128_bias1bf0 | 3.010 | gru_bw_float32_T16B1I96H192_bias0bf0 | 3.028 |
| gru_bw_float32_T16B16I128H128_bias0bf0 | 2.967 | gru_bw_float32_T31B5I67H43_bias1bf0 | 2.773 |
| gru_bw_float32_T16B8I100H200_bias1bf0 | 2.729 | gru_bw_float32_T32B4I256H256_bias0bf0 | 2.786 |
| gru_bw_float32_T32B8I256H512_bias1bf0 | 2.887 | gru_bw_float32_T32B2I200H400_bias0bf0 | 2.537 |
| gru_bw_float32_T32B2I200H400_bias1bf0 | 2.417 | gru_bw_float32_T16B16I128H128_bias1bf0 | 2.518 |
| gru_bw_float32_T31B5I67H43_bias0bf0 | 2.357 | gru_bw_float32_T24B6I96H192_bias0bf0 | 2.263 |
| gru_bw_float32_T41B3I97H73_bias1bf0 | 2.248 | gru_bw_float32_T41B3I97H73_bias0bf0 | 2.186 |
| gru_bw_float32_T7B13I51H67_bias1bf0 | 2.186 | gru_bw_float32_T23B7I37H67_bias0bf0 | 2.211 |
| gru_bw_float32_T32B8I256H512_bias0bf0 | 2.038 | gru_bw_float16_T32B8I256H512_bias1bf0 | 3.581 |
| gru_bw_float16_T40B10I160H320_bias0bf0 | 3.691 | gru_bw_float16_T48B4I384H192_bias0bf0 | 2.835 |
| gru_bw_float16_T32B2I200H400_bias0bf0 | 2.582 | gru_bw_float16_T32B2I200H400_bias1bf0 | 2.294 |
| gru_bw_float16_T32B4I256H256_bias1bf0 | 2.312 | gru_bw_float16_T24B6I96H192_bias1bf0 | 2.152 |
| gru_bw_float16_T24B6I96H192_bias0bf0 | 2.039 | | |

**新增大 shape 候选**：large 组 fp32 且 K 相关规模大（T·B·3H≥30 万）的 131 条已在 `coverage_summary.csv.risk_flag` 标记 `L2_mare_risk_candidate`（保守标记；mare 由单点近零元素主导， mere/rmse 均值类指标预计仍远低于 1.2 门，参考基线 fp32 mere≤0.038 / rmse≤0.020）。幅值放大探针 `_ovf`×3 / `_ovf_ne`×1 / `_dyl`×1 亦带同类风险，v1.1 起已在 coverage_summary.risk_flag 标注 `L2_mare_risk_probe(ovf_amp / dy_amp)`；其中 `_ovf/_ovf_ne` 经 v1.1 忠实复算为深度溢出（见 §8），按信息性探针定位、依赖 NaN/Inf 位置匹配规则判定。

**处置建议**（供验收评审决策，不在本集内自动执行）：
1. L2 全量判收时，上述候选若 mare 超门但 mere/rmse（均值类）在限内且 small 计数比 ≤2，按基线先例定性为"近零元素比值敏感"，出具豁免清单而非算子缺陷单；
2. 或对 dparams(w_hh) 输出采用"mare 单点豁免 + mere/rmse L2 收紧"的组合判收；
3. 回归底线：继承 100 条在 L0 口径必须 100/100（基线已证），防止口径调整掩盖真实退化。

## 12. 按因子分布统计（510 条）

| 维度 | 分布 |
|------|------|
| category | inherited 100 / mode 88 / large 237 / numerical 67 / reduce-bnd 14 / packed 4 |
| dtype | float32 280 / float16 230 |
| hasBias | 1: 435 / 0: 75 |
| bidirection | 0: 397 / 1: 113 |
| batchFirst | 0: 462 / 1: 48 |
| numLayers | 1: 465 / 2: 45 |
| T | 1:15, 2:9, 7:28, 8:8, 11:20, 13:4, 16:68, 17:4, 19:4, 23:71, 24:4, 29:4, 31:4, 32:51, 37:4, 40:6, 41:4, 43:4, 48:4, 64:52, 128:72, 256:37, 512:33 |
| B | 1:20, 2:4, 3:70, 4:38, 5:28, 6:4, 7:97, 8:17, 10:6, 11:4, 13:4, 16:9, 17:16, 31:78, 33:30, 63:29, 65:21, 127:8, 128:18, 129:9 |
| H | 42:2, 43:52, 57:8, 64:4, 67:75, 73:8, 85:2, 86:2, 89:24, 103:8, 128:10, 129:2, 170:2, 171:2, 192:12, 200:4, 256:61, 320:6, 400:4, 512:45, 1024:61, 2048:48, 4095:6, 4096:40, 4097:6, 4100:10, 4104:6 |
| data_factor | normal 443 / b1 10 / dh1 12 / dy1 6 / dz 8 / r0 4 / r1 4 / z0 4 / z1 4 / n1 1 / nm1 1 / h1 1 / hm1 1 / hn1 1 / hnm1 1 / ovf 3 / ovf_ne 1 / tin 2 / hx1 2 / dyl 1 |
| packed | 4 |
| 分支标签（coverage_summary.branch_tags，行级去重后计数；BR3/BR4/BR5 各为分离双标签） | BR1_TIME_REVERSE 510 / BR1_T1_DEGENERATE 15 / BR2_GRADH_SRC_TLAST_DH 510 / BR2_GRADH_SRC_TOTHER_DHPREV 495 / BR2_LOCK_DH_SOURCE 12 / BR3_LAYER_REVERSE 45 / BR3_LAYER_INPUT_FROM_H 45 / BR4_BIDIR_DX_ADD 113 / BR4_BIDIR_DY_SLICE 113 / BR5_FP16_NEEDCAST 230 / BR5_FP16_WRITEBACK_CAST 230 / BR6_BIAS_REDUCE_128CLAMP 435 / BR6_REDUCE_ALIGNED_128 265（3H 为 128 整倍数）/ BR6_REDUCE_ALIGNED_128_CTRL 2（H=128→3H=384 整除对照专项）/ BR6_REDUCE_BOUNDARY_3H_MOD128 245（3H 非 128 整除，含 H=42→126 单段部分尾块对照 2 条）/ BR7_DTILE_NOSPLIT 46 / BR7_DTILE_SPLIT 22 / BR8_GETCORE_ROWS_UNEVEN 175 / BR9_BATCHFIRST_TRANSPOSE 47 / BR9_PACKED_BF_IGNORED 1 / BR10_HX_REQUIRED_CONTRACT 510 / BR11_PACKED_RESERVED 4 |

五因子两态覆盖矩阵（均非空）：dtype 280/230；hasBias 435/75；bidirection 397/113；batchFirst 462/48；numLayers 465/45。关键交叉组合（bi1∩bf1、bi1∩L2、bf1∩L2、bi1∩bf1∩L2、fp16∩bi1∩L2、bias0∩bi1∩L2 等）均在 §5.2 模式轴扩展中显式落例。

## 13. golden 说明与自测记录

- `golden文件/gru_grad.py`：与 PR #357 版本**逐函数兼容**（`AclnnGRUBackwardTestSpec.golden` numpy fp32 逆推 + `GRUBackwardTorch` third_party `torch._VF.gru` 前向 + autograd 反传），仅两处变更：①文件头说明（口径 L2 + 泛化用例集配套声明）；②`tolerance` level L0→L2。`__spec__`、槽位签名、双向/多层/batchFirst 分支逻辑零改动。
- 自测（本机 numpy 1.26.4 + torch 2.7.1-cpu，`python3 -m py_compile` 通过）：
  - 全模式组合（unidir/bidir × bf0/bf1 × L1/L2 × T1/T2 × bias0/1）共 10 组：零梯度退化（dy=dh=0 → 全输出精确为零）、输出个数/形状/dtype、dparams 逐 tensor 形状全部通过；
  - 手工 fp64 逆推对拍（dy 单源 dh）：dx/dhPrev/db_ih 逐元素一致（<1e-4）；
  - 双向手工对拍：dy 特征维 Slice → 两方向独立逆推（反向 reverse 时序）→ dx Add、dhPrev 拼装、dparams [dwih_f, dwhh_f, dwih_b, dwhh_b] 排布逐项一致（<1e-3）。
- 三方（GPU aten::gru）对拍方式与基线相同：门控中间量由用例数据域随机生成（sigmoid/tanh 域），三方比值门吸收 torch 重算前向的不一致性（基线 100 条同机制 PASS）。

## 14. 校验与验收清单

- [x] 用例总数 510 ∈ [500, 800]；kernel.csv 511 行（含表头），每行 10 列
- [x] 槽位自洽：dparams 长度组合 = hasBias?(bidir?8:4):(bidir?4:2)×L；门控五组 (T,B,H)×L·D；dh/hx/dhPrev=(L·D,B,H)；dx 与 x 同形；dy 末维=D·H；w_ih 行数链 (3H,I)→(3H,D·H)
- [x] 继承 100 条与 PR 基线逐字节一致（生成器重建比对）
- [x] 分支场景 11 项映射全覆盖（§7，每项含具名锁定用例）
- [x] 五因子两态覆盖 + 关键交叉组合落例
- [x] 大 shape 单条 workspace ≤2.22GB（预算公式硬校验）
- [x] `python3 -m py_compile golden文件/gru_grad.py` 通过 + golden 数值自测通过
- [x] packed 探针 4 条（≤5），remark 标注预留通路，不计入 L2 验收主体
- [x] L2 风险候选清单（35 条继承 + 131 条大 shape 保守标记 + 5 条幅值放大探针 `L2_mare_risk_probe`）逐条落 coverage_summary.risk_flag
- [x] v1.1 评审修复复核：4 条 `_ovf/_ovf_ne` 数据域与 §8 逐槽一致；其余 507 行逐字节不变；分支代表用例名与 kernel.csv 实际一致；coverage_summary 行内标签无重复

## 15. 修订记录

### v1.1（2026-09-03）— 按 1.4R 评审意见（TEST_REVIEW.md）修复

| 评审项 | 严重度 | 修复内容 | 落点 |
|--------|--------|----------|------|
| ❌-1 `_ovf/_ovf_ne` 数据域未落实 | ❌阻塞 | kernel.csv 文件行 485–488（数据行 485–488，共 4 条：`gru_bw_float16_T64B31I128H256_bias1bf0_ovf`、`..._T128B16I256H512_bias1bf0_ovf`、`..._T32B8I128H256_bias1bf0_bi1_ovf`、`..._T64B31I128H256_bias1bf0_ovf_ne`）的 `input_data_ranges` 由 normal 域改写为 §8 声明的 fp16 上溢逼近域：x(-8,8)、w(-2,2)（槽 1/13 权重位，偏置位 (0,0) 不动）、hx(-2,2)、dy(-32,32)、dh(-8,8)；输出镜像槽 11/12/13 随 x/hx/params 同步；门控槽 5–9 与 `_ovf_ne` 的 n=(1,1)、h=(1,1) 端点不动。4 条均为 fp16（§8 无 fp32 差异化定义）。其余 507 行逐字节不变 | kernel.csv:485–488 |
| ❌-1 连带核实（§8 量化声明更正） | 记录 | 落实 ❌-1 后以忠实 golden 公式复算放大域：递推每步增益数倍，OV1 输出量级 ~1e48、OV2 ~1e114，fp32 内部计算即 inf（v1.0 §8 "dw_hh ~1e4 逼近 65504 不溢出"证伪）。按评审建议维持 CSV=§8 域不变，§4/§8/§11 同步更正为"fp16 上溢行为探针（深度溢出，依赖 NaN/Inf 位置匹配规则，信息性）"；kernel.csv 4 行 remark 的 v1.0 预期文案不回改，以 §8 为准 | TEST.md §4/§8/§11 |
| ⚠-2 具名代表用例失实 | MED | ①§7 BR3：`gru_bw_float32_T7B3I37H43_bias1bf0_L2`（不存在）→ `gru_bw_float32_T1B3I37H43_bias1bf0_L2`（kernel.csv:176）；②§7 BR6：`gru_bw_float32_T16B5I64H43_bias1bf0`（不存在）→ 改引 inherited `gru_bw_float32_T7B3I37H43_bias1bf0` 并注明 H=43 最小跨档由 inherited 52 条覆盖；③§7 BR8：`gru_bw_float16_T64B127I256H512_bias1bf0` → `gru_bw_float32_T64B127I256H512_bias1bf0`（kernel.csv:395）；④§7 BR9/BR11：`gru_bw_float32_T23B7I37H67_bias1bf1_pk` → `..._bias1bf1_bi1_pk`（kernel.csv:509） | TEST.md §7 |
| ⚠-3 fp16 workspace 口径 | MED | §9 补充：ws_GB 按器件 dtype elsize=2 估算，fp16 needCast（aclnn_gru_backward.cpp:508-514）内部全链 fp32（elsize=4），按 elsize=4 实算单条最大 `gru_bw_float16_T512B65I4096H4096_bias1bf0` ≈ 4.36GB，超出原 fp16≤2.5GB/fp32≤3.2GB 估算口径；执行前建议以 GetWorkspaceSize 实测 | TEST.md §9 |
| LOW-1 行内标签重复 | LOW | coverage_summary 16 行（reduce-bnd 12 + packed 4）branch_tags 行内去重，去重后行级计数与 §12 一致 | coverage_summary.csv |
| LOW-2 §12 标签记法/漏列 | LOW | §12 分支标签行改为 22 个标签逐一计数（补 BR6_REDUCE_ALIGNED_128=265、BR6_REDUCE_ALIGNED_128_CTRL=2（H=128 整除对照）、BR6_REDUCE_BOUNDARY_3H_MOD128=245（含 H=42→126 部分尾块对照 2 条）、BR7_DTILE_NOSPLIT=46），并注明 BR3/BR4/BR5 为分离双标签记法 | TEST.md §12 |
| LOW-3 ovf/dyl risk_flag 缺失 | LOW | coverage_summary 5 行（`_ovf`×3、`_ovf_ne`×1、`_dyl`×1）补 `L2_mare_risk_probe(ovf_amp/dy_amp)` 标记，§11 表述同步 | coverage_summary.csv + TEST.md §11 |
| LOW-4 batchSizes 构成 / §5.2 算式 | LOW | §10 更正为实际构成：3 条全域 (1,B) + 1 条全满 (B,B)，双向探针 2 条（全满 1 条、全域 1 条）；§5.2 算式更正为"4 锚 × dtype2 × bias1 × 6 组 (bi,bf,L) 组合 = 48"（原"×(bi1,bf0/1)×(L1,L2)"字面乘积 32 与实际 48 不符） | TEST.md §5.2/§10 |
| LOW-5 继承 bias0 行容差差异 | LOW | §3 补充说明：继承 100 行中 bias0 行 dparams 容差仅 2 对（P=2），系基线原样保留（L0 口径 100/100 PASS 佐证 ttk 兼容），新增行恒 3 组 | TEST.md §3 |

**LOW 项处理说明**：5 项 LOW 全部按报告建议落实修复，无保留项。修复仅触碰 kernel.csv 指定 4 行的 `input_data_ranges` 字段与 coverage_summary 的 `branch_tags`/`risk_flag` 列，用例名、形状槽位、属性、dtype、容差、remark 及其余 506 条用例均未改动；golden 文件本次无变更。
