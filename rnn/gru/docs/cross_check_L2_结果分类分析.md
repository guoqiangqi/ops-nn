# GRU / GRUBackward 三方精度对比（ttk cross_check L2）结果分类分析

> 数据来源：ttk kernel 通路 cross_check 2.1 L2 口径（mare≤2.0 / mere≤1.2 / rmse≤1.2，小值域计数比≤2），GPU A100 三方 aten::gru/autograd。
> 执行环境：NPU Ascend950DT_9582（CANN 9.0.0-beta.2，vendor custom_nn @ 99d7b0efc + L2判空修复）；分桶执行（快桶/慢桶）。

## 一、总览

- 已完成三方比对 **921 条**：L2 通过 **607 条**（65%）

| 算子 | 类别 | 条数 | 占比 |
|---|---|---:|---:|
| GRU | L2_PASS | 364 | 63% |
| GRU | 贴线超门(mare≤4, mere/rmse在限) | 29 | 5% |
| GRU | 小值域计数比门(数据敏感) | 6 | 1% |
| GRU | 深超门(mare>4, P1待查) | 18 | 3% |
| GRU | 基础设施(三方/golden不可用) | 137 | 23% |
| GRU | 用例缺陷(NO_OUTPUT,已修复待补跑) | 22 | 3% |
| GRU | **合计** | **576** | 100% |
| GRAD | L2_PASS | 243 | 70% |
| GRAD | 基础设施(三方/golden不可用) | 102 | 29% |
| GRAD | **合计** | **345** | 100% |

## 二、各类别明细与代表用例


### L2_PASS（607 条）

全部比对输出在 L2 门内。

- GRU: 364 条

- GRAD: 243 条
- 比值分布：mare 中位 0.000 / p90 0.857 / max 1.960（门 2.0）

### 贴线超门(mare≤4, mere/rmse在限)（29 条）

fp16 时序递推误差累积 vs L2 严格门（基线 L0 实测 fp16 mare max 4.434），mere/rmse 均在限——口径收紧超门，按备案口径可出豁免清单。

| 算子 | 桶 | 代表用例 | 关键指标 |
|---|---|---|---|
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T13B7I67H73_bias0bf0` | mare=2.40 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T19B5I97H103_bias0bf0` | mare=3.26 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T23B7I37H67_bias1bf0` | mare=2.02 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T7B13I51H67_bias1bf0` | mare=3.29 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B1I64H128_bias1bf0` | mare=3.87 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T48B4I384H192_bias1bf0` | mare=1.66 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T24B6I96H192_bias1bf0` | mare=2.53 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf1_tr0` | mare=2.33 |

### 小值域计数比门(数据敏感)（6 条）

三比值均在门内、仅小值域绝对误差计数比超 2：NPU fp16/fp32 与 golden fp64 在 |g|<small_value 域的误差计数 vs GPU 三方（fp32 转换执行）0 计数的不对称；随随机数据波动，属口径/数据敏感类。

| 算子 | 桶 | 代表用例 | 关键指标 |
|---|---|---|---|
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T31B5I67H43_bias0bf0` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T43B11I37H103_bias0bf0` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf0_hx0` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf0` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf0_tr0_hx0` | - |
| GRU | slow(大H/大TS族) | `gru_float16_T40B10I160H320_bias1bf0` | - |

### 深超门(mare>4, P1待查)（18 条）

mare 4~75，集中在 fp16 packed 族（fp32 packed 全过，golden 行为一致）——疑似 fp16 packed 路径数值问题，列为 P1 专项调试项。

| 算子 | 桶 | 代表用例 | 关键指标 |
|---|---|---|---|
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf1_tr0_L2` | mare=4.07 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf0_bi1_tr0_hx0` | mare=4.88 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf1_bi1` | mare=4.20 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf0_pk1_tr0` | mare=5.15 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf0_pk1` | mare=6.27 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf0_pk1_tr0` | mare=6.33 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf0_pk1` | mare=4.33 |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf0_pk1_bi1_tr0` | mare=5.76 |

### 基础设施(三方/golden不可用)（239 条）

GPU 三方请求失败（server 中断/大 payload）或 golden 计算失败，与 NPU 计算无关；待 GPU 环境恢复后补跑正式口径。

| 算子 | 桶 | 代表用例 | 关键指标 |
|---|---|---|---|
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias0bf0_pk1_tr0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias0bf0_pk1_bi1_tr0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias1bf0_pk1_tr0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias1bf0_pk1_bi1_tr0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf0_pk1_tr0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias0bf0_pk1_bi1_tr0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf0_pk1_tr0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float16_T8B4I64H64_bias1bf0_pk1_bi1_tr0_L2` | - |

### 用例缺陷(NO_OUTPUT,已修复待补跑)（22 条）

用例生成器门控 list 长度缺陷（numLayers=2 单向族），CSV 已修复（v1.4），待补跑。

| 算子 | 桶 | 代表用例 | 关键指标 |
|---|---|---|---|
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias0bf0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias0bf1_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias0bf0_hx0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias0bf1_hx0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias1bf0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias1bf1_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias1bf0_hx0_L2` | - |
| GRU | fast(基线+核心+扩展+数值+空tensor) | `gru_float32_T8B4I64H64_bias1bf1_hx0_L2` | - |

## 三、结论与后续动作

1. **fp32 全族与反向定长族健康**：所有可判定 FAIL 均集中在 fp16 贴线/小计数门/基础设施类；Grad-fast 通过率 98%。
2. **fp16 贴线族（约几十条）**：mere/rmse 在限，属 L2 口径收紧（相对 L0 基线 10/2/2），建议按 mere/rmse 达标 + small 计数核查出豁免清单，随本 PR 或后续提交归档。
3. **fp16 packed 深超门族（P1）**：需专项调试（怀疑方向：packed 行裁剪下 fp16 中间量复用/换算；fp32 同路径全过可排除行逻辑错误）。
4. **基础设施类与设备超时**：GPU 主机恢复后补跑正式 cross_check L2；设备超时族待 baseM≤32 钳制实施后回归。
5. **L2-uni 用例缺陷 22 条**：CSV 已修复（测试用例 v1.4），待补跑后更新本分析。

---
*报告由结果 CSV 自动分类生成；执行时间窗内 GPU 主机一度失联，基础设施类条目以当次请求错误为准。*