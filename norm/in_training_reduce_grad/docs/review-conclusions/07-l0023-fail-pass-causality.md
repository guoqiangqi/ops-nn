# L0_023 用例专项分析：为什么第一次判失败、双端修复后判通过

- 对象：`INTrainingReduceGrad_L0_023`（fp16 / NCHW (2,1566864,1,3)，num=3=H×W，940 万元素）
- 输入构造：dy∈(1,2)、x∈(−0.01,−0.001)、variance∈(0,0.001)、mean=0、res_gamma∈(−10,−2)、res_beta∈(1,2)、gamma∈(−1,1)——输出全为有限值（大值域），与 L0_006 的"全溢出"形成对照
- 来源：Issue #7370 复盘（2026-10-28），数值均为实测（判分 CSV 重读 + 隔离实验 + 10-28 同批复算）
- 关联：主文档 `issue7370_case_fixes.md` §3；姊妹篇 `06-l0006-fail-pass-causality-and-order-change.md`（L0_006）

**结论速览：L0_023 暴露的是真实缺陷，且是双端的——内核 INTRINSIC 开方 ~2 ULP 近似（算子侧缺陷）+ golden 用 torch fp32 开方且与三方镜像共享同一偏差（参考实现侧缺陷）。双端修复（内核 0ULP 精确开方 + golden fp64 真值链）后 mare 从 31.27× 回到 1.0。修复后该用例仍有鉴别力（判据与真值挂钩），与 L0_006 的"无鉴别力"形成对照。**

---

## 一、判分规则（理解 023 的前提）

L0_023 输出全为有限值，判分走 **cross_check 三比值**（大值域：|golden| ≥ 2⁻¹¹）：

- `rel_n = |t−g|/|g|`（NPU 相对 golden）、`rel_p = |b−g|/|g|`（三方相对 golden），逐元素计算；
- **mare = max(rel_n) / max(rel_p)**（最差元素上 NPU 比三方差几倍）、mere（均值比）、rmse（均方根比）；
- L0 阈值 **mare ≤ 10 / mere ≤ 2 / rmse ≤ 2**；小值位（|golden| < 2⁻¹¹）改用绝对容差计数。

语义：**NPU 允许比竞品最多差一个倍数，不要求等于谁**。分母是三方的误差——三方误差越小（分母趋零），同样的 NPU 误差会被放大成越大的比值。

## 二、修复前：为什么判 FAIL（判分记录值）

| 指标（阈值 10/2/2） | 修复前 · Kernel dyn | 修复前 · GEIR cst | 说明 |
|---|---:|---:|---|
| mare | **31.27 → FAIL** | **18.81 → FAIL** | `ratio exceeded: mare>10` |
| mere | 0.361 ✓ | 0.361 ✓ | 平均而言 NPU 误差只有三方的 36% |
| rmse | 1.0 ✓ | 1.0 ✓ | 同量级 |

证据：`failed_result_old.csv`（dyn）/ `verify_geir_result.csv`（cst）。

**关键观察：修复前 mere/rmse 本已正常，失败纯由最差元素比值（mare）超限**——即 NPU 在绝大多数元素上不比三方差，只在个别最差元素上"被比值放大"。这指向的不是全面的精度劣化，而是**分母（三方误差）在个别元素上趋零**的判据结构问题，叠加内核开方近似。

**失败成立的三个必要条件**（缺一即不会 FAIL）：

1. 内核 INTRINSIC 开方在非精确平方根输入上有 ~2 ULP 近似（算子侧，ATTR-F 实测归因）；
2. golden 使用 torch fp32 开方，且三方镜像与之**共享同一偏差**（参考实现侧，病根与 L0_006"同款链"同源）→ 个别最差元素上 `max(rel_p)` 趋零；
3. 极端值域放大：`variance∈(0,0.001)` 使 `data_sqrt` 小（0.001~0.032）且多为非精确平方根，coef 与出口**两次除法**都除以它——开方的 ~2 ULP 以商的相对误差形式进入输出，恰落在最差元素上。

## 三、根因定位：隔离实验（ATTR-E/F/G）

构造三组 fp32 定值微基准，唯一变量为 `data_sqrt` 的可精确性（证据：`validation-runs/p1-attribution-20261020/attr_ef.csv` 等）：

| 实验 | data_sqrt | 实测 NPU 误差（vs 正确舍入 fp64→fp32） | 结论 |
|---|---|---:|---|
| ATTR-E | ds=1.0（开方+除法均精确） | **1 ULP** | 乘加链正常（纯舍入基线） |
| ATTR-G | ds=1.5（开方精确、除法非平凡） | **1 ULP** | **硬件除法（INTRINSIC）与正确舍入一致，除法无嫌疑** |
| ATTR-F | ds≈1.118（开方非平凡） | **3 ULP** | **额外 2 ULP 全部来自 INTRINSIC 开方近似** |

golden 侧实测：torch CPU fp32 `sqrt` 偏离正确舍入 **19.8%**（59409/300000，偏 1 ULP）；numpy fp32 为 0 偏差（正确舍入）；fp64 链正确。→ golden 以 torch fp32 开方做真值，天然带 ~20% 的 1 ULP 污染。

**放大机理（推断，非失败轮直接证据）**：旧 golden 与三方同为 torch fp32 链、共享同一开方偏差 → 个别最差元素上三方与 golden 的相对误差（分母）趋零 → NPU 的 ~2-3 ULP 偏差被放大为 mare 十倍级。**注意其推断属性**：失败轮的三方在 xpu server 执行且未留 dump；10-20 L0_023 dump 离线复算 mare 仅 1.31（g=旧 golden），未能在留存数据上直接复现 31.27×。机理的支柱是 ATTR-E/F/G 归因与 torch sqrt 偏差实测，二者均成立。

## 四、修复方案（双端）与探索回退

**修改 1：内核精确开方**（`op_kernel/arch35/in_training_reduce_grad.h`，提交 `2c853648c`）：

```cpp
constexpr AscendC::SqrtConfig kPreciseSqrtConfig = {AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};
AscendC::Sqrt<float, kPreciseSqrtConfig>(buf_[B5].Get<float>(), buf_[B5].Get<float>(), count);
```

- 效果：ATTR-F 复测 **3 ULP → 0 ULP**（正确舍入开方）；`FTZ_FALSE` 保留次正规结果，与 golden 窄回语义一致；
- 除法保持默认 INTRINSIC（ATTR-G 已证其与正确舍入一致）。

**修改 2：golden 真值链全程 fp64**（提交 `2c853648c` 开方 fp64 化 → `39df13c7b` 升级全链 fp64）：消除 golden 的 ~20% 1 ULP 开方污染；**ThirdPartyImpl 保持 torch fp32 自然精度（竞品语义）**——三方不再与 golden 共享偏差，`max(rel_p)` 分母恢复健康。

**探索过并回退的方案**（记录供追溯）：

| 方案 | 结果 |
|---|---|
| `DivAlgo::PRECISION_0ULP` 补偿除法 | 牛顿序列在 ~e35 极大商下内部溢出；Const 特化重排补偿算术，cst 24 万元素符号翻转 → 回退为 INTRINSIC 除法 |
| `-ffp-contract=off` | 破坏精确开方库的舍入校准，dyn 反而出现新分歧 → 回退 |

**遗留优化（已闭环，`27b157996`）**：S12 的 Div 当初为 0ULP 除法实验移出 CoefVF；实验回退后该拆分仅剩一次 UB 往返无收益，已合回 VF 链（新旧二进制同 seed dump 逐位一致、性能净收益 ~1-2%）。

## 五、修复后：为什么判 PASS

分母-分子同时回到健康：

- **分母恢复**：golden 用 fp64（正确舍入）后，三方（torch fp32，~20% 偏 1 ULP）相对 golden 有了实打实的误差 → `max(rel_p)` 不再趋零；
- **分子收敛**：内核 0ULP 精确开方后，NPU 相对 fp64 golden 的最差偏差回到纯乘加舍入量级（ATTR-F 0 ULP）；
- 结果：**mare 精确回到 1.0**——最差元素上 NPU 与三方同量级（都是 fp32 实现，健康预期值）；mere=0.36 说明 NPU 平均比 torch 镜像准约 3 倍（精确开方 + 固定结合次序 vs 自然拼接）。

| 时点 / 通路 | mare | mere | rmse | 判定 | 证据 |
|---|---:|---:|---:|---|---|
| 修复前 · Kernel dyn | **31.27** | 0.361 | 1.0000 | **FAIL** | `failed_result_old.csv` |
| 修复前 · GEIR cst | **18.81** | 0.361 | 1.0000 | **FAIL** | `verify_geir_result.csv` |
| 修复后 · Kernel dyn（HEAD） | **1.00** | 0.361 | 1.0000 | **PASS** | `issue1020_kernel_dyn2.csv` |
| 修复后 · GEIR cst（HEAD） | **1.00** | 0.361 | 1.0000 | **PASS** | `issue1020_geir_verify.csv` |
| 修复后 · 同批复算（10-28，离线按 TTK 判据） | 0.91 | 1.00 | 1.00 | PASS 量级 | `tmp/rerun-1028/` |

全量回归：10-26 `full2_kernel_l1.csv` 520/520 **FAIL（third_party unavailable，环境性）**；**PASS 证据以 10-27 `r10x_L1_kernel.csv` / `r10x_L1_geir.csv` 双 520/520 为准**。

## 六、L0_023 与 L0_006 的对照（两案一体看）

| 维度 | L0_023 | L0_006 |
|---|---|---|
| 缺陷归属 | **双端真实缺陷**：内核 INTRINSIC 开方 ~2 ULP（算子侧）+ golden torch fp32 开方且与三方共享偏差（参考侧） | **纯参考实现缺陷**：fp32 精确消融假象；算子全程无缺陷 |
| 判分路径 | 大值域三比值（mare/mere/rmse） | 特殊值规则（t==b 或 t==g） |
| 失败机理 | 分母趋零放大最差元素比值（mere/rmse 本已正常） | 标准答案错 + 三方同错 + NPU 双不一致 |
| 修复内容 | 内核 0ULP 开方 + golden fp64 双端 | 只改 golden（fp64 链）即翻转 |
| 修复后判据健康度 | **有鉴别力**：输出 940 万有限值，比值有意义地度量"NPU vs 竞品"；NPU≠三方（正常舍入差异），靠比值通过 | **无鉴别力**：golden 全 ±inf 且 NPU==三方逐位，判据与真值脱钩 |
| 后续处置 | 无（用例保留，正常回归资产） | 数据域治理（剔除全溢出构造） |

**共同病根**：两案的参考实现侧问题同源——旧 golden 与三方同为 torch fp32、同款算术，共享同一舍入假象（023 是开方 1 ULP，006 是相消 ±0），使"真值"失去裁判资格。`39df13c7b` 的 fp64 真值链一次性消除两案 golden 侧的共享偏差；023 另需内核侧 0ULP 开方（`2c853648c`）消除算子自身的 2 ULP 缺陷。

## 七、结论

1. **L0_023 暴露了真实的算子缺陷**（INTRINSIC 开方 ~2 ULP 经两次除法放大），也暴露了参考实现缺陷（golden 与三方共享 torch fp32 开方偏差）——双端修复（`2c853648c` + `39df13c7b`）后 mare 31.27×→1.0，dyn+cst 双通路 PASS。
2. mare 放大机理（分母趋零）具**推断属性**：ATTR-E/F/G 归因与 torch sqrt 偏差实测成立，但失败轮三方无 dump、留存 dump 复算不出 31.27×——文档如实标注。
3. 修复后该用例**仍有鉴别力**，是正常回归资产；与 L0_006（无鉴别力、待数据域治理）的定性截然不同。

## 附：证据与复现

| 证据 | 位置 |
|---|---|
| 判分前后 CSV | `validation-runs/p1-attribution-20261020/`：`failed_result_old.csv`、`verify_geir_result.csv`（修复前）；`issue1020_kernel_dyn2.csv`、`issue1020_geir_verify.csv`（修复后） |
| 隔离实验 | 同目录 `attr_ef.csv` / `attr_ef_r3.csv` / `attr_final.csv` |
| torch fp32 sqrt 偏差实测 | 59409/300000 = 19.8% 偏 1 ULP；numpy fp32 = 0（正确舍入） |
| 10-28 同批复算 | `/data/z00825222/tmp/rerun-1028/`（L0_023-dump，输入/NPU/golden 单批；离线按 TTK 判据 mare=0.91） |
| 旧 dump（复算不出失败值，已停用直接引用） | `/data/z00825222/tmp/dump-backup-1028/` |
| 全量回归 PASS | 同目录 `r10x_L1_kernel.csv` / `r10x_L1_geir.csv`（10-26 `full2_kernel_l1.csv` 为环境性 FAIL 轮） |
