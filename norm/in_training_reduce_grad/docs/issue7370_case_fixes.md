# Issue #7370 两个失败用例的详细修复说明

- Issue：[cann/ops-nn#7370](https://gitcode.com/cann/ops-nn/issues/7370)
- 用例来源：`/data/z00825222/issue/1020/failed_INTrainingReduceGrad_geir.csv`（用户报告，TTK GEIR 通路 2 例失败）
- 涉及用例：`INTrainingReduceGrad_L0_006`、`INTrainingReduceGrad_L0_023`
- 修复提交：`2c853648c`（精确开方 + golden 开方精度）、`39df13c7b`（golden 真值链全程 fp64）
- 本文档基线：`reduceGrad` HEAD `27b157996`（Div 合回 CoefVF 后）
- 完整分析报告：`/data/z00825222/issue/1020/INTrainingReduceGrad_失败用例分析与修复报告.md`
- 专项分析：`review-conclusions/07-l0023-fail-pass-causality.md`（L0_023）、`review-conclusions/06-l0006-fail-pass-causality-and-order-change.md`（L0_006，含 `9536dd991` 次序改动评估）

---

## 一、用例概况

| 项 | L0_006 | L0_023 |
|---|---|---|
| dtype / 格式 | fp16 / NHWC | fp16 / NCHW |
| shape | (34, 83, 9, 34)，num=747（NHWC 的 H×W=83×9），863532 元素 | (2, 1566864, 1, 3)，num=3，940 万元素 |
| 关键输入构造 | dy∈(−0.01,−0.001)、x∈(10,1000)、variance∈(0,1)、**mean=−3.4e38（定点）**、res_gamma∈(0,0.001)、res_beta∈(±3.4e38 全值域)、**gamma=+3.4e38（定点）** | dy∈(1,2)、x∈(−0.01,−0.001)、variance∈(0,0.001)、mean=0、res_gamma∈(−10,−2)、res_beta∈(1,2)、gamma∈(−1,1) |
| 修复前失败表现（引用证据文件） | NaN/Inf mismatch（三模式一致）；失败元素 dyn **747**（dump golden npy 对账）/ cst **2241**（由 const 输入 fp32 链实算得出，dump 未含 cst golden） | mare 比值超限：**dyn=31.27×（failed_result_old.csv）/ cst=18.81×（verify_geir_result.csv）**，判据 ≤10 |

> 数值引用说明：本文档所有失败数值均标注证据文件；早期分析报告中的 27.7×/12.8× 与证据文件不符，不再引用。

---

## 二、隔离实验（误差来源定位）

构造三组 fp32 定值微基准（`ATTR_E/F/G`），唯一变量为 `data_sqrt` 的可精确性：

| 实验 | data_sqrt | 实测 NPU 误差（vs 正确舍入 fp64→fp32） | 结论 |
|---|---|---|---|
| ATTR-E | ds=1.0（开方+除法均精确） | **1 ULP**（纯乘加舍入基线） | 乘加链正常 |
| ATTR-G | ds=1.5（开方精确、除法非平凡） | **1 ULP** | **硬件除法（INTRINSIC）与正确舍入一致** |
| ATTR-F | ds≈1.118（开方非平凡） | **3 ULP** | **额外 2 ULP 全部来自 INTRINSIC 开方近似** |

证据：`validation-runs/p1-attribution-20261020/`（attr_ef.csv 等对账脚本与数据）。

---

## 三、L0_023 修复：双重开方精度缺陷

### 3.1 根因

两处开方精度缺陷叠加，并通过 cross_check 判据结构放大：

1. **内核侧**：默认 `AscendC::Sqrt`（INTRINSIC 算法）在非精确平方根输入上有 ~2 ULP 近似误差，经 coef 与出口两次除法传播（商的相对误差 ~2ε 叠加）；
2. **golden 侧（关键发现）**：真值参考使用 torch fp32 开方，实测在 **~20% 输入上偏离正确舍入 1 ULP**（隔离验证：numpy fp32 与 fp64→fp32 均完全正确；torch 内部以 double 计算时完全正确）；
3. **判据放大机理（推断，非失败轮直接证据）**：第三方镜像（ThirdPartyImpl，torch 自然精度）与 golden **共享同一开方偏差** → cross_check 比值分母（镜像误差）趋零 → 内核与 golden 的任何微小分歧都被放大为 mare 十倍级超限（dyn 31.27×）。依据：torch fp32 开方 ~20% 输入偏 1 ULP 已实测、ATTR-E/F/G 归因成立；但失败轮的三方在 xpu server 执行且未留 dump，10-20 L0_023 dump 离线复算 mare 仅 1.31（g=旧 golden），未能在留存数据上直接复现 31.27×——机理保留推断属性。

**失败成立的三个必要条件（缺一即不会 FAIL）**：① 内核 INTRINSIC 开方 ~2 ULP 近似（ATTR-F 归因）；② golden 与三方共享同一 torch fp32 开方偏差 → 最差元素上分母趋零；③ `variance∈(0,0.001)` 使 `data_sqrt` 小且多为非精确平方根，coef 与出口**两次除法**放大开方误差、恰落在最差元素上——mere/rmse 本已正常佐证失败由 max 位主导。

### 3.2 修复方案（双端修复）

**修改 1：内核精确开方**（`op_kernel/arch35/in_training_reduce_grad.h`，提交 `2c853648c`）

```diff
+constexpr AscendC::SqrtConfig kPreciseSqrtConfig = {AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};

 // S11d: variance -> B5, data_sqrt = sqrt(variance + eps)
-        AscendC::Sqrt(buf_[B5].Get<float>(), buf_[B5].Get<float>(), count);
+        AscendC::Sqrt<float, kPreciseSqrtConfig>(buf_[B5].Get<float>(), buf_[B5].Get<float>(), count);
```

效果：ATTR-F 复测 **3 ULP → 0 ULP**。`FTZ_FALSE` 选择依据：保留开方结果中的次正规值（variance+eps 极小时 sqrt 结果为次正规），避免与 golden fp64→工作精度窄回的次正规值产生冲零分歧。**除法保持默认 INTRINSIC**（ATTR-G 证明与正确舍入一致），注释中 "precise div" 失实表述已在 `f26fb58c5` 修正。

**修改 2：golden 开方改 fp64 计算**（`tests/assets/golden.py`，提交 `2c853648c`，`39df13c7b` 升级为全链 fp64）

```diff
-        work_dtype = numpy.float32 if orig_dtype == numpy.float16 else orig_dtype
-        dy_t = torch.from_numpy(dy_np.astype(work_dtype))
+        dy_t = torch.from_numpy(dy_np.astype(numpy.float64))
+        variance_t = _align_stat(variance_np, dy_t.ndim, torch.float64)
         ...
-        data_sqrt = torch.sqrt(variance_t + eps)    # torch fp32 开方，~20% 输入偏差 1 ULP
+        data_sqrt = torch.sqrt(variance_t + eps)    # fp64 开方，正确舍入
```

效果：消除 golden 侧 1 ULP 开方偏差；ThirdPartyImpl **保持** torch fp32 自然精度（竞品语义），使 cross_check 分母恢复健康（不再与 golden 共享偏差）。

### 3.3 探索过并回退的方案（记录供追溯）

| 方案 | 结果 |
|---|---|
| `DivAlgo::PRECISION_0ULP` 补偿除法 | 牛顿序列在 ~e35 极大商下内部溢出；Const 特化编译重排补偿算术，cst 模式 24 万元素符号翻转——回退为原生 INTRINSIC 除法 |
| `-ffp-contract=off` 编译选项 | 破坏精确开方库的舍入校准，dyn 模式反而出现新分歧——回退 |

**遗留优化项（已完成 ✅，提交 `27b157996`）**：S12 的 Div 当初为使用 0ULP 除法而移出 CoefVF（Reg 级 VF 内 Div 无精度配置入口）；0ULP 除法实验回退后，该拆分仅剩一次额外 UB 往返（B1→B0 再被 VF 读回），无精度收益。已合回 CoefVF（`Reg::Div` + `Reg::Muls` 标量入 VF 链，链长 4 ≤ 7 非 Cast 可融合；dst 与 prodAddr 同缓冲逐 repeat 原位安全；先除后缩放与乘积先行次序不变）。验证：新旧二进制同 seed dump **逐位一致**（fp16/fp32 双例 MD5 相同）；spec31 23 PASS + 8 负向受控拒绝、Issue 两例 PASS；性能 A/B（10 轮均值）净收益 ~1-2%（大 shape -0.1%~-2.3%）。

### 3.4 验证（HEAD `f26fb58c5` 同源二进制，双通路）

| 通路 | 结果 | 数值 |
|---|---|---|
| Kernel dyn（`issue1020_kernel_dyn2.csv`） | **PASS** | mare=1.0 / mere=0.361 / rmse=1.0（阈值 10/2/2） |
| GEIR cst（`issue1020_geir_verify.csv`） | **PASS** | mare=1.0 / mere=0.36 / rmse=1.0 |

原失败为三模式（dyn/cst/bin）一致；当前 HEAD 已覆盖 **dyn + cst** 两通路复验。bin 通路未单独复验（历史验证轮次与全量 L1 轮已覆盖 release 二进制路径）。

---

## 四、L0_006 修复与用例退化（如实声明）

### 4.1 为什么第一次判 FAIL、改 golden 后判 PASS（完整因果链）

**判分规则（TTK cross_check 特殊值位）**：输出元素为 NaN/±inf 时，NPU 须与 golden **或** 三方一致（t==b 或 t==g 任一成立即放行）；**双不一致才判 FAIL**。

**第一次判 FAIL（修复前，10-20 dump 实测三方对比）**：

| 方 | 相消通道（dyn 命中 1 个 / cst 命中 3 个，每通道 747 元素） | 其余位置 |
|---|---|---|
| g 旧 golden（fp32 链） | **±0.0**（精确相消假象，**缺陷方**） | ±inf |
| t NPU（当时内核） | **±inf**（未相消） | ±inf |
| b 三方（同款 fp32 链） | **±0.0**（与旧 golden 同消） | ±inf |

→ 相消通道处 t 与 g、b **双不一致** → NaN/Inf mismatch，失败元素 dyn 747 / cst 2241（两个数是两批输入各自命中的通道数 ×747，属批次随机，非代码差异）。

**失败成立的三个必要条件（缺一即不会 FAIL）**：① golden 把真值算错为 ±0（参考实现缺陷）；② 三方以同款 fp32 算术产出同样的 ±0（若三方为 ±inf，t==b 即放行，不会 FAIL）；③ NPU 未相消、输出 ±inf（与两者都不同）。角色结构：golden=**标准答案**（错）、三方=**另一个考生**（同款算法、错得"如实"，其职责允许）、NPU=**被判考生**（对，但与标准答案不同）——"三方陪着错"指此结构，非三方被改动（三方数值前后不变见下附）。

**相消的数值机理（实测定位）**：输入域 `res_beta∈(±3.4e38)` 抽中端点值 ∓FLT_MAX、且 `fl(rg·diff/ds)` 恰舍入到 ±FLT_MAX 的通道，fp32 链上 `tds` 与 `offset` 精确互消 → `coef=±0` → 输出 ±0；fp64 下同位置残差 `coef≈−2.16e28` → `pd_x≈−7.36e69` → **数学真值为 ±inf**——fp32 的 ±0 是算术假象，错的是参考实现。旧内核在这些通道未相消（dump 实测全 ±inf）：其算术实现与 torch 链存在舍入路径差异（初始导入版为预乘 multiplier 形态、f5fb 版 Div 在 VF 内以 Reg::Div 实现），具体哪一步引入差异未逐位定位——不影响结论，该输出的正确性由其与 fp64 真值逐位一致背书（见下）。

**改 golden 后判 PASS（两条路径殊途同归）**：

1. **只改 golden 即可 PASS（反事实实测）**：golden 升级 fp64（`39df13c7b`）后全部位置为 ±inf，而 10-20 dump 的旧 NPU 输出（全 ±inf）与 fp64 golden **逐位一致**（实测 `array_equal=True`、双不一致 0）→ 规则 2（t==g）放行。**L0_006 的 FAIL→PASS 翻转完全由 golden 修复带来——该用例从头到尾没有暴露算子缺陷，暴露的是参考实现缺陷。**
2. **实际 HEAD 走规则 1（次序副作用）**：`9536dd991`（为 L0_030 次正规修复）把内核次序改为与三方同款（先除后缩放）后，内核在同样通道与三方同样相消为 ±0 → NPU 与三方**逐位相同**（10-28 同批实测）→ 规则 1（t==b）放行。此时 golden（全 ±inf）与实现在 2241 位不一致（真值溢出 vs 两个 fp32 实现同犯 ±0 假象），判据与真值脱钩，详见 4.3。

**附（三方数值前后不变的实证）**：旧次序（先乘后除）与 HEAD 次序（先除后乘）的 torch fp32 链在 dyn/const 两批上**逐位相同**（含 ~3.6 万个有限值 ~1e36 位，经 fp16 窄回为 ±inf）；三方输出的任何变化均来自输入批次随机（命中相消通道数不同），不来自代码。

### 4.2 修复方案

**golden 真值链全程 fp64**（`tests/assets/golden.py`，提交 `39df13c7b`）——与 L0_023 的修改 2 同一提交：

```diff
-        work_dtype = numpy.float32 if orig_dtype == numpy.float16 else orig_dtype
-        dy_t = torch.from_numpy(dy_np.astype(work_dtype))
-        x_t = torch.from_numpy(x_np.astype(work_dtype))
-        variance_t = _align_stat(variance_np, dy_t.ndim)
-        ...
+        dy_t = torch.from_numpy(dy_np.astype(numpy.float64))
+        x_t = torch.from_numpy(x_np.astype(numpy.float64))
+        variance_t = _align_stat(variance_np, dy_t.ndim, torch.float64)
+        mean_t = _align_stat(mean_np, dy_t.ndim, torch.float64)
+        res_gamma_t = _align_stat(res_gamma_np, dy_t.ndim, torch.float64)
+        res_beta_t = _align_stat(res_beta_np, dy_t.ndim, torch.float64)
+        gamma_t = _align_stat(gamma_np, dy_t.ndim, torch.float64)
```

**内核侧说明**：`2c853648c` 精确开方服务于 L0_023 与通用精度；对 L0_006，内核侧无进一步手段（0ULP 软件除法牛顿溢出、`-ffp-contract=off` 无效——均已回退，如实记录）。失败元素归零由 golden 修复 + 判分路径实现：修复前旧内核（未在相消通道相消，全 ±inf，原因见 4.1）恰与 fp64 真值逐位一致（规则 2 放行）；`9536dd991` 次序调整（L0_030 次正规修复）后，HEAD 内核与三方同样在个别通道相消为 ±0（规则 1 放行），详见 4.3。

**`9536dd991` 的正确性定性**：该改动修复 **L0_030 类真实缺陷**（旧次序在 `res_gamma=FLT_MIN`、num 较大时中间量落入次正规区被 FTZ 冲零，输出偏离真值最高 6 个数量级；`res_gamma` 为梯度和，现实训练输入可合法触发），经完整回归验证，**属正确改动**。其对 L0_006 的副作用（2241 个相消位输出 ±0 而真值为 ±inf，相对真值比旧内核差）如实承认，但：① 旧内核在那里的"与真值一致"是舍入路径**偶然**（恰好未命中精确相消），非精度属性；② 权衡无悬念——保留旧次序 = 保留影响真实输入的缺陷，采用新次序 = 在人为病态构造位退化；③ "与 golden 不一样"本身不是失败判据（特殊值规则允许与竞品一致放行）。若要内核在相消位也忠于真值需 fp64 累加，为病态用例不值得。完整评估见 `review-conclusions/06` 第五节。

### 4.3 修复后状态（2026-10-28 同批重跑实测，如实声明：**该用例已无鉴别力**）

以 HEAD `27b157996` 干净包重跑（kernel 通路 `--dump full`，输入/NPU/golden **同批**落盘于 `tmp/rerun-1028/L0_006-dump-cst/`；三方输出本环境不可达，经 10-27 批验证 TTK 的 xpu_torch dump 与离线 `ThirdPartyImpl` 实算逐位等价后离线补算）：

| 输出（同批，dyn 腿） | 实测 | 说明 |
|---|---|---|
| golden（fp64 链） | 863532 全 ±inf（133717+/729815−），**0 个零** | dump 与 golden.py 实算逐位一致（同批自洽） |
| NPU（HEAD 内核） | 861291 inf + **2241 个 ±0.0** | 先除后缩放次序（`9536dd991`）的 fp32 链在 3 个通道与三方同样精确相消 |
| 三方（torch fp32 镜像） | 与 NPU **逐位相同**（含 2241 个零） | 同款结合次序 → 同款相消行为 |

（cst 腿 dump 文件部分写入——324000 元素后为 1.0 填充，属 dump 工件；cst 腿正确性以 10-27 GEIR cst 复跑 PASS（`issue1020_geir_verify.csv`）与 10-20 cst 全 ±inf 输出佐证。）

**判分语义（同批实测复核）**：

1. **PASS 的真实来源是特殊值规则 1（NPU==三方）**：全部 863532 元素均为特殊位，t==b 全覆盖放行（863532/863532）；**2241 个位置 golden=±inf 而 NPU/三方=±0**——fp64 真值溢出（实测相消位 coef_fp64≈−2.16e28 → pd_x≈−7.36e69 → −inf）、两个 fp32 实现（内核与 torch 镜像）同犯精确相消假象（fp32 侧 v=rg·diff/ds 恰舍入到 +FLT_MAX，与 rb=−FLT_MAX 精确相消）——这些位置 t==g 不成立（仅覆盖 861291），完全依赖规则 1 放行。golden 全为 ±inf 且 NPU==三方，**判据实际与 golden 无关**。mare/mere/rmse=None：无有限大值元素进入比值计算（大值域 n_large=0）。
2. **历史数据勘误（10-28 复核更正）**：此前版本曾写"NPU 与 golden 逐位一致"——那是 **10-20 dump 的修复前旧内核输出**（旧结合次序不相消，全 ±inf，恰与 fp64 真值逐位一致，佐证"缺陷在参考实现"）；HEAD 内核因 `9536dd991` 次序调整（L0_030 次正规修复）与三方同样相消，不再与 golden 逐位一致。旧 dump 目录跨批混放（输入 10-20、golden/output_dyn/xpu_torch 为 10-27 const 批），已整体备份至 `tmp/dump-backup-1028/`，不再直接引用。
3. **用例已无鉴别力（比此前认知更彻底）**：golden 100% 为 ±inf、NPU 与三方逐位相同，判据完全由规则 1 决定——任何与 torch 镜像同实现的输出（恒 ±inf 或同款相消）都能通过；该用例对算子正确性不再具备区分能力。
4. **真正的处置（后续动作）**：收紧数据域——`gamma=+3.4e38 定点`、`mean=−3.4e38 定点` 这类使输出全量溢出的构造应从用例生成域中剔除或单独归类为"溢出语义"用例（该域的 ±inf/±0 边界行为不作为精度判据）。本 PR 交付的是算子与参考实现修复；用例数据域治理属 ST 资产维护，另行处理。

### 4.4 验证

- 判分复跑（HEAD 同源二进制）：Kernel dyn（`issue1020_kernel_dyn2.csv`，mare=1.0）+ GEIR cst（`issue1020_geir_verify.csv`，mare=1.0/mere=0.36/rmse=1.0）双通路 PASS；L0_006 的 PASS 语义见 4.3（规则 1 放行）。
- 同批 dump 复核（2026-10-28，`tmp/rerun-1028/`，设备 1）：L0_006 输入/NPU/golden 单批落盘，三方离线补算，结论见 4.3；L0_023 同批离线按 TTK 判据复算 mare=0.91/mere=1.00/rmse=1.00（健康量级，与判分 CSV 一致）。

---

## 五、证据与基线索引（逐项标注代码基线）

| 证据 | 代码基线 | 说明 |
|---|---|---|
| `failed_result_old.csv` / `verify_geir_result.csv` | 修复前（用户报告 + 定位轮） | L0_023 dyn mare=31.27×/cst=18.81×；L0_006 三模式 NaN/Inf mismatch |
| 隔离实验 ATTR-E/F/G | 修复定位轮 | 2 ULP 归因于开方 |
| fix/closure/final 系列（10-21~10-23） | `a488efa81`~`af0d1c8ab`（修复提交时代） | 修复闭环验证轮 |
| 第九轮全量（10-26~10-27） | rebase 后全部功能提交（含 ascend350 `1b1eca2a1`、S1 删除 `80aa92067`）、格式修复前（`a2431e982` 去空白差异，功能等价） | 10-26 `full2_kernel_l1.csv` 520/520 **FAIL（third_party unavailable，环境性）**；**PASS 证据以 10-27 `r10x_L1_kernel.csv` / `r10x_L1_geir.csv` 双 520/520 为准** |
| `issue1020_geir_verify.csv`（10-27） | `a2431e982` 精确（r9x 私有安装） | GEIR cst 双例 PASS |
| `issue1020_kernel_dyn2.csv`（10-27） | 同上 | Kernel dyn 双例 PASS |
| `dump/INTrainingReduceGrad_L0_006/`（10-27） | 同上 | **跨批混放**（输入 10-20、golden/output_dyn/xpu_torch 10-27 const 批），已备份至 `tmp/dump-backup-1028/`，不再直接引用 |
| 4.3 复核实算（10-28） | HEAD `27b157996`（golden.py 实算 + dump 逐位对账） | golden fp64 链 0 零、全 ±inf；旧 NPU（10-20）==fp64 golden 逐位一致；HEAD NPU==三方逐位（含 2241 零） |
| 同批 dump 重跑（10-28，`tmp/rerun-1028/`，设备 1，HEAD 干净包） | `27b157996` | L0_006/L0_023 输入/NPU/golden 单批落盘；L0_006 判分语义复核（规则 1 放行、2241 位 golden=inf vs 实现=0）；L0_023 离线 mare=0.91 |
| 注释修正 `f26fb58c5`（10-27） | 当前 HEAD | 3 处失实注释修正（"precise div"、FTZ 理由过时） |

## 六、修复前后测试对比（判分指标口径）

### L0_023：cross_check 三比值（阈值 mare≤10 / mere≤2 / rmse≤2）

| 时点 / 通路 | mare | mere | rmse | 判定 | 证据 |
|---|---:|---:|---:|---|---|
| 修复前 · Kernel dyn | **31.27** | 0.361 | 1.0000 | **FAIL**（ratio exceeded: mare>10） | `failed_result_old.csv` |
| 修复前 · GEIR cst | **18.81** | 0.361 | 1.0000 | **FAIL**（ratio exceeded: mare>10） | `verify_geir_result.csv` |
| 修复后 · Kernel dyn（HEAD） | **1.00** | 0.361 | 1.0000 | **PASS** | `issue1020_kernel_dyn2.csv` |
| 修复后 · GEIR cst（HEAD） | **1.00** | 0.361 | 1.0000 | **PASS** | `issue1020_geir_verify.csv` |
| 修复后 · 同批复算（10-28，离线按 TTK 判据） | 0.91 | 1.00 | 1.00 | PASS 量级 | `tmp/rerun-1028/` |

> 要点：修复前 mere/rmse 本已正常，失败纯由**最差元素比值（mare）**超限——与"分母趋零只放大 max 比值"的推断机理一致；修复后 mare 回到 1.0（最差元素上 NPU 与三方误差同量级）。

### L0_006：特殊值判分（特殊位满足 t==b 或 t==g 之一即放行）

| 项 | 修复前（旧 golden=fp32 链 + 旧内核次序） | 修复后（HEAD，10-28 同批复核） |
|---|---|---|
| golden | dyn **747 零** / cst **2241 零**（fp32 精确相消假象），其余 ±inf | 863532 **全 ±inf**，0 零 |
| NPU | 863532 全 ±inf（恰与 fp64 真值逐位一致，但当时无 fp64 golden 可对照） | 861291 inf + **2241 零**（fp32 链在 3 通道与三方同样相消） |
| 三方 | 与旧 golden 同款相消（747/2241 零） | **与 NPU 逐位相同**（含 2241 零） |
| 判分 | 零位 t=±inf 与 g=±0、b=±0 **双不一致** → **NaN/Inf mismatch FAIL**（dyn 747 / cst 2241 元素） | 全特殊位 **t==b 全覆盖 → 规则 1 放行 PASS**；2241 位 golden=±inf vs t=b=±0（t==g 仅 861291） |
| 比值指标 | —（特殊值失败，无比值） | mare/mere/rmse=**None**（无有限值元素，大值域 n_large=0） |
| 通路 | 三模式（dyn/cst/bin）一致 FAIL | Kernel dyn + GEIR cst **双通路 PASS** |
| 用例状态 | 有效（能暴露参考实现缺陷） | **已无鉴别力**（golden 全 ±inf 且 NPU==三方，判据与 golden 无关；数据域治理待办） |

### 全量回归（L1 每通路 520 条）

| 时点 | Kernel L1 | GEIR L1 | 说明 |
|---|---|---|---|
| 10-26（`full2_kernel_l1.csv`） | 0/520（520 FAIL：third_party unavailable） | — | **环境性失败**（三方服务不可达），非算子结果，不能引用为回归证据 |
| 10-27（`r10x_L1_kernel.csv` / `r10x_L1_geir.csv`） | **520/520 PASS** | **520/520 PASS** | 全量回归 PASS 证据以此为准 |

### 两案对照（缺陷归属与判据健康度）

| 维度 | L0_023 | L0_006 |
|---|---|---|
| 缺陷归属 | **双端真实缺陷**：内核 INTRINSIC 开方 ~2 ULP（算子侧）+ golden 与三方共享 torch fp32 开方偏差（参考侧） | **纯参考实现缺陷**：fp32 精确相消假象；算子全程无缺陷 |
| 判分路径 | 大值域三比值（mare/mere/rmse） | 特殊值规则（t==b 或 t==g 任一放行） |
| 失败机理 | 分母趋零放大最差元素比值（mere/rmse 本已正常） | 标准答案错 + 三方同款错 + NPU 双不一致 |
| 修复内容 | 内核 0ULP 开方 + golden fp64 双端 | 只改 golden（fp64 链）即翻转 |
| 修复后判据健康度 | **有鉴别力**：940 万有限值输出，比值有意义地度量 NPU vs 竞品；NPU≠三方（正常舍入差异）靠比值通过 | **无鉴别力**：golden 全 ±inf 且 NPU==三方逐位，判据与真值脱钩 |
| 后续处置 | 无（正常回归资产保留） | 数据域治理（剔除/单独归类全溢出构造） |

**共同病根**：两案的参考实现侧问题同源——旧 golden 与三方同为 torch fp32、同款算术，**共享同一舍入假象**（023 是开方偏 1 ULP，006 是相消 ±0），使"真值"失去裁判资格。`39df13c7b` 的 fp64 真值链一次性消除两案 golden 侧的共享偏差；023 另需 `2c853648c` 0ULP 开方消除算子自身的 2 ULP 缺陷。

---

## 七、结论

1. **L0_023 已修复**：双重开方精度缺陷（内核 INTRINSIC ~2 ULP 传播 + golden torch fp32 开方偏差使 cross_check 分母趋零），内核精确开方 + golden fp64 双端修复；HEAD 上 dyn+cst 双通路复验 PASS（mare=1.0）。修复后该用例**仍有鉴别力**（有限值输出、比值判据健康），为正常回归资产。
2. **L0_006 修复（结论反转）**：旧 golden 的 ±0.0 为 fp32 精确消融假象，fp64 真值下全部位置溢出为 ±inf（实测相消位 coef≈−2.16e28 → pd_x≈−7.36e69），缺陷在参考实现；golden 全链 fp64 修复后双通路 PASS——**翻转完全由 golden 修复带来，该用例全程未暴露算子缺陷**。**同时如实声明（10-28 同批复核）**：修复后 HEAD 内核与三方镜像逐位相同（含 2241 个相消零位，真值位 golden=±inf vs 实现=±0），PASS 完全由特殊值规则 1（NPU==三方）放行，判据实际与 golden 无关——该用例已无鉴别力，真正的后续处置是收紧用例数据域（剔除/单独归类 `gamma=3.4e38`/`mean=−3.4e38` 类全溢出构造），属 ST 资产治理。
3. 遗留优化项已闭环：S12 Div 合回 CoefVF（提交 `27b157996`，逐位一致验证 + 性能净收益 ~1-2%）。
4. **两案对照与共同病根**：参考实现侧缺陷同源（旧 golden 与三方同款 torch fp32 链共享舍入假象——023 开方 1 ULP、006 相消 ±0），`39df13c7b` fp64 真值链一次性根治 golden 侧；`9536dd991` 次序改动（L0_030 动因）为正确改动，其 L0_006 副作用已知且落在无鉴别力用例上。专项分析见 `review-conclusions/07`（L0_023）与 `review-conclusions/06`（L0_006）。
