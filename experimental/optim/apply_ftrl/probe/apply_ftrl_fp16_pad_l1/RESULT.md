# 模板穿刺验证结果 — apply_ftrl_fp16_pad_l1

| 项目 | 内容 |
|-----|------|
| **Task Name** | apply_ftrl_fp16_pad_l1（迭代一 / 穿刺1） |
| **TilingKey** | (FLOAT16, PAD_TAIL=1, HAS_L1=1) |
| **Dtype** | FLOAT16（内部 fp32 计算） |
| **OpType / 算子** | ApplyFtrl / apply_ftrl |
| **实现方式** | Kernel 直调（`<<<>>>` 核函数调用，真实 NPU 运行） |
| **运行环境** | **NPU**（Ascend 910B3，DAV_2201；CANN 9.0.0；8 卡可用，使用 device 0） |
| **状态** | ✅ **通过**（穿刺目标全部达成） |

---

## 1. 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | ✅ 通过 | bisheng / ASC 工具链，`--npu-arch=dav-2201`，无错误 |
| NPU 运行 | ✅ 通过 | 4 个非 256B 对齐 shape 全部在真实 NPU 上运行成功，无 507035 等异常 |
| 三输出精度比对 | ✅ 通过 | var / accum / linear 均满足 fp16 社区标准（MERE<2⁻¹⁰，MARE<10×2⁻¹⁰） |
| PAD_TAIL 尾块稳定性 | ✅ 验证 | DataCopyPad 尾块 + 256B 缺口 Duplicate 填充 + accum pad=1.0 防 Ln(0)，无 NaN/Inf |
| 幂奇点护栏 | ✅ 验证 | accum 尾块/缺口 pad=1.0 → Ln(1)=0，pad lane 计算全程有限、不落 GM |

**穿刺目标（PLAN.md 穿刺1）**：验证 PAD_TAIL=1 尾块 padding 稳定性（DataCopyPad tail + 幂奇点护栏），三输出数值正确。**已全部达成。**

---

## 2. NPU 运行证据（三输出比对）

精度标准（spec.yaml §numerical_tolerance / REQUIREMENTS §4.4，fp16 社区单标杆）：
MERE < 2⁻¹⁰(≈9.766e-4) 且 MARE < 10×2⁻¹⁰(≈9.766e-3)；MERE=mean(|act−gold|/(|gold|+1e-7))，MARE=max(...)。
golden 按 spec formula 在 **fp64** 实现（对标 canndev `apply_ftrl_d.py`），三输出全比对。

| totalElements | 256B对齐 | tiling(coreNum/blockFactor/usedCores/ubFactor) | var MERE/MARE | accum MERE/MARE | linear MERE/MARE | 判定 |
|--------------|---------|-----------------------------------------------|---------------|-----------------|------------------|------|
| 4097  | 否 | 40 / 112 / 37 / 512 | 1.76e-4 / 8.48e-4 | 1.71e-4 / 4.82e-4 | 1.74e-4 / 4.78e-4 | ✅ PASS |
| 1000  | 否 | 40 / 32 / 32 / 512  | 1.69e-4 / 1.33e-3 | 1.65e-4 / 4.72e-4 | 1.73e-4 / 4.68e-4 | ✅ PASS |
| 257   | 否 | 40 / 16 / 17 / 512  | 1.81e-4 / 4.65e-4 | 1.63e-4 / 4.54e-4 | 1.70e-4 / 4.63e-4 | ✅ PASS |
| 16383 | 否 | 40 / 416 / 40 / 512 | 1.74e-4 / 7.34e-4 | 1.67e-4 / 4.86e-4 | 1.76e-4 / 2.95e-3 | ✅ PASS |

- 4 个 shape 均为非 256B（=128 fp16）倍数 → 触发 PAD_TAIL 尾块路径。
- 每核单 tile 的 `currentNum` 非 64 对齐 → DataCopyPad 32B 尾块 pad + 256B 缺口 Duplicate 填充均被覆盖。
- N=257 含 1 元素尾核（core 16, blockLen=1），极端尾块 pad 验证通过。
- 复现：`bash run.sh`（编译 + 4 shape NPU 运行 + 三输出比对，退出码 0）。

---

## 3. 关键发现（重要，供迭代二整合 + 测试设计参考）

### 发现 1 — DataCopyPad rightPadding 不能跨多个 32B block（已修正，需写回设计）

**现象**：DESIGN §3.8 要求 CopyIn 时把尾块 pad 直接补到 **256B(=64 fp32 元素)** 对齐。直接实现（DataCopyPad
`rightPadding = ceil(currentNum,64) − currentNum`，fp16 下 rightPad 最大 63）在 NPU 上 **必现 507035 向量核异常**
（retCode=0x31，vector core exception）。

**根因**：`DataCopyPad` 的 `rightPadding` 只能把尾块补齐到 **单个 32B block 内**（fp16 ≤15 元素）；
补齐跨多个 32B block 不被硬件支持。已用二分（passthrough + noscalar）定位：alignedNum 用 16(32B) → 运行成功；
用 64(256B) → 507035。

**修正方案（本穿刺已落地、已 NPU 验证通过）**：把"DMA 对齐"与"计算对齐"**两级解耦**：
1. `nDma = ceil(currentNum, 16)`（32B）：DataCopyPad 尾块只补到 32B，`rightPad ≤ 15`（硬件可行），
   accum 补 1.0、var/linear/grad 补 0.0；
2. `nComp = ceil(currentNum, 64)`（256B，CompareScalar/Select 的 count 强制要求，见发现 2）：
   fp32 源 buffer 先用 `Duplicate` 在 `[0, nComp)` 填安全默认值（accum=1.0、其余 0.0），
   再用 `Cast` 覆盖 `[0, nDma)` 真实+DMA-pad 区，使 `[nDma, nComp)` 缺口保持安全默认值。

→ **迭代二主线 kernel 必须采用此两级对齐**；DESIGN §3.8「DataCopyPad 直接补到 256B」的描述需更正
（apply_proximal_adagrad 等同族模板按 32B 补 pad、Compare/Select count 仅按 32B 对齐，存在同源潜在缺陷，整合时一并修正）。

### 发现 2 — CompareScalar/Select 的 count 须 256B 对齐（API 强约束，确认）

asc-devkit `CompareScalar.md`：「设置 count 时，需要保证 count 个元素所占空间 256 字节对齐」。
fp32 内算 ⇒ 256B/4 = **64 元素**。故 sign/gate 路径 count 取 `nComp`(64 倍数)，缺口 lane 由发现 1 的 Duplicate 保证有效，
Compare/Select 不越读未初始化 UB。

### 发现 3 — MERE/MARE 在 golden 近零元素上的指标脆弱性（指标/测试数据问题，非 kernel 缺陷）

额外做了大 shape 应力（N=70000，blockFactor=1760 > ubFactor=512 → 单核 4 个 UB chunk，覆盖**核内多 chunk + 尾 chunk**路径）：
- **accum** 输出 MARE=4.88e-4 ✅；且与"理想 fp32 路径 numpy 仿真" **逐位相等**（0/70000 mismatch）。
- **var / linear** 的 **MERE** 仍≈1.8e-4（✅），但 **MARE** 飙到 2.6e-2 / 0.23（✗ MARE 阈值）。

**根因（已用仿真 + 过滤双重证据确认，非 kernel 缺陷）**：
- 理想 fp32 路径仿真 vs fp64 golden 产生**完全相同**的 MARE 飙升（var 2.6e-2 / linear 2.68e-1）⇒ 与 NPU 实现无关，是指标特性。
- 飙升完全来自极少数 **golden 近零**元素（FTRL 的 `linear_t`/gated `var` 天然可近 0）：最差元素 golden=7.5e-7、
  **绝对误差仅 2.2e-8**（≈fp16 末位），被 `|err|/(|gold|+1e-7)` 放大成 0.026。
- 过滤 `|golden|≥1e-2` 后，三输出 MARE 均 ≈ **4.87e-4** ✅（远低于阈值）。
- NPU 输出 vs 理想 fp32 仿真：var/linear 仅 52/45 个元素差 **1 个 fp16 ulp**（numpy 与 NPU intrinsic 的 fp32 运算次序微差），kernel 数值正确。

**建议（供 tester/ST 设计 + 迭代二）**：
1. ST/UT 测试数据应规避 golden 近零的 pathological 元素（如对 `linear`/`var` 设最小幅值下限），或
2. 近零元素改用 **绝对容差**（abs<atol 即通过）而非纯相对 MARE，与 spec 的 atol 字段配合，避免 MARE-with-1e-7 对近零值过罚。
   本穿刺 4 个代表 shape 因数据分布良态（近零元素更少）MARE 全部达标。

---

## 4. 工程信息

- **目录**：`experimental/optim/apply_ftrl/probe/apply_ftrl_fp16_pad_l1/`
- **核心文件**：
  - `op_kernel/apply_ftrl_probe_kernel.asc` — `ApplyFtrl<half,PAD_TAIL=1,HAS_L1=1>` kernel（fp32 内算 + 两级 pad + 完整 sign/gate）
  - `op_kernel/apply_ftrl_probe_tiling.h` — TilingData + 对齐常量（kCmpAlignElemFp32=64 / kUbBlockSizeFp16=16）
  - `op_host/apply_ftrl_probe.asc` — host main + 多核 tiling + `<<<>>>` 启动（8 输入 / 3 输出）
  - `scripts/golden.py`（fp64 FTRL golden）/ `gen_data.py` / `verify_result.py`（MERE/MARE）
  - `CMakeLists.txt` / `run.sh`
- **复现**：`source $ASCEND_HOME_PATH/set_env.sh && bash run.sh`
- **穿刺判定（PLAN.md）**：✅ 成功（NPU 真机三输出全比对通过 + PAD_TAIL 路径验证）→ 代码逻辑可复用，
  整合迭代二时**务必采用发现 1 的两级对齐**。
