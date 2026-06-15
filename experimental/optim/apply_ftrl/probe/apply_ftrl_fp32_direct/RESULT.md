# 模板穿刺验证结果 — apply_ftrl_fp32_direct

| 项目 | 内容 |
|-----|------|
| **Task Name** | apply_ftrl_fp32_direct（迭代二 / 验证迭代三任务） |
| **TilingKey** | (FLOAT, PAD_TAIL∈{0,1}, HAS_L1=1) |
| **Dtype** | FLOAT32（fp32 直算，ReinterpretCast，无独立 fp32 源 buffer） |
| **OpType / 算子** | ApplyFtrl / apply_ftrl |
| **实现方式** | Kernel 直调（`<<<>>>` 核函数调用，**直接运行主线 `op_kernel/apply_ftrl.h`**，真实 NPU） |
| **运行环境** | **NPU**（Ascend **910B3**，DAV_2201；CANN 9.0.0；8 卡可用，使用 device 0；40 vector cores） |
| **状态** | ✅ **通过**（穿刺目标全部达成，8/8 用例 PASS） |

> 主线复用证据：编译依赖文件 `build/CMakeFiles/apply_ftrl_probe.dir/.../apply_ftrl_probe.asc.o.d`
> 解析到绝对路径 `.../apply_ftrl/op_kernel/apply_ftrl.h`（probe op_kernel 目录下无同名头文件），
> 即穿刺以 `dtype=float` 实例化的就是正式构建编译的同一份 `NsApplyFtrl::ApplyFtrl<float,PAD_TAIL,HAS_L1>`。

---

## 1. 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | ✅ 通过 | bisheng / ASC 工具链，`--npu-arch=dav-2201`，fp32 实例化无错误；两模板实例（p0_l1/p1_l1）均编译 |
| NPU 运行 | ✅ 通过 | 8 个 shape（对齐 + 非对齐尾块 + 小/中/大 + 满 tile + 多 tile）全部真实 NPU 运行成功，无 507035 等异常 |
| 三输出精度比对 | ✅ 通过 | var / accum / linear 均满足 fp32 社区标准（MERE<2⁻¹³，MARE<10×2⁻¹³），裕量充足 |
| fp32 直算路径 | ✅ 验证 | `IS_FLOAT` 分支：IN 队列张量 `ReinterpretCast<float>` 直算，无 Cast、无独立 fp32 源 buffer |
| 双缓冲 | ✅ 验证 | 4 IN + 3 OUT 队列 depth=2，多 tile/多核流水正常 |
| 两级尾块对齐（fp32） | ✅ 验证 | DMA 块 = 32B/4B = **8 元素**，尾块 DataCopyPad rightPad≤7（C04/05/06/07/08）；[nDma, nComp=64) 缺口 Duplicate 安全填充 |
| 幂奇点护栏 | ✅ 验证 | accum 尾块/缺口 pad=1.0 → Ln(1)=0，pad lane 全程有限、不落 GM |
| UB 预算实测 | ✅ 验证 | ubFactor=2048：显式 InitBuffer 162KB + 8KB Select 框架 tmp = **170KB ≤ 184KB**（DESIGN §3.8 最紧路径），NPU 运行无 UB 溢出 |
| l1==0 运行期快路 | ✅ 验证 | C06（l1=0）走 `var=-linear_t/quadratic`，三输出全比对通过 |

**穿刺目标**：验证 fp32 直算路径（UB 预算最紧 170KB ≤ 184KB + 数值正确（fp32 容差 2⁻¹³≈1.22e-4，MERE/MARE）+ 尾块两级对齐在 fp32 下正确（fp32 DMA 块 = 8 元素/32B））。**已全部达成。**

---

## 2. NPU 运行证据（三输出比对）

精度标准（spec.yaml §numerical_tolerance / REQUIREMENTS §4.4，fp32 社区单标杆）：
**MERE < 2⁻¹³(≈1.221e-4) 且 MARE < 10×2⁻¹³(≈1.221e-3)**；MERE=mean(|act−gold|/(|gold|+1e-7))，MARE=max(...)。
golden 按 spec formula 在 **fp64** 实现（对标 canndev `apply_ftrl_d.py`），三输出全比对（actual 读 fp32 输出）。
近零 golden（|g|<1e-3）改用绝对容差 atol=1.22e-4（probe/PROBE_SUMMARY #3，规避 MARE 对近零分母虚高）。

| 用例 | N | padTail | l1 | tiling(core/blockFactor/used/ub) | var MERE/MARE | accum MERE/MARE | linear MERE/MARE | 判定 |
|------|---|---------|----|----------------------------------|---------------|-----------------|------------------|------|
| C01 aligned_512   | 512    | 0 | 0.01  | 40 / 16   / 32 / 2048 | 6.80e-7 / 2.21e-5 | 3.32e-9 / 1.19e-7 | 1.10e-6 / 1.06e-4 | ✅ PASS |
| C02 full_tile_2048| 2048   | 0 | 0.01  | 40 / 56   / 37 / 2048 | 6.61e-7 / 3.72e-5 | 2.42e-9 / 1.15e-7 | 1.08e-6 / 1.36e-4 | ✅ PASS |
| C03 budget_81920  | 81920  | 0 | 0.01  | 40 / 2048 / 40 / 2048 | 6.23e-7 / 7.76e-5 | 2.64e-9 / 1.19e-7 | 9.26e-7 / 6.37e-4 | ✅ PASS |
| C04 tail_4097     | 4097   | 1 | 0.01  | 40 / 104  / 40 / 2048 | 6.34e-7 / 5.09e-5 | 2.52e-9 / 1.19e-7 | 9.48e-7 / 1.75e-4 | ✅ PASS |
| C05 tail_12345    | 12345  | 1 | 0.005 | 40 / 312  / 40 / 2048 | 6.15e-7 / 8.85e-5 | 2.59e-9 / 1.19e-7 | 9.28e-7 / 2.12e-4 | ✅ PASS |
| C06 l1zero_fast   | 4097   | 1 | 0.0   | 40 / 104  / 40 / 2048 | 6.76e-7 / 4.72e-5 | 2.52e-9 / 1.19e-7 | 9.48e-7 / 1.75e-4 | ✅ PASS |
| C07 small_tail_257| 257    | 1 | 0.01  | 40 / 8    / 33 / 2048 | 8.06e-7 / 3.12e-5 | 3.18e-9 / 1.19e-7 | 1.35e-6 / 5.62e-5 | ✅ PASS |
| C08 multi_200003  | 200003 | 1 | 0.01  | 40 / 5008 / 40 / 2048 | 6.45e-7 / 9.90e-5 | 2.65e-9 / 1.19e-7 | 9.11e-7 / 8.23e-4 | ✅ PASS |

- **裕量**：全用例 var/accum/linear 的 MERE 均 ≤ ~1.3e-6（远低于 1.221e-4，约 100× 裕量）；MARE 最大 8.23e-4（C08 linear，低于 1.221e-3）；accum 近乎 bit-exact（MERE~2.6e-9，max_abs 2.38e-7=1 fp32 ulp@O(1)）。
- **覆盖映射**：
  - fp32 ReinterpretCast 直算 + 双缓冲 → 全部 8 用例。
  - **两级尾块对齐（DMA rightPad>0）** → C04(尾核 currentNum=41→rightPad7)、C05(177→7)、C07(尾核 1 元素→rightPad7)、C08(多 tile 尾 595→rightPad5)、C06(同 C04)。
  - **nComp 缺口 Duplicate 填充** → 全部用例（每核单 tile currentNum 非 64 倍数，如 C01 blockFactor=16、C07=8 → gap [n,64) 填充）。
  - **满 ubFactor=2048 tile（170KB 预算应力）** → C03（blockFactor=2048，每核恰 1 满 tile）；且所有用例 InitBuffer 均按 ubFactor=2048 分配（170KB 始终占满）。
  - **核内多 tile** → C08（blockFactor=5008 → 每核 3 个 UB chunk，覆盖核内多 chunk + 尾 chunk）。
  - **两模板实例** → p0_l1（C01/02/03）+ p1_l1（C04-08）均编译 + 真机运行。
  - **l1==0 运行期快路** → C06。
- 复现：`source $ASCEND_HOME_PATH/set_env.sh && bash run.sh`（编译 + 8 shape NPU 运行 + 三输出比对，退出码 0）。

---

## 3. UB 预算实测（fp32 最紧路径）

DESIGN §3.8 口径（DAV_2201 UB 192KB，保守向量可用 184KB）：

| 项 | 构成 | 每元素字节 | ubFactor=2048 占用 |
|----|------|-----------|--------------------|
| IN 队列 ×4（depth 2，fp32 4B） | 4×2×4 | 32 B | 64 KB |
| OUT 队列 ×3（depth 2，fp32 4B） | 3×2×4 | 24 B | 48 KB |
| fp32 scratch ×6（bAccumNew/bPowNew/bLinearNew/bQuad/bTmpA/bTmpB） | 6×4 | 24 B | 48 KB |
| mask（uint8） | 1 | 1 B | 2 KB |
| **小计（显式 InitBuffer）** | **81 B/elem** | **81 B** | **162 KB** |
| Select 模式1/2 框架 tmp（MED-1，一次性） | 固定 | — | +8 KB |
| **总计** | | | **170 KB ≤ 184 KB ✅（余 14KB）** |

- fp32 路径**不**分配 `bVarF_/bAccumF_/bLinearF_/bGradF_`（IS_FLOAT → ReinterpretCast IN 张量），也**不**分配 bf16 标量借道 buffer（DIRECT_SCALAR=true）——这是 fp32 之所以是"最紧但仍达标"的关键（少了 16N 的 fp32 源 buffer，反而比 fp16 路径每元素更省，但 fp16 ubFactor 由 tiling 取更大值；本穿刺统一 ubFactor=2048 验证 fp32 最紧绝对占用）。
- **实测验证**：8 个用例的 InitBuffer 均按 ubFactor=2048 分配（host 打印 `explicit 162.0 KB + 8 KB Select tmp = 170.0 KB`），全部真机运行成功、无 UB 溢出 / 507035，**170KB ≤ 184KB 预算结论在硬件上成立**。

---

## 4. 关键发现

1. **fp32 直算路径数值正确性确认（迭代三主线 fp32 分支可放行）**：主线 `ApplyFtrl<float,...>` 的
   `IS_FLOAT` 分支（ReinterpretCast IN → fp32 直算；输出 `Adds(..., 0.0f)` 拷回 fp32）三输出全比对通过，
   accum 近乎 bit-exact，var/linear MERE~1e-6、MARE 最大 8.23e-4，均远低于 fp32 社区阈值。
2. **fp32 两级尾块对齐有效（DMA 块 8 元素）**：fp32 下 DMA 块 = 32B/4B = 8 元素，DataCopyPad rightPad≤7
   （单 32B block 内，硬件可行），与迭代一 fp16 发现的"rightPad 不能跨多 32B block"修正方案同源、在 fp32 下同样成立；
   [nDma, nComp=64) 缺口由 Duplicate 安全填充。C07 的 1 元素尾核（rightPad=7）与 C08 的多 tile 尾块（rightPad=5）均通过。
3. **UB 最紧 170KB 在硬件成立**：ubFactor=2048 时显式 162KB + 8KB Select tmp = 170KB，全用例运行无溢出，
   验证 DESIGN §3.8 的 fp32 最紧预算判定（≤184KB，余 14KB headroom）。
4. **MERE/MARE 近零脆弱性在 fp32 下显著缓解但仍存在**（与 PROBE_SUMMARY #3 一致）：大 N（C08 N=20w）下 linear/var
   仍有 200~3700 个近零 golden 元素，已用「|g|<1e-3 转绝对容差 atol=1.22e-4」鲁棒化，nz_fail=0；良态数据分布下相对 MARE 本身亦达标。
   → 建议迭代三 ST/UT 沿用该近零处理或规避近零 golden。

---

## 5. 工程信息

- **目录**：`experimental/optim/apply_ftrl/probe/apply_ftrl_fp32_direct/`
- **核心文件**：
  - `op_kernel/apply_ftrl_probe_kernel.asc` — `#include` 主线 `apply_ftrl.h`，定义 fp32 模板入口 `apply_ftrl_probe_fp32_p{0,1}_l1`（直接实例化 `NsApplyFtrl::ApplyFtrl<float,PAD_TAIL,HAS_L1=1>`）
  - `op_host/apply_ftrl_probe.asc` — host main + 多核 tiling（fp32 DMA 块 8 对齐，ubFactor=2048）+ `<<<>>>` 启动（8 输入 / 3 输出，accum/linear 原地写回）
  - `op_host/data_utils.h` — 读写工具（与主线 ST 框架同源）
  - `scripts/golden.py`（fp64 FTRL golden）/ `gen_data.py`（fp32 良态数据）/ `verify_result.py`（fp32 MERE/MARE + 近零绝对容差）
  - `CMakeLists.txt`（`MAINLINE_OP_KERNEL_DIR=../../op_kernel`）/ `run.sh`（8 用例矩阵）
- **复现**：`source /usr/local/Ascend/cann-9.0.0/set_env.sh && cd probe/apply_ftrl_fp32_direct && bash run.sh`
- **穿刺判定**：✅ 成功（真机三输出全比对通过 + fp32 直算/双缓冲/两级尾块对齐/UB 170KB 预算全验证）→ 迭代三 fp32 分支整合可放行。
