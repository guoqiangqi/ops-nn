# 模板穿刺结果 — apply_ftrl_singularity（奇点验证）

| 项目 | 内容 |
|------|------|
| **Task Name** | apply_ftrl_singularity |
| **迭代** | 迭代二实现，验证迭代三任务 |
| **TilingKey** | (FLOAT, PAD_TAIL=0, HAS_L1=1) |
| **Dtype** | FLOAT（fp32；全程 fp32 内算，便于观察 Inf/NaN 而不受 fp16 溢出干扰） |
| **OpType / 算子** | ApplyFtrl / apply_ftrl |
| **实现方式** | Kernel 直调（ascendc-direct-invoke-template Vector 分支），**直接运行主线 kernel 类** `NsApplyFtrl::ApplyFtrl<float,false,true>` |
| **运行环境** | **NPU**（Ascend 910B3，device 0，dav-2201；libascendcl/libruntime 直链，无 simulator/camodel） |
| **状态** | ✅ 成功（3/3 case 通过） |

## 穿刺目标

验证 **幂/除零奇点行为**（spec.yaml `extreme_inputs` 3 条）：构造极端输入触发奇点，确认主线 kernel
**不校验、不崩溃、按 IEEE 传播 Inf/NaN**，且 Inf/NaN 的**位置与模式与 CPU golden（= TF/canndev 原生
`_pow=exp(index·ln)` 语义）逐元素一致**。判据为 NaN/Inf 感知比较（分类对齐），非数值容差。

> 语义说明：算子按"调用方保证 accum≥0、lr≠0；算子内不校验"。本穿刺验证的是奇点下行为与 TF/golden
> 一致，**非**要求算子规避奇点。

## 主线 kernel 真实性说明

- 穿刺工程 `op_kernel/apply_ftrl_main.h` 的 ApplyFtrl 类体与主线 `op_kernel/apply_ftrl.h`
  **逐字节一致**（`diff` 验证 CLASS BODY IDENTICAL），仅剥离了两个 **host-only** include
  （`kernel_tiling/kernel_tiling.h`、`apply_ftrl_tiling_key.h`），因为它们不被 kernel 类引用、
  且不在 device-only Kernel 直调编译的 include 路径上。
- 穿刺入口 `apply_ftrl_probe` 实例化 `ApplyFtrl<float, /*PAD_TAIL=*/false, /*HAS_L1=*/true>`，
  与主线 ABI 一致：accum/linear **原地写回各自输入 GM**（Ref Tensor），var 写独立 var_out GM；
  host 侧运行后从输入 buffer 读回 accum/linear 输出。
- 即穿刺运行的是**真实主线 kernel 计算链**（accum_new / `_pow=exp(-lr_power·ln)` / linear_t /
  quadratic / sign+软阈值+L1 gate / div），非伪代码或简化复刻。

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | ✅ 通过 | bisheng ASC 编译 dav-2201，无错误；executable `build/apply_ftrl_probe` 生成 |
| NPU 运行（不崩溃） | ✅ 通过 | 3 case 均 `<<<1, stream>>>` 在 device 0（910B3）执行，`aclrtSynchronizeStream` 返回 ACL_SUCCESS，**无 aic error** |
| NaN/Inf 位置/模式对齐 | ✅ 通过 | 三输出逐元素分类 {NaN,+Inf,-Inf,finite} 与 golden **index 级完全一致**（classMatch=True） |

## 三类极端输入结果（N=8，spec shape [8]，32B 对齐 → PAD_TAIL=0）

### Case 1 — `nan_grad`（spec: inject_nan_one_element @ grad；machine_check=nan_propagates）
grad 在 idx=4 注入单元素 NaN，其余良态（accum∈[0.5,2]、lr=0.1、l1=0.01、l2=0.01、lr_power=0.5）。

| 输出 | NPU 结果（分类） | golden（分类） | 对齐 |
|------|------------------|----------------|------|
| accum  | finite×7, **NaN@idx4** | finite×7, NaN@idx4 | ✅ |
| linear | finite×7, **NaN@idx4** | finite×7, NaN@idx4 | ✅ |
| var    | finite×8（idx4=0，gate `|NaN|>l1` 为 false 归零） | finite×8 | ✅ |

**结论**：NaN 从 grad[4] 经 `accum_new=accum+grad²` 与 `linear_t` 链**逐元素传播**到 accum[4]/linear[4]；
var[4] 被 L1 gate 归零（非 NaN）。NaN 不跨元素污染（纯 elementwise）。finite 元素 NPU vs golden
MARE=1.96e-6（远优于 fp32 容差）。

### Case 2 — `accum0_pow`（spec: accum=grad=0 且 lr_power=0.5；machine_check=produces_nan 整张量）
accum、grad 全 0，lr_power=0.5。`accum_new=0` → `pow=exp(-0.5·ln(0))=exp(+inf)=+inf` →
`pow_new-pow_old = +inf-(+inf) = NaN`。

| 输出 | NPU 结果（分类） | golden（分类） | 对齐 |
|------|------------------|----------------|------|
| linear | **NaN×8（整张量）** | NaN×8 | ✅ |
| accum  | finite×8（=accum_new=0） | finite×8 | ✅ |
| var    | finite×8（=0，gate `|NaN|>l1` false 归零） | finite×8 | ✅ |

**结论**：0 的负幂经 `exp(-lr_power·ln)` 链在 NPU 上产 `+inf`，`inf-inf` 产 NaN，**整张量 linear=NaN**。
确认 NPU Ln(0)=-inf、Exp(+inf)=+inf、inf-inf=NaN 均符 IEEE。

### Case 3 — `lr0`（spec: lr=0；machine_check=produces_nan 整张量）
lr=0（`invLr=1/0=+inf`），其余良态。`x_res/quadratic = (±inf)/(+inf) = NaN`。

| 输出 | NPU 结果（分类） | golden（分类） | 对齐 |
|------|------------------|----------------|------|
| var    | **NaN×8（整张量）** | NaN×8 | ✅ |
| linear | **±Inf×8**：`[-inf -inf +inf -inf -inf +inf -inf +inf]` | `[-inf -inf +inf -inf -inf +inf -inf +inf]` | ✅（含正负号 index 级一致） |
| accum  | finite×8（=accum_new） | finite×8 | ✅ |

**结论**：除零经 `Muls/Div`（×/÷ +inf）产 ±Inf（符号由 var 逐元素符号决定），`inf/inf` 产 NaN，
**整张量 var=NaN**。最严苛的一项——linear 的 **+Inf/-Inf 正负号位置逐元素与 golden 一致**——通过，
说明 NPU 在奇点处的 Inf 算术（Mul/Div/Sub by inf）**逐位符 IEEE**。

## 关键发现

1. **主线 kernel 在 3 类奇点下均 NPU 真实运行通过，无崩溃/无 aic error**，按 IEEE 传播 Inf/NaN，
   与 TF/canndev `apply_ftrl_d.py`（`_pow=exp(index·ln)`）原生语义一致 —— 验证了"算子内不校验、
   不崩溃、按 IEEE 传播"的设计契约（DESIGN / spec.yaml `shape_constraints.notes`）。
2. **NPU 浮点超越/算术函数在奇点处符 IEEE**（本次实测确认）：
   `Ln(0)=-inf`、`Exp(+inf)=+inf`、`inf-inf=NaN`、`finite·(+inf)=±inf`、`inf/inf=NaN`、
   比较算子（CompareScalar GE/GT）对 NaN/Inf 操作数返回 false。这保证 golden（numpy IEEE）与
   kernel 逐元素对齐，**无 clamp/饱和**导致的奇点吞没。
3. **L1 gate 对 NaN linear_t 归零 var**：当 `linear_t=NaN`（case1 idx4 / case2 全部），
   `|linear_t|>l1` 为 false，var 被 gate 选 0（finite），与 golden 一致 —— 即奇点不必然使三输出全 NaN，
   var 的最终 NaN 仅来自 `x_res/quadratic`（case3 `inf/inf`）。
4. **迭代三任务可放行**：spec.yaml `extreme_inputs` 3 条（nan_propagates / produces_nan×2）的
   machine_check 在真实 NPU 上全部满足；ST/UT 若覆盖极端输入，可直接复用本 golden 的 NaN/Inf 感知
   分类比对（非数值容差）作为判据。

## 测试配置

| 项 | 值 |
|----|----|
| 芯片 / device | Ascend 910B3 / device 0（npu-smi Health=OK） |
| 架构 | dav-2201（Ascend910B，DAV_2201） |
| dtype | fp32（var/accum/linear/grad/lr/l1/l2/lr_power 全 fp32） |
| shape | [8]（每 case；32B 对齐，rightPad=0 → PAD_TAIL=0；nComp=64 缺口由 Duplicate 安全填充） |
| seed | 2026 |
| 多核 | usedCore=1（N=8，blockFactor=8） |
| golden | `scripts/golden.py`：复刻主线 kernel fp32 链（`_pow=exp(-lr_power·ln)` + sign-select + gate），IEEE 语义 |
| 比对判据 | NaN/Inf 感知逐元素分类对齐（`scripts/verify_result.py`）；finite 元素附带 fp32 MARE 信息 |

## 复现

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd experimental/optim/apply_ftrl/probe/apply_ftrl_singularity
bash run.sh                 # 编译 + 3 case NPU 运行 + 比对
# 单 case:
cd build && python3 ../scripts/gen_data.py lr0 8 && ./apply_ftrl_probe 8 && python3 ../scripts/verify_result.py lr0
```
