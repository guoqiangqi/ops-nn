# 模板穿刺验证结果 — apply_ftrl_scalar_broadcast

| 项目 | 内容 |
|-----|------|
| **Task Name** | apply_ftrl_scalar_broadcast（迭代二 / 穿刺3，验证迭代三 scalar 广播任务） |
| **TilingKey** | (FLOAT16, PAD_TAIL=0, HAS_L1=1) |
| **Dtype** | FLOAT16（内部 fp32 计算） |
| **OpType / 算子** | ApplyFtrl / apply_ftrl |
| **实现方式** | Kernel 直调（`<<<>>>` 核函数调用，真实 NPU 运行） |
| **运行环境** | **NPU**（Ascend 910B3，DAV_2201；CANN 9.0.0；8 卡可用，使用 device 0） |
| **状态** | ✅ **通过**（穿刺目标全部达成） |

---

## 1. 穿刺目标

验证 **scalar 0-D vs 1 元素 1-D 广播**（spec.yaml boundary_conditions「标量输入为 0-D」「标量输入为 1 元素 1-D」
+ `broadcast.kind=numpy` 仅 scalar 广播）：lr/l1/l2/lr_power 在两种标量形态下均被正确**按 1 元素读取并广播到张量
shape**，三输出 var/accum/linear 数值与 CPU golden 一致，且两形态输出完全一致。

---

## 2. 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | ✅ 通过 | bisheng / ASC 工具链，`--npu-arch=dav-2201`，无错误 |
| NPU 运行 | ✅ 通过 | 2 种标量形态(0-D / [1]) × 4 个 64 对齐 shape = **8 次真机运行**全部成功，无 507035 等异常 |
| 三输出精度比对 | ✅ 通过 | var/accum/linear 全元素满足 **spec 组合 rtol+atol(9.77e-4)**，两形态均 100% pass |
| **0-D vs [1] 跨形态字节一致** | ✅ 通过 | 4 shape × 3 输出 = **12/12 输出 NPU 字节完全相同**（0d == 1d） |
| 标量 .bin 载荷一致 | ✅ 验证 | 0-D(`shape ()`) 与 [1](`shape (1,)`) 的 lr/l1/l2/lr_power `.bin` 均恰好 **2 字节(1 fp16)** |
| host 侧解析一致 | ✅ 验证（代码+实测） | 主线 tiling/infershape 仅读 var/accum/linear/grad shape，标量 shape 从不参与（见 §4） |

**穿刺目标：✅ 全部达成。** scalar 0-D 与 [1] 两形态在 host 与 kernel 侧均按 1 元素读取并广播，
数值正确且两形态输出逐字节一致。

---

## 3. NPU 运行证据

精度标准（spec.yaml `numerical_tolerance.per_dtype.float16` = {rtol: 9.77e-4, atol: 9.77e-4}）。
**权威判定 = 组合 rtol+atol 逐元素**：`|act−gold| ≤ atol + rtol·|gold|` 全元素成立（等价 numpy.allclose；
spec 同时给出 atol 即为正确处理 golden 近零元素，见 §5 发现）。golden 按 spec formula 在 **fp64** 实现
（对标 canndev `apply_ftrl_d.py`），三输出全比对。同时报告社区 MERE/MARE 作信息项。

### 3.1 标量形态 = 0-D（`np.array(v, fp16)`，shape `()`）

| totalElements | tiling(coreNum/blockFactor/usedCores/ubFactor) | var (combined / max_abs / MERE / MARE) | accum | linear | 判定 |
|--------------|-----------------------------------------------|----------------------------------------|-------|--------|------|
| 64    | 40 / 64 / 1 / 512    | 64/64 / 5.86e-5 / 1.78e-4 / 4.49e-4 | 64/64 / 7.08e-4 / 1.76e-4 / 4.51e-4 | 64/64 / 4.72e-4 / 1.53e-4 / 4.22e-4 | ✅ PASS |
| 1024  | 40 / 64 / 16 / 512   | 1024/1024 / 6.04e-5 / 1.80e-4 / 4.73e-4 | 1024/1024 / 9.62e-4 / 1.64e-4 / 4.83e-4 | 1024/1024 / 8.48e-4 / 1.73e-4 / 4.72e-4 | ✅ PASS |
| 4096  | 40 / 128 / 32 / 512  | 4096/4096 / 1.19e-4 / 1.74e-4 / 6.48e-4 | 4096/4096 / 9.77e-4 / 1.70e-4 / 4.87e-4 | 4096/4096 / 8.69e-4 / 1.75e-4 / 4.84e-4 | ✅ PASS |
| 65536 | 40 / 1664 / 40 / 512 | 65536/65536 / 1.22e-4 / 1.76e-4 / 2.90e-2† | 65536/65536 / 9.77e-4 / 1.68e-4 / 4.86e-4 | 65536/65536 / 9.70e-4 / 1.76e-4 / 1.42e-2† | ✅ PASS |

### 3.2 标量形态 = 1 元素 1-D（`np.array([v], fp16)`，shape `(1,)`）

| totalElements | tiling(coreNum/blockFactor/usedCores/ubFactor) | var (combined / max_abs / MERE / MARE) | accum | linear | 判定 |
|--------------|-----------------------------------------------|----------------------------------------|-------|--------|------|
| 64    | 40 / 64 / 1 / 512    | 64/64 / 5.86e-5 / 1.78e-4 / 4.49e-4 | 64/64 / 7.08e-4 / 1.76e-4 / 4.51e-4 | 64/64 / 4.72e-4 / 1.53e-4 / 4.22e-4 | ✅ PASS |
| 1024  | 40 / 64 / 16 / 512   | 1024/1024 / 6.04e-5 / 1.80e-4 / 4.73e-4 | 1024/1024 / 9.62e-4 / 1.64e-4 / 4.83e-4 | 1024/1024 / 8.48e-4 / 1.73e-4 / 4.72e-4 | ✅ PASS |
| 4096  | 40 / 128 / 32 / 512  | 4096/4096 / 1.19e-4 / 1.74e-4 / 6.48e-4 | 4096/4096 / 9.77e-4 / 1.70e-4 / 4.87e-4 | 4096/4096 / 8.69e-4 / 1.75e-4 / 4.84e-4 | ✅ PASS |
| 65536 | 40 / 1664 / 40 / 512 | 65536/65536 / 1.22e-4 / 1.76e-4 / 2.90e-2† | 65536/65536 / 9.77e-4 / 1.68e-4 / 4.86e-4 | 65536/65536 / 9.70e-4 / 1.76e-4 / 1.42e-2† | ✅ PASS |

> 列说明：`combined` = 组合 rtol+atol 通过元素数 / 总数（权威判定）；`max_abs` = 全元素最大绝对误差；
> `MERE`/`MARE` = 社区相对误差均值/最大值（信息项）。† 见 §5 发现：N=65536 的 var/linear 纯 MARE 飙升
> 完全来自 golden 近零元素（绝对误差仅 fp16 ULP 量级），组合 rtol+atol 仍 100% 通过。

### 3.3 跨形态字节级一致（核心证据）

`cmp -s` 逐字节比对 **0-D vs [1]** 的 NPU 输出：

```
N=64    var_out/accum_out/linear_out : 0d == 1d  (byte-identical) ✅
N=1024  var_out/accum_out/linear_out : 0d == 1d  (byte-identical) ✅
N=4096  var_out/accum_out/linear_out : 0d == 1d  (byte-identical) ✅
N=65536 var_out/accum_out/linear_out : 0d == 1d  (byte-identical) ✅
```

**12/12 输出逐字节相同** ⇒ 标量形态（0-D / [1]）对 NPU 计算结果**零影响**，证明两形态读取/广播路径完全一致。

- 4 shape 均为 64(=256B/fp32) 倍数 → PAD_TAIL=0 对齐零开销路径（nDma==nComp==currentNum，无尾块 pad / 无 Duplicate 缺口）。
- 复现：`source $ASCEND_HOME_PATH/set_env.sh && bash run.sh`（编译 + 2 形态 × 4 shape NPU 运行 + 三输出比对 + 跨形态字节比对，退出码 0）。

---

## 4. host 侧「0-D vs [1] 解析一致」确认（代码级）

主线对标量 shape 的处理路径（`experimental/optim/apply_ftrl/op_host/`）：

- **tiling**（`apply_ftrl_tiling.cpp::GetShapeInfo`）：仅读取 `GetInputShape(0..3)` = var/accum/linear/grad
  用于 `totalElements`、dtype 与 shape 一致性校验；**lr/l1/l2/lr_power（输入索引 4..7）从不被读取**，
  故其 shape 为 0-D 还是 [1] 对 tiling 无任何影响。`EnsureNotScalar` 仅作用于 **var**（input0）的 0-D 退化，
  与标量端口无关。
- **infershape**（`apply_ftrl_infershape.cpp::InferShape4ApplyFtrl`）：同样仅校验 var/accum/linear/grad，
  `var_out.shape = var.shape`；标量端口不参与。
- **kernel**（`apply_ftrl_probe_kernel.asc::Init`）：`lrGm.SetGlobalBuffer((__gm__ T*)lr, 1)` +
  `GetValue(0)` —— 无论 0-D 还是 [1]，GM 载荷均为 1 个 fp16，读取路径完全一致，
  随后经 `Muls`/`Adds` 标量广播到整张量。

⇒ 0-D 与 [1] 在 host 与 kernel 两侧均解析为「1 元素标量」，与本穿刺实测的字节一致结果互证。

---

## 5. 关键发现（供迭代三整合 + 测试设计参考）

### 发现 1 — scalar 广播两形态行为完全等价（穿刺目标，已证）

0-D（`shape ()`）与 [1]（`shape (1,)`）的 fp16 标量 `.bin` 均序列化为恰好 1 个元素(2 字节)，
GM 载荷字节相同；kernel 按 1 元素读取并广播。**NPU 三输出逐字节一致（12/12）**，
两形态在功能与数值上完全等价。迭代三的 scalar 广播全覆盖用例可只实现一份计算逻辑，
0-D / [1] 仅在数据构造层区分。

### 发现 2 — N=65536 var/linear 的纯 MARE 飙升是 golden 近零元素的指标伪命中（非 kernel 缺陷，复现迭代一发现3）

- 最差 MARE 元素：var `gold=6.9e-7, act=7.2e-7, abs_err=2.3e-8`（远低于 fp16 ULP），
  linear `gold=-2.2e-6, abs_err=3.2e-8`；rel 被 `/(|gold|+1e-7)` 放大成 2.9e-2 / 1.4e-2。
- 纯相对 MARE 失败元素：var **仅 2/65536**、linear **仅 1/65536**，**全部 `|gold|<1e-2`**。
- 全元素 **max_abs_err ≤ fp16 ULP**（var 1.22e-4 / linear 9.70e-4 / accum 9.77e-4）。
- **spec 组合 rtol+atol（9.77e-4）：三输出 65536/65536 = 100% 通过**（spec 的 atol 字段正为此设计）。
- accum（恒 ≥0.5，无近零）即使大 N 也 MARE=4.86e-4 ✅，进一步印证飙升只发生在 FTRL 天然近零的 var/linear。

**建议（供 tester / ST·UT 设计）**：fp16 精度判定应采用 spec 的**组合 rtol+atol**（`|act−gold| ≤ atol + rtol·|gold|`），
而非纯相对 MERE/MARE；或对 `|gold|` 近零元素改用绝对容差。本穿刺的 verify_result.py 已落地组合 rtol+atol 为权威判定，
MERE/MARE 保留为信息项。

---

## 6. 工程信息

- **目录**：`experimental/optim/apply_ftrl/probe/apply_ftrl_scalar_broadcast/`
- **核心文件**：
  - `op_kernel/apply_ftrl_probe_kernel.asc` — `ApplyFtrl<half, PAD_TAIL=false, HAS_L1=true>` kernel（fp32 内算 + 标量 1 元素读取广播 + 完整 sign/gate）
  - `op_kernel/apply_ftrl_probe_tiling.h` — TilingData + 对齐常量（kCmpAlignElemFp32=64 / kUbBlockSizeFp16=16）
  - `op_host/apply_ftrl_probe.asc` — host main + 多核 tiling（blockFactor 对齐 64）+ `<<<>>>` 启动（8 输入 / 3 输出）
  - `scripts/gen_data.py`（0-D/[1] 双形态标量构造）/ `golden.py`（fp64 FTRL golden）/ `verify_result.py`（组合 rtol+atol + MERE/MARE）
  - `CMakeLists.txt` / `run.sh`（2 形态 × 4 shape NPU 运行 + 跨形态字节比对）
- **复现**：`source $ASCEND_HOME_PATH/set_env.sh && bash run.sh`（退出码 0）
- **穿刺判定（PLAN.md 穿刺3）**：✅ 成功（NPU 真机两形态三输出全比对通过 + 0d/1d 字节一致）→ 代码逻辑可复用，
  迭代三 scalar 广播全覆盖直接承接本穿刺结论（发现 1），精度判定采用组合 rtol+atol（发现 2）。
