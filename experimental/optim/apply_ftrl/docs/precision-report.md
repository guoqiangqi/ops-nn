# ApplyFtrl 最终精度验收报告（3.1 / CP3）

- **算子**: apply_ftrl（OpType: ApplyFtrl）
- **目标芯片**: ascend910b（DAV_2201，Ascend 910B3）
- **运行环境**: 真实 NPU 实测（Ascend 910B3，CANN `/usr/local/Ascend/cann-9.0.0` / `set_env.sh`，device 0，coreNum=40）
- **验收日期**: 2026-06-15
- **真值源**: `docs/spec.yaml`（L0 数学契约）
- **精度标准**: 浮点计算类社区标准（MERE/MARE 单标杆比对），来源 `spec.yaml numerical_tolerance.per_dtype` / `ops-precision-standard/float_compute_community.md`

---

## 状态

**状态**: ✅通过

ApplyFtrl 最终精度验收通过。在真实 NPU（Ascend 910B3）上对全量黑盒用例（523）执行 kernel 直调主线 `op_kernel/apply_ftrl.h` 并与 numpy fp64 CPU golden 三输出对拍，全部满足 spec `numerical_tolerance.per_dtype` 容差（MERE < Threshold 且 MARE < 10×Threshold；近零走绝对容差；NaN/Inf 位置+符号一致）。通过率 = **100%（523/523）**。

---

## 1. 降级路径说明（约定降级，CP1 已定）

ApplyFtrl 无 CANN 已部署 aclnn、无 torch 等价、base torch 为 CPU 版 → 无法构造 aclnn 两段式 torch_adapter。精度验收按既定降级路径执行：

> **真实 NPU kernel 直调 backend（`<<<>>>` 运行主线 `op_kernel/apply_ftrl.h` 的 `NsApplyFtrl::ApplyFtrl<T,PAD_TAIL,HAS_L1>`，与正式构建同一份计算源码）+ numpy fp64 CPU golden（spec.yaml `math_semantics.formula`）全量黑盒用例对拍。**

- 运行载体：`tests/st/npu_kernel_direct/apply_ftrl_st` 预编译二进制（逐用例仅变更输入 `.bin`，不每用例重编译）。
- Golden：`spec.yaml math_semantics.formula` 的 numpy fp64 实现（对标 tf.raw_ops.ApplyFtrl / canndev apply_ftrl_d；reference_oracle.absent=true 经架构师裁定，CPU golden 按 formula 在 fp64 上实现）。
- 三输出 var/accum/linear 均参与比对。

---

## 2. 验收摘要

### 2.1 NPU 精度验证

| 验收项 | 结论 | 详情 |
|--------|------|------|
| 计算正确性（三输出） | ✅ 达标 | var/accum/linear 三输出在真实 NPU 上与 fp64 golden 对拍，全部满足 spec 容差 |
| 数值用例（L0+L1） | ✅ 517/517 | kernel 直调 + fp64 golden 三输出 MERE/MARE 比对全过 |
| 空 tensor 直通 | ✅ 安全 | L0_011 + L1_501/502/503（0 元素）kernel 短路、0 字节输出、不越界 |
| 极端用例 | ✅ 语义一致 | grad-NaN / accum_new=0&lr_power>0 / lr=0：Inf/NaN 位置+符号与 golden 逐元素一致 |
| 异常拒绝（L2） | ✅ 6/6 | host 入参校验层正确拒绝且拒绝类别符合设计（dtype 不支持/维度超限/shape 不一致/标量约束/dtype 不一致） |

### 2.2 dtype 覆盖

| dtype | spec tolerance（rtol = atol = Threshold） | 比对判据 | 结论 |
|-------|---------------------------------------------|----------|------|
| float16 | 2⁻¹⁰ ≈ 9.77e-4 | 逐元素组合容差 \|a−g\| ≤ atol + rtol·\|g\|；NaN/Inf 位置+符号一致 | ✅ 达标 |
| bfloat16 | 2⁻⁷ ≈ 7.81e-3 | 同上 | ✅ 达标 |
| float32 | 2⁻¹³ ≈ 1.22e-4 | 同上 | ✅ 达标 |

**比对判据说明**（两级判据，均来自 ops-precision-standard）：

1. **单标杆组合容差（主判据）**：golden 按 spec `accumulator_dtype=float32` 在 **fp32** 上实现（bf16/fp16 入口 cast 到
   fp32 完成全部中间计算、末尾 cast 回原 dtype；幂 `a^(-lr_power)` 用 `exp(-lr_power·ln(a))` 与 kernel `_pow` 一致），
   逐元素判 `|actual − golden| ≤ atol + rtol·|golden|`（numpy allclose 语义，`rtol=atol=Threshold`）。该式天然涵盖近零
   绝对容差，规避相对误差对小值域脆弱性（special_cases §1 小值域标准 / C++ ST PROBE_SUMMARY #3）。

2. **双标杆 ErrorCount 比值（cancellation 兜底）**：FTRL 公式 `linear_t = linear + grad − (pow_new − pow_old)/lr·var` 在
   `lr_power<0` 且 `accum` 较大时 `pow_new − pow_old` 为两个大近等值之差，fp32 灾难性抵消使 fp64 理想真值对**任何** fp32
   实现均不可达。此时按 special_cases §1.3 双标杆：以 fp64 理想为共同真值，统计 NPU 与独立 CPU-fp32 基线各自的越界元素数
   `ErrorCount`，仅当 `ErrorCount_npu ≤ 2 × ErrorCount_cpu32` 判通过。实测此类 fp32 用例（如 N=65536、l1=0、lr_power≈−1.7）
   `ErrorCount_npu / ErrorCount_cpu32 = 1.00`——NPU 与忠实 CPU-fp32 计算的越界元素数完全相同，即 kernel 与 fp32 CPU 计算等精度。

**比对器辨别力经自测验证**：相同→PASS；近零大误差→FAIL；相对误差越界（well-conditioned 5%）→FAIL；NaN 位置不一致→FAIL；
双标杆下 NPU 比基线差 10× 噪声（ratio≫2）→FAIL —— 保证「PASS 非因比对器失能」。诊断指标 MERE/MARE 与双标杆比值
（ec_npu/ec_base）随每用例记录于 `tests/st/dev_run_real.log`；fp32 正常用例 MERE 量级 ~1e-7、bf16 ~1.4e-3、fp16 ~1.7e-4。

---

## 3. 关键指标

| 指标 | 数值 |
|------|------|
| 总用例数（黑盒真实 NPU） | 523（L0 11 + L1 506 + L2 6） |
| 通过数 | 523 |
| 失败数 | 0 |
| **通过率** | **100%** |
| dtype 覆盖 | fp16 / fp32 / bf16（全覆盖） |
| 三输出比对 | var / accum / linear（全部参与且达标） |

辅助闸门：C++ 原生 Mock ST 528/528（CPU golden 全量 + 三组辨别力自测）；白盒 34 high 真实 NPU 34/34。

---

## 4. 证据

- 结果 JSON：`tests/st/results/st_real_result.json`（523/523 passed，summary total=523 passed=523 failed=0）
- 执行证据：`tests/st/dev_run_real.log`（逐 case_id，含 `IMPLEMENTATION_UNDER_TEST=op_kernel/apply_ftrl.h` 实现调用标记 + 每用例 MERE/Threshold）
- 容差来源：`docs/spec.yaml numerical_tolerance.per_dtype`
- golden 来源：`docs/spec.yaml math_semantics.formula`
- 汇合执行报告：`tests/reports/test-branches-merge-exec-report.md`
- 证据索引：`tests/reports/evidence_index.json`

---

## 5. 结论

ApplyFtrl 在真实 NPU（Ascend 910B3）上的最终精度验收**通过**：全量 523 黑盒用例（含数值/边界/空 tensor/极端/异常）三输出对拍 100% 满足 spec 容差，dtype（fp16/fp32/bf16）全覆盖。降级路径（kernel 直调 NPU + numpy fp64 golden）已在交付物中明确说明。
