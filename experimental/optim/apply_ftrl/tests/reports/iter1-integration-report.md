# ApplyFtrl 迭代一 联调验证报告（汇合验证）

- **算子**: apply_ftrl (OpType: ApplyFtrl)
- **目标芯片**: ascend910b (DAV_2201)
- **迭代编号**: 1
- **运行环境**: NPU 实测（8× Ascend 910B3，device 0，VECTOR_CORE_NUM=40）
- **验证日期**: 2026-06-15
- **CANN**: /usr/local/Ascend/cann-9.0.0

---

## 状态

**状态**: ✅通过

UT（CPU 孪生）与 ST（真实 NPU 直调主线 kernel）全部通过，ST 通过率 = 100%。本轮未发现 kernel 缺陷，未修改主线 `op_kernel/apply_ftrl.h`。

---

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT 验证 | ✅通过 | 通过率: 100% (op_host 19/19 + op_kernel 1/1，CPU 孪生 tikicpulib，无需 NPU) |
| ST 验证 | ✅通过 | 通过率: 100% (8/8，真实 NPU 运行主线 kernel，三输出 var/accum/linear 对 fp64 CPU golden 比对) |
| 前序回归 | 不适用 | 本算子首个迭代（iter1），无前序迭代用例 |

---

## 关键指标

- **UT 总用例数**: 20，通过: 20，失败: 0
  - op_host（Tiling + InferShape，gtest + CANN registry）: 19/19
  - op_kernel（CPU 孪生 `ICPU_RUN_KF` 直跑主线 kernel）: 1/1
- **ST 总用例数**: 8，通过: 8，失败: 0
- **ST 通过率**: 100%

---

## ST 验证细节（真实 NPU）

被测对象：主线 `op_kernel/apply_ftrl.h` 的 `NsApplyFtrl::ApplyFtrl<half, PAD_TAIL, HAS_L1>`（与正式算子构建编译的同一份 kernel 计算源码），经 NPU Kernel 直调（`<<<>>>`）在真实 910B3 上运行，三输出（`var`→var_out 端口、`accum`/`linear` 原地写回各自输入 GM，Ref Tensor）回读后与 fp64 CPU golden 比对。

精度标准（spec.yaml §4.4 / fp16 浮点社区单标杆 MERE/MARE）：
- Threshold = 2^-10 ≈ 9.766e-4
- PASS 条件：MERE < Threshold (9.766e-4) 且 MARE < 10×Threshold (9.766e-3)
- 近零 golden 鲁棒化：对 |golden| < 2e-3 的元素改用绝对容差 atol=2e-3 判定（probe/PROBE_SUMMARY.md #3：MERE/MARE 对近零 golden 分母趋零会虚高，故对近零元素用绝对容差，非近零元素仍按标准相对误差计入——未放宽真实误差判定）。空 Tensor（0 元素）直接 PASS。

| 用例 | N | PAD_TAIL | HAS_L1 | l1 | 覆盖路径 | 结果（var/accum/linear） |
|------|---|----------|--------|----|---------|--------------------------|
| C01_aligned_l1 | 256 | 0 | 1 | 0.01 | 256B 对齐主路径 | PASS / PASS / PASS |
| C02_aligned_1024_l1 | 1024 | 0 | 1 | 0.01 | 对齐多核 | PASS / PASS / PASS |
| C03_tail_4097_l1 | 4097 | 1 | 1 | 0.01 | 非对齐尾块（两级尾块对齐修复回归） | PASS / PASS / PASS |
| C04_tail_12716_l1 | 12716 | 1 | 1 | 0.005 | 非对齐尾块 + 满核（usedCores=40） | PASS / PASS / PASS |
| C05_l1zero_fastpath | 1024 | 0 | 1 | 0.0 | l1==0 运行期快路 | PASS / PASS / PASS |
| C06_hasl1_0_compile | 4097 | 1 | 0 | 0.0 | HAS_L1=0 编译期快路 + 尾块 | PASS / PASS / PASS |
| C07_small_tail_257 | 257 | 1 | 1 | 0.01 | 小规模非对齐尾块 | PASS / PASS / PASS |
| C08_empty_tensor | 0 | 0 | 1 | 0.01 | 空 Tensor 短路 | PASS / PASS / PASS |

### 实测精度（每用例三输出 MERE / MARE / max_abs）

| 用例 | var (MERE/MARE) | accum (MERE/MARE) | linear (MERE/MARE) |
|------|------------------|--------------------|---------------------|
| C01 | 1.804e-4 / 4.544e-4 | 1.603e-4 / 4.334e-4 | 1.876e-4 / 4.665e-4 |
| C02 | 1.763e-4 / 4.732e-4 | 1.639e-4 / 4.833e-4 | 1.725e-4 / 4.719e-4 |
| C03 | 1.719e-4 / 4.759e-4 | 1.712e-4 / 4.815e-4 | 1.732e-4 / 4.781e-4 |
| C04 | 1.728e-4 / 4.819e-4 | 1.678e-4 / 4.857e-4 | 1.758e-4 / 4.858e-4 |
| C05 | 1.732e-4 / 4.776e-4 | 1.639e-4 / 4.833e-4 | 1.725e-4 / 4.719e-4 |
| C06 | 1.740e-4 / 4.859e-4 | 1.712e-4 / 4.815e-4 | 1.732e-4 / 4.781e-4 |
| C07 | 1.771e-4 / 4.650e-4 | 1.633e-4 / 4.541e-4 | 1.698e-4 / 4.633e-4 |
| C08 | 空（0 elem，PASS） | 空（0 elem，PASS） | 空（0 elem，PASS） |

所有用例三输出 MERE 均 ≤ ~1.9e-4（< 9.766e-4 限值约 5 倍裕量）、MARE 均 ≤ ~4.9e-4（< 9.766e-3 限值约 20 倍裕量），且全部用例 `nz_fail=0`（无近零元素超出绝对容差）。两级尾块对齐修复在 NPU 上回归通过：C03/C04/C07 尾块路径无 507035 向量核异常崩溃，精度达标。

---

## UT 验证细节（CPU 孪生）

| 套件 | 用例数 | 通过 | 说明 |
|------|--------|------|------|
| ApplyFtrlInfershapeTest | 8 | 8 | InferShape（含 4 类错误 shape 校验） |
| ApplyFtrlTilingTest | 11 | 11 | Tiling（多核/UB 切分/小 shape/空 Tensor/fp16-fp32-bf16/PAD_TAIL TilingKey/4 类错误校验） |
| ApplyFtrlKernelTest | 1 | 1 | op_kernel CPU 孪生 `ICPU_RUN_KF` 直跑主线 kernel（fp16 HasL1 对齐主路径） |

---

## NPU 执行证据（可追溯）

| 证据 | 路径 |
|------|------|
| ST NPU 运行日志（编译 + 8 用例 NPU 运行 + 三输出精度比对全文） | `experimental/optim/apply_ftrl/tests/reports/logs/iter1-st-npu-run.log` |
| UT CPU 孪生运行日志（op_host 19 + op_kernel 1 全文） | `experimental/optim/apply_ftrl/tests/reports/logs/iter1-ut-cpu-twin.log` |
| ST 工程（编译并真实运行主线 kernel） | `experimental/optim/apply_ftrl/tests/st/npu_kernel_direct/` |
| 复跑命令（ST） | `cd experimental/optim/apply_ftrl/tests/st/npu_kernel_direct && source $ASCEND_HOME_PATH/set_env.sh && bash run.sh` |
| 复跑命令（UT） | `cd experimental/optim/apply_ftrl && bash tests/ut/run.sh` |

NPU 设备实测证据（摘自 ST 日志）：`aclrtGetDeviceInfo(VECTOR_CORE_NUM)=40`（910B3 真实核数），`aclrtSetDevice(0)` 成功，`aclrtSynchronizeStream` 返回 ACL_SUCCESS，输出经 `aclrtMemcpy(DEVICE_TO_HOST)` 回读后比对。非 Mock、非 CPU 孪生。

---

## 结论

迭代一汇合验证通过：
1. ST 在真实 NPU（910B3）运行 8 用例，三输出 var/accum/linear 全部满足 fp16 精度，通过率 = 100%。
2. UT（op_host 19/19 + op_kernel 1/1）通过率 100%。
3. 两级尾块对齐修复在 NPU 上回归确认有效（C03/C04/C07 尾块路径无 507035 崩溃，精度达标）。
4. 本轮未发现 kernel 缺陷，未修改主线 `op_kernel/apply_ftrl.h`，故无需重跑正式包构建。
