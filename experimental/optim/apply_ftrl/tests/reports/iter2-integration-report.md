# ApplyFtrl 迭代二 联调验证报告（汇合验证）

- **算子**: apply_ftrl (OpType: ApplyFtrl)
- **目标芯片**: ascend910b (DAV_2201)
- **迭代编号**: 2
- **运行环境**: NPU 实测（8× Ascend 910B3，device 0，VECTOR_CORE_NUM=40）
- **验证日期**: 2026-06-15
- **CANN**: /usr/local/Ascend/cann-9.0.0

---

## 状态

**状态**: ✅通过

整合后的多 dtype（fp16/fp32/bf16）× TilingKey 分支在真实 NPU 上全部跑通，三输出 var/accum/linear 全比对，ST 通过率 = 100%（24/24）。UT（CPU 孪生）op_host 28/28 + op_kernel 6/6 复跑通过。迭代一 fp16 用例作为本轮 F01–F08 子集同口径回归，无回归。本轮未发现 kernel 缺陷，未修改主线 `op_kernel/apply_ftrl.h` / `op_host`，故无需重跑正式包构建。

---

## 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT 验证 | ✅通过 | 通过率: 100%（op_host 28/28 + op_kernel 6/6，CPU 孪生 tikicpulib，本轮复跑 exit 0） |
| ST 验证 | ✅通过 | 通过率: 100%（24/24，真实 NPU 运行整合后主线 kernel，fp16/fp32/bf16 三 dtype × 分支，三输出 var/accum/linear 对 fp64 CPU golden 比对） |
| 前序回归 | ✅通过 | 迭代一 fp16 8 用例（C01–C08）= 本轮 F01–F08，同口径 NPU 复跑全 PASS，无回归 |

---

## 关键指标

- **UT 总用例数**: 34，通过: 34，失败: 0
  - op_host（Tiling + InferShape，gtest + CANN registry）: 28/28
  - op_kernel（CPU 孪生 `ICPU_RUN_KF` 直跑主线 kernel，fp16/fp32/bf16 三 dtype + 快路 + 尾块）: 6/6
- **ST 总用例数**: 24，通过: 24，失败: 0
  - fp16: 8/8，fp32: 8/8，bf16: 8/8
- **ST 通过率**: 100%

---

## ST 验证细节（真实 NPU，整合后多 dtype）

**被测对象**：整合后主线 `op_kernel/apply_ftrl.h` 的统一计算类 `NsApplyFtrl::ApplyFtrl<T, PAD_TAIL, HAS_L1>`（与正式算子构建编译的同一份 kernel 源码），T ∈ {`half`, `float`, `bfloat16_t`}。经 NPU Kernel 直调（`<<<>>>`）在真实 910B3 上运行，三输出（`var`→var_out 端口、`accum`/`linear` 原地写回各自输入 GM，Ref Tensor）回读后与 fp64 CPU golden 比对。

**工程**：`tests/st/npu_kernel_direct/`（迭代一 fp16-only 工程**复用并扩展**为多 dtype 矩阵）。
- `op_kernel/apply_ftrl_st_kernel.asc`：`#include` 主线 `apply_ftrl.h`，对 12 组合（3 dtype × PAD_TAIL{0,1} × HAS_L1{0,1}）各生成具名 `__global__` 入口（`half/float/bfloat16_t` 三套）。
- `op_host/apply_ftrl_st.asc`：dtype 化（elemBytes fp16/bf16=2、fp32=4；DMA 对齐块 fp16/bf16=16、fp32=8）+ 12 路模板实例分发；张量/标量按原始字节读写，与正式构建 ABI 一致。
- `scripts/{gen_data.py, golden.py, verify_result.py}`：dtype 参数化（fp16/fp32/bf16 数据量化与精度阈值）。

**精度判定口径**（spec.yaml `numerical_tolerance` 组合 rtol+atol；PROBE_SUMMARY 迭代二关键结论 #5）：
- 主判 MERE/MARE（浮点计算类社区单标杆）：PASS = MERE < Threshold 且 MARE < 10×Threshold。
- 近零 golden 鲁棒化：对 |golden| < NEAR_ZERO 的元素改用绝对容差 ATOL 判定（分母趋零会虚高 MARE，非放宽真实误差），非近零元素仍按标准相对误差计入；bf16 的 NEAR_ZERO/ATOL 按 bf16 精度刻度放大至 ~2e-2。
- 空 Tensor（0 元素）直接 PASS。

| dtype | Threshold | MARE 限值 | NEAR_ZERO | ATOL |
|-------|-----------|-----------|-----------|------|
| fp16 | 2⁻¹⁰ ≈ 9.766e-4 | 9.766e-3 | 2e-3 | 2e-3 |
| bf16 | 2⁻⁷ ≈ 7.813e-3 | 7.813e-2 | 2e-2 | 2e-2 |
| fp32 | 2⁻¹³ ≈ 1.221e-4 | 1.221e-3 | 1e-3 | 1.221e-4 |

### 用例矩阵（每 dtype 8 例，覆盖路径一致）

| 用例 | dtype | N | PAD_TAIL | HAS_L1 | l1 | 覆盖路径 | var/accum/linear |
|------|-------|---|----------|--------|----|---------|------------------|
| F01 | fp16 | 256 | 0 | 1 | 0.01 | 256B 对齐主路径 | PASS / PASS / PASS |
| F02 | fp16 | 1024 | 0 | 1 | 0.01 | 对齐多核 | PASS / PASS / PASS |
| F03 | fp16 | 4097 | 1 | 1 | 0.01 | 非对齐尾块（两级尾块对齐） | PASS / PASS / PASS |
| F04 | fp16 | 12716 | 1 | 1 | 0.005 | 非对齐尾块 + 满核（usedCores=40） | PASS / PASS / PASS |
| F05 | fp16 | 1024 | 0 | 1 | 0.0 | l1==0 运行期快路 | PASS / PASS / PASS |
| F06 | fp16 | 4097 | 1 | 0 | 0.0 | HAS_L1=0 编译期快路 + 尾块 | PASS / PASS / PASS |
| F07 | fp16 | 257 | 1 | 1 | 0.01 | 小规模非对齐尾块 | PASS / PASS / PASS |
| F08 | fp16 | 0 | 0 | 1 | 0.01 | 空 Tensor 短路 | PASS / PASS / PASS |
| S01 | fp32 | 256 | 0 | 1 | 0.01 | 256B 对齐主路径（ReinterpretCast 直算） | PASS / PASS / PASS |
| S02 | fp32 | 1024 | 0 | 1 | 0.01 | 对齐多核 | PASS / PASS / PASS |
| S03 | fp32 | 4097 | 1 | 1 | 0.01 | 非对齐尾块（fp32 DMA 块=8） | PASS / PASS / PASS |
| S04 | fp32 | 12716 | 1 | 1 | 0.005 | 非对齐尾块 + 满核（usedCores=40） | PASS / PASS / PASS |
| S05 | fp32 | 1024 | 0 | 1 | 0.0 | l1==0 运行期快路 | PASS / PASS / PASS |
| S06 | fp32 | 4097 | 1 | 0 | 0.0 | HAS_L1=0 编译期快路 + 尾块 | PASS / PASS / PASS |
| S07 | fp32 | 257 | 1 | 1 | 0.01 | 小规模非对齐尾块 | PASS / PASS / PASS |
| S08 | fp32 | 0 | 0 | 1 | 0.01 | 空 Tensor 短路 | PASS / PASS / PASS |
| B01 | bf16 | 256 | 0 | 1 | 0.01 | 256B 对齐主路径（标量借道 Cast） | PASS / PASS / PASS |
| B02 | bf16 | 1024 | 0 | 1 | 0.01 | 对齐多核 | PASS / PASS / PASS |
| B03 | bf16 | 4097 | 1 | 1 | 0.01 | 非对齐尾块 | PASS / PASS / PASS |
| B04 | bf16 | 12716 | 1 | 1 | 0.005 | 非对齐尾块 + 满核（usedCores=40） | PASS / PASS / PASS |
| B05 | bf16 | 1024 | 0 | 1 | 0.0 | l1==0 运行期快路 | PASS / PASS / PASS |
| B06 | bf16 | 4097 | 1 | 0 | 0.0 | HAS_L1=0 编译期快路 + 尾块 | PASS / PASS / PASS |
| B07 | bf16 | 257 | 1 | 1 | 0.01 | 小规模非对齐尾块 | PASS / PASS / PASS |
| B08 | bf16 | 0 | 0 | 1 | 0.01 | 空 Tensor 短路 | PASS / PASS / PASS |

### 实测精度（每用例三输出 MERE / MARE；全部 nz_fail=0）

| 用例 | var (MERE/MARE) | accum (MERE/MARE) | linear (MERE/MARE) |
|------|------------------|--------------------|---------------------|
| F01 | 1.804e-4 / 4.544e-4 | 1.603e-4 / 4.334e-4 | 1.876e-4 / 4.665e-4 |
| F02 | 1.763e-4 / 4.732e-4 | 1.639e-4 / 4.833e-4 | 1.725e-4 / 4.719e-4 |
| F03 | 1.719e-4 / 4.759e-4 | 1.712e-4 / 4.815e-4 | 1.732e-4 / 4.781e-4 |
| F04 | 1.728e-4 / 4.819e-4 | 1.678e-4 / 4.857e-4 | 1.758e-4 / 4.858e-4 |
| F05 | 1.732e-4 / 4.776e-4 | 1.639e-4 / 4.833e-4 | 1.725e-4 / 4.719e-4 |
| F06 | 1.740e-4 / 4.859e-4 | 1.712e-4 / 4.815e-4 | 1.732e-4 / 4.781e-4 |
| F07 | 1.771e-4 / 4.650e-4 | 1.633e-4 / 4.541e-4 | 1.698e-4 / 4.633e-4 |
| F08 | 空（0 elem，PASS） | 空（0 elem，PASS） | 空（0 elem，PASS） |
| S01 | 4.372e-7 / 4.475e-6 | 2.076e-9 / 9.562e-8 | 4.353e-7 / 6.077e-6 |
| S02 | 7.107e-7 / 2.897e-5 | 2.621e-9 / 1.133e-7 | 8.165e-7 / 5.964e-5 |
| S03 | 6.338e-7 / 5.094e-5 | 2.520e-9 / 1.189e-7 | 9.478e-7 / 1.745e-4 |
| S04 | 6.397e-7 / 5.708e-5 | 2.404e-9 / 1.188e-7 | 8.444e-7 / 2.044e-4 |
| S05 | 6.590e-7 / 2.673e-5 | 2.621e-9 / 1.133e-7 | 8.165e-7 / 5.964e-5 |
| S06 | 6.759e-7 / 4.718e-5 | 2.520e-9 / 1.189e-7 | 9.478e-7 / 1.745e-4 |
| S07 | 8.055e-7 / 3.116e-5 | 3.180e-9 / 1.188e-7 | 1.348e-6 / 5.616e-5 |
| S08 | 空（0 elem，PASS） | 空（0 elem，PASS） | 空（0 elem，PASS） |
| B01 | 1.191e-3 / 3.732e-3 | 1.326e-3 / 3.559e-3 | 1.366e-3 / 3.517e-3 |
| B02 | 1.138e-3 / 3.769e-3 | 1.311e-3 / 3.717e-3 | 1.394e-3 / 3.755e-3 |
| B03 | 1.138e-3 / 3.878e-3 | 1.309e-3 / 3.832e-3 | 1.376e-3 / 3.883e-3 |
| B04 | 1.149e-3 / 3.866e-3 | 1.312e-3 / 3.865e-3 | 1.377e-3 / 3.885e-3 |
| B05 | 1.169e-3 / 3.768e-3 | 1.311e-3 / 3.717e-3 | 1.394e-3 / 3.755e-3 |
| B06 | 1.162e-3 / 3.808e-3 | 1.309e-3 / 3.832e-3 | 1.376e-3 / 3.883e-3 |
| B07 | 1.107e-3 / 3.533e-3 | 1.406e-3 / 3.623e-3 | 1.290e-3 / 3.786e-3 |
| B08 | 空（0 elem，PASS） | 空（0 elem，PASS） | 空（0 elem，PASS） |

**裕量小结**（均远低于限值，全部用例 `nz_fail=0`）：
- fp16：MERE ≤ ~1.9e-4（限 9.766e-4，~5× 裕量）、MARE ≤ ~4.9e-4（限 9.766e-3，~20× 裕量）。
- fp32：MERE ≤ ~1.3e-6（限 1.221e-4，~90× 裕量）、MARE ≤ ~2.0e-4（限 1.221e-3，~6× 裕量）；accum 近 bit-exact（MERE ~2e-9）。
- bf16：MERE ≤ ~1.4e-3（限 7.813e-3，~5.5× 裕量）、MARE ≤ ~3.9e-3（限 7.813e-2，~20× 裕量）。

尾块路径（F/S/B 的 03/04/06/07）在 NPU 上无 507035 向量核异常崩溃（日志异常行计数=0），两级尾块对齐在 fp16/fp32/bf16 三 dtype 下均回归通过。

---

## UT 验证细节（CPU 孪生，本轮复跑）

| 套件 | 用例数 | 通过 | 说明 |
|------|--------|------|------|
| ApplyFtrlInfershapeTest | 8 | 8 | InferShape（含 4 类错误 shape 校验） |
| ApplyFtrlTilingTest | 20 | 20 | Tiling（多核/UB 切分/小 shape/空 Tensor/fp16-fp32-bf16/PAD_TAIL TilingKey/错误校验） |
| ApplyFtrlKernelTest | 6 | 6 | op_kernel CPU 孪生 `ICPU_RUN_KF`：fp16/fp32/bf16 核心路径 + HAS_L1=0 快路 + 运行期 l1==0 快路 + fp32 两级尾块对齐 |

---

## 前序回归（迭代一）

迭代一 ST 为 fp16 8 用例（C01–C08）。本轮以**同 shape / 同 PAD_TAIL / 同 HAS_L1 / 同 l1** 重做为 F01–F08（口径与迭代一一致：MERE/MARE + 近零绝对容差），在真实 NPU 上全部 PASS，实测精度与迭代一报告逐项吻合（如 C01↔F01 var 1.804e-4/4.544e-4 完全一致）。整合到多 dtype 主线后 fp16 行为零漂移，**无回归**。

---

## NPU 执行证据（可追溯）

| 证据 | 路径 |
|------|------|
| ST NPU 运行日志（编译 + 24 用例 NPU 运行 + 三输出精度比对全文，异常行计数=0） | `experimental/optim/apply_ftrl/tests/reports/logs/iter2-st-npu-run.log` |
| UT CPU 孪生运行日志（op_host 28 + op_kernel 6，本轮复跑全文） | `experimental/optim/apply_ftrl/tests/reports/logs/iter2-integration-ut-cpu-twin.log` |
| ST 工程（编译并真实运行整合后主线 kernel，多 dtype） | `experimental/optim/apply_ftrl/tests/st/npu_kernel_direct/` |
| 复跑命令（ST 全 dtype） | `cd experimental/optim/apply_ftrl/tests/st/npu_kernel_direct && source $ASCEND_HOME_PATH/set_env.sh && bash run.sh` |
| 复跑命令（ST 单 dtype） | `bash run.sh --dtype fp32`（fp16 / bf16 同理） |
| 复跑命令（UT） | `cd experimental/optim/apply_ftrl && bash tests/ut/run.sh` |

NPU 设备实测证据（摘自 ST 日志）：`aclrtGetDeviceInfo(VECTOR_CORE_NUM)=40`（910B3 真实核数）；满核用例 F04/S04/B04（N=12716）`usedCores=40`，多核真实并行；`aclrtSetDevice(0)` 成功；`aclrtSynchronizeStream` 返回 ACL_SUCCESS；输出经 `aclrtMemcpy(DEVICE_TO_HOST)` 回读后比对。`Built target apply_ftrl_st` 编译成功，日志 `507035 / aclrt.*failed / Segmentation / abort` 计数=0。非 Mock、非 CPU 孪生。

---

## 结论

迭代二汇合验证通过：
1. ST 在真实 NPU（910B3）运行 24 用例（fp16/fp32/bf16 各 8），多 dtype × TilingKey 分支三输出 var/accum/linear 全部满足各自 spec 精度（组合 rtol+atol，近零走绝对容差），通过率 = 100%。
2. UT（op_host 28/28 + op_kernel 6/6）本轮复跑通过率 100%。
3. 迭代一 fp16 用例同口径回归（F01–F08）零漂移，无回归。
4. 两级尾块对齐 + fp32 直算 + bf16 标量借道在三 dtype NPU 上回归确认有效（无 507035 崩溃，精度达标）。
5. 本轮未发现 kernel 缺陷，未修改主线 `op_kernel/apply_ftrl.h` / `op_host`，无需重跑正式包构建。
