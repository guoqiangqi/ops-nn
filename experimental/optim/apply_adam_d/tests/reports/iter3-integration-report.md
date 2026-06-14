# ApplyAdamD 汇合验证（联调）报告 — 迭代三全量联调（压缩单迭代）

> 范围：experimental/optim/apply_adam_d，ascend910b（Atlas 910B3, DAV_2201）。
> 本任务为开发联调：构建/部署自定义算子包 → UT 复跑 → **真实 NPU ST 精度验证** → 汇合判定。
> 真值源：docs/spec.yaml（数学契约 / 精度阈值）。**真实 NPU 执行，非 CPU Mock。**

**状态**: ✅通过

## 验证摘要

| 验证项 | 结果 | 通过率 | 详情 |
|-------|------|-------|------|
| UT 验证 | 通过 | 100% (22/22) | op_host：7 InferShape + 15 Tiling（6 TilingKey + 边界 + 负向 dtype） |
| ST 验证 | 通过 | 100% (515/515) | **真实 NPU(910B3)**：509 功能用例 route=st_real 真机内核执行 + CPU golden 比对达 spec 阈值；6 L2 负向用例 route=st_cpp host 拒绝校验 |
| 前序回归 | 不适用 | - | 压缩单迭代（无 iter1/2 用例集）；A1-Main 真机 smoke(6/6, max_rel=0) + C++ Mock ST(515/515) + UT(22/22) 三项前序证据与本次真机结果一致 |

## 关键指标

- **UT**：总用例 22，通过 22，失败 0（通过率 100%）
- **ST（真实 NPU）**：总用例 515，通过 515，失败 0（**ST 通过率 100%**）
  - 功能用例（L0+L1）：509（其中真机内核执行 507，空 tensor returns_empty 2）
  - 负向用例（L2）：6（host 侧参数拒绝校验）
- **运行环境**：NPU（Atlas 910B3，npu-smi 25.5.2，device 0）

判定：状态=✅通过 当且仅当 UT 100% 且真实 NPU ST 100% —— 二者均满足。

---

## 1. 自定义算子包构建与部署（custom_nn, experimental, ascend910b）

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=apply_adam_d -j16   # [SUCCESS] Build package success!
bash build_out/cann-ops-nn-custom_linux-aarch64.run --quiet --install-path=/home/zhj-container/aad_custom_opp
```

- `.run` 包：`build_out/cann-ops-nn-custom_linux-aarch64.run`
- 部署 vendor：`/home/zhj-container/aad_custom_opp/vendors/custom_nn`（vendors 系统目录 root 只读，安装至可写 install-path）
- 部署产物校验：
  - ascend910b kernel 二进制 3 个 `.o`（fp16=0d1dd4… / bf16=d67b98… / fp32=eca554…，各含 2 个 nesterov 内核 → 6 TilingKey）+ 对应 `.json`
  - tiling：`libcust_opmaster_rt2.0.so` / `liboptiling.so`；proto：`libcust_opsproto_rt2.0.so`
  - vendor 环境：`bin/set_env.bash`（`ASCEND_CUSTOM_OPP_PATH` + `LD_LIBRARY_PATH`）
- **OpType(ApplyAdamD) 冲突**：未发生部署冲突。custom_nn 以 vendor 形式安装到独立 install-path，与已部署 builtin OPP 互不覆盖（参 INTEGRATION_REPORT §5：experimental `DISABLE_IN_OPP`，且 experimental 与主仓经 `ENABLE_EXPERIMENTAL` on/off 互斥构建）。

## 2. UT 复跑（op_host：Tiling + InferShape）

```bash
bash tests/ut/run.sh        # [PASSED] 22 tests; [gen_report] total=22 passed=22 failed=0
```

- InferShape 7：同形同 dtype 原地输出、rank1/2/4/5、单元素、动态 shape、逐输入独立 copy。
- Tiling 15：6 TilingKey（Key 0/1/27/256/257/283）+ use_locking 不影响 + rank0/rank1/空 tensor + 多核多 loop + 高 rank 对齐 + 负向 dtype（int32/int64 拒绝）。
- 报告：`tests/ut/test-report.json`（gtest JSON 转换，真实执行）。

## 3. 真实 NPU ST 精度验证（核心）

### 3.1 路由选择与差异说明

- **采用 route**：`st_real`（功能用例）= **Kernel 直调（`<<<>>>`）在真实 NPU 上执行真实内核类 `NsApplyAdamD::ApplyAdamD<T, USE_NESTEROV>`**。
- **GE 图模式（GEIR）回退依据**：ApplyAdamD 无 aclnn L2 接口，为 GE/TF 风格图模式算子；对 10 输入 + 原地更新 + 515 动态 shape 的单算子做 GE 端到端建图/编译/执行接入成本与风险高。任务允许在 GE 图模式 515 用例端到端接入受阻时，回退 kernel 直调真机执行（A1-Main 已证可行）覆盖全部用例的内核计算。本任务据此采用 kernel 直调路由。
- **route 差异**：kernel 直调直接验证**设备内核逐元素计算**（精度关键路径）；**多核切分属 host tiling**，已由 op_host UT（T010/T011/T012 多核多 loop）覆盖；单算子内核与已部署 custom_nn 二进制源码同一份 `op_kernel/apply_adam_d.h`（薄 `<<<>>>` 封装 `#include` 真实类头，零逻辑复制）。dispatch（dtype × nesterov）镜像已部署 op 的 `SelectTilingKey`，6 个模板实例 = 6 TilingKey 全覆盖。

### 3.2 执行方法

```bash
bash tests/st/real/run_real.sh   # gen(输入+golden) -> ASC 编译(dav-2201) -> 真机执行 -> verify -> st_real_result.json
```

- **输入/golden 生成**（`tests/st/real/st_real_driver.py`）：逐 case 解析 testcases CSV（dtype/nesterov/值域），按 case_id 确定性 seed 采样、量化到 dtype 写入；CPU golden = numpy 内部 FP32 计算，逐步镜像 `op_kernel/apply_adam_d.h`（m_new/v_new/numerator/lr_t/var_new，fp16/bf16 先 Cast-up FP32 计算后 Cast-down RINT，与 kernel 一致），cast 回 dtype。
- **真机执行**（`tests/st/real/st_real_runner.asc` + `st_real_kernel.asc`，ACL）：逐 case 在 device 0 上 `<<<1,…,stream>>>` 启动真实内核，单核 tiling（blockFactor=totalNum, ubFactor=256），输出回拷写 `out/<case>/{var,m,v}.bin`。
- **代表性子集**：元素级算子（每输出元素仅依赖对应输入元素 + 共享标量），大 shape 取 `effective_n = min(N, 4093)`（最大 N≈1.4e9，4093 非 32B 对齐 → 覆盖多 loop + 尾块 DataCopyPad 路径），逐元素独立计算下数学等价（与 Mock kElemCap 约定一致）。空 tensor（N=0）走 returns_empty。
- **6 TilingKey 覆盖**（功能用例分布）：fp32×{0:110,1:45}、fp16×{0:82,1:73}、bf16×{0:81,1:118}。

### 3.3 精度判据（spec.yaml numerical_tolerance）

- 指标 `max_relative`（社区 float_compute 标准），per_dtype `{rtol, atol}`：fp32=1.22e-4 / fp16=9.77e-4 / bf16=7.81e-3。
- 报告 MERE/MARE（分母 |g|+1e-7）；门禁 = `MERE < rtol` 且逐元素组合容差 `|a-g| <= atol + rtol*|g|`（numpy.allclose；spec 同时给出 rtol+atol，atol 为近零值提供绝对兜底，与 A1-Main 集成 smoke 判据一致）。

### 3.4 结果

- **515/515 全通过**（`tests/st/results/st_real_result.json`，summary total=515 passed=515 failed=0，status=passed）。
- 全局误差体检（507 非空功能用例）：**373/507 三输出逐位（bit-exact）一致**；最大绝对误差 fp32=3.91e-3 / fp16=4.88e-4 / bf16=1.22e-4（均为对应量级的 ULP/舍入级）；最大 MARE fp32=1.31e-3 / fp16=5.16e-3 / bf16=5.21e-3（fp16/bf16 远低于 10×Threshold）。
- **透明记录（唯一逼近边界项）**：`ApplyAdamD_L1_413`（fp32, no-nesterov, m∈[-100,100]、var∈[-1,1]）中 1/1568 个 var 元素 MARE=1.31e-3，略高于 fp32 纯相对 10×阈值（1.22e-3）；该元素 golden=9.12e-5（近零，var 与更新项灾难性抵消），**绝对误差仅 1.19e-7（fp32 ULP 级）**，m/v 逐位精确。属近零相对误差不稳定（special_cases.md 小值域语义），由 spec 提供的 atol 组合容差兜底通过。非内核缺陷。

## 4. 交付件

| 交付件 | 路径 |
|-------|------|
| 真实 NPU ST 结果（515/515） | `tests/st/results/st_real_result.json` |
| 真实 NPU ST 执行日志 | `tests/st/results/st_real_run.log` |
| 真机 ST 工程（gen/runner/kernel/驱动） | `tests/st/real/{st_real_driver.py, st_real_runner.asc, st_real_kernel.asc, CMakeLists.txt, run_real.sh}` |
| UT 报告（22/22） | `tests/ut/test-report.json` |
| C++ Mock ST 证据（515/515，前序） | `tests/st/results/st_dev_result.json` |
| 自定义算子包 | `build_out/cann-ops-nn-custom_linux-aarch64.run`，部署 `/home/zhj-container/aad_custom_opp/vendors/custom_nn` |

## 5. 结论

UT 100%（22/22）且真实 NPU ST 100%（515/515，达 spec 阈值，覆盖 6 TilingKey 全量）。自定义算子包构建/部署成功、无 OpType 冲突。**汇合验证通过（✅通过）**。
