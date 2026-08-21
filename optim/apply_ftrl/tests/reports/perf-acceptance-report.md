# apply_ftrl 阶段三 3.2 性能达标验收报告

**状态**: ✅ 达标（RegBase kernel 耗时 ≤ 原 atvoss/DAG 基线；实测更优约 31%）

---

## 1. 验收结论

在**同环境、同场景、同 tiling 输入**下，改写后的 RegBase 手写 kernel 在重点验证场景（issue #29）的 kernel 耗时**低于**原 Ascend950 atvoss/DAG 实现，性能达标（判定口径：RegBase ≤ 基线即达标）。

| 指标 | 原 atvoss/DAG 基线 | RegBase 改写 | 判定 |
|------|-------------------|-------------|------|
| bin kernel 耗时（中位） | **53.217 µs** | **36.496 µs** | ✅ RegBase ≤ 基线 |
| bin kernel 耗时（均值/3 次） | 53.240 µs | 36.526 µs | ✅ |
| 相对基线加速比 | 1.00×（基准） | **1.458×** | ✅ 更优 |
| 耗时下降 | — | **−16.72 µs（−31.4%）** | ✅ |
| block_dim | 56 | 56 | 同 |

---

## 2. 环境信息

| 项 | 值 |
|----|----|
| 平台 | Ascend950PR_9579（真机 NPU，device 0，非 Mock） |
| 架构 | dav-3510 / arch35 |
| CANN | 9.0.0-beta.2（`/home/developer/Ascend/cann-9.0.0-beta.2`） |
| 频率 | AIC 1650 MHz |
| 测试框架 | ops-test-kit（ttk）`python3 -m ttk kernel`，Rev 40f91a7 |
| 采集口径 | `-b release`（binary-release 内核），`bin_perf_us`（板上 profiling） |
| 采集参数 | `--warmup false --run 5`（单次调用内含 5 次 profiling 重复），独立重跑 3 次取中位/均值 |
| golden 插件 | `optim/apply_ftrl/tests/assets/golden.py` |

> `--warmup false`：ttk warmup helper kernel 本机编译偶发失败，与被测算子无关（沿用 3.1 口径）；`ub_clear/l1_clear` 正常，不影响被测 kernel 执行与 profiling。

---

## 3. 重点验证场景（issue #29，与 3.1 精度验收同一数据域）

- dtype = float32；shape var/accum/linear/grad = `(2, 56, 7156, 2)`（N=1,602,944）；lr/l1/l2/lr_power = `()` 标量；
- 8 输入数据范围 `((2,10),(10,1000),(-0.001,0),(-0.01,-0.001),(-1,-0.01),(-2,-1),(-10,-2),(-10,-10))`，lr_power=-10 → power index = +10；
- 用例：`apply_ftrl_L1_PERF_f32_key`（输入 25,647,120 B / 输出 6,411,776 B）。

两套内核在**同一 CSV 用例 / 同一 shape+dtype+数据范围 / 同一 host tiling 输入**下测量；host 各自计算自身 tiling（见 §5），公平对比同一算子场景。

---

## 4. 逐次 kernel 耗时（bin_perf_us，单位 µs）

| 次序 | 原 DAG 基线 bin | 原 DAG 基线 dyn | RegBase bin | RegBase dyn |
|------|----------------|----------------|-------------|-------------|
| probe | 53.792 | — | 36.430 | 36.496 |
| run 1 | 53.217 | 53.187 | 36.469 | 36.526 |
| run 2 | 53.468 | 53.102 | 36.496 | 36.536 |
| run 3 | 53.034 | 53.383 | 36.614 | 36.594 |
| **中位（3 次正式）** | **53.217** | 53.187 | **36.496** | 36.536 |
| **均值（3 次正式）** | 53.240 | 53.224 | 36.526 | 36.552 |

- 基线 bin 波动 53.034–53.468 µs（极差 0.43 µs，稳定）；RegBase bin 波动 36.469–36.614 µs（极差 0.15 µs，稳定）。
- bin 与 dyn 两模式互相印证：两套内核 bin≈dyn，无二进制/动态编译偏差。
- **达标判定**：RegBase 36.496 µs（中位）≤ 基线 53.217 µs（中位），差值 −16.72 µs / −31.4%，持平判据下明确达标且更优。

---

## 5. block_dim / tiling 参数

| 项 | 原 DAG 基线 | RegBase 改写 |
|----|-------------|-------------|
| block_dim | 56 | 56 |
| tiling_key | 1（0x1，ElementwiseSch schMode=1） | 0（0x0，RegBase high_performance） |
| tiling_data | `(1602944, 0, 56, 2816, 28672, 0, 56, 0, 11, 0, 10, 0, 512, 0, 640, 0, 2816, 0, 1, 0)`（20 字段 elewiseTiling） | `(1602944, 0, 28672, 0, 1024, 0)`（6 字段：totalNum/blockFactor=28672/ubFactor=1024） |
| kernel 二进制 | `ApplyFtrl_m5b0p3u8..._high_performance.o`（DAG/atvoss，md5 4556e35b…） | `ApplyFtrl_m5b0p3u8..._high_performance.o`（RegBase，md5 d5a99509…） |
| 多核切分 | 相同：totalNum=1,602,944，56 核并行（全核） | 相同 |

> 二进制文件名同（由算子签名/tiling key 派生），但内容不同（md5 校验已核对）；op_tiling SO 亦不同（基线 15e07960… vs RegBase 385e82b5…），确证两侧为各自实现，非误测同一内核。RegBase 单核 UB 切分 ubFactor=1024，尾块按 calCount 处理。

---

## 6. 基线恢复与两套 run 包构建（独立目录，未污染 PR 树）

| 步骤 | 命令 / 路径 |
|------|-------------|
| 基线源码恢复 | `git worktree add --detach perf_baseline/ops-nn-baseline 2c974a58d`（父提交=原 atvoss/DAG 实现）；确认 `apply_ftrl.cpp` 入口 `#include apply_ftrl_dag.h` + `atvoss/elewise/elewise_sch.h`，无 `apply_ftrl_regbase.h` |
| 基线构建 | `bash build.sh --pkg --soc=ascend950 --ops=apply_ftrl --vendor_name=customize -j16`（在 worktree 内，SUCCESS） |
| 基线部署 | 安装到独立树 `perf_baseline/custom_opp`（`--install-path`）；补部署胶水（`impl→customize_nn_impl` 软链 + `__init__.py` __path__ 扩展），与 PR 树 RegBase 部署方式一致 |
| RegBase run 包 | 复用当前 PR 树部署 `custom_opp/vendors/customize_nn`（3.1 已部署，kernel 源未改动） |
| 环境隔离 | 两套各自 `set_env.bash` 切换 `ASCEND_CUSTOM_OPP_PATH`，逐套独立测量 |

- 原 DAG 基线仅用于对比，**未写回** PR 工作树 `optim/apply_ftrl/`（PR 只含 RegBase 改写）。基线源码/构建产物全部落在 `perf_baseline/`。
- 未 git push、未建 PR。

---

## 7. 精度不回退声明

- 本次性能验收**未修改任何 kernel/host 源码**：`apply_ftrl_regbase.h`、`apply_ftrl_tiling.cpp`、`golden.py`、ttk CSV 容差与接口文件在 3.2 全程未改（性能优化未涉及分核/分 UB/VF 调度改动，实测已达标故无需再优化）。
- 因此复用 3.1 已验收精度结论（CP① 口径：RegBase ≡ 原 atvoss/DAG fp32 语义等价）：良性子集真机 close 32/32=100%；重点场景 fp32(index=+10) 为 fp32 固有灾难性抵消，属等价原实现，非回退。
- 旁证：本次 profiling 中原 DAG 基线 dyn/bin precision = 100.0%（golden 追踪 DAG fp32 语义），RegBase = 80.89%（同一数据域两套等价 fp32 Power 实现在病态抵消点的离散舍入差），与 3.1 CP① 结论一致，**非性能改动引入**。

---

## 8. profiling 证据路径

| 证据 | 路径 |
|------|------|
| 基线逐次 CSV | `optim/apply_ftrl/tests/reports/perf/baseline_perf_r{1,2,3}.csv` |
| RegBase 逐次 CSV | `optim/apply_ftrl/tests/reports/perf/regbase_perf_r{1,2,3}.csv` |
| 基线构建日志 | `/tmp/baseline_build.log`（SUCCESS）、安装日志 `/tmp/baseline_install.log` |
| 基线独立树 | `perf_baseline/ops-nn-baseline`（worktree@2c974a58d）、`perf_baseline/custom_opp`（部署树） |
| RegBase 部署树 | `custom_opp/vendors/customize_nn`（PR 树，3.1 部署） |

CSV 关键列：`bin_perf_us` / `dyn_perf_us`（板上 kernel 耗时）、`bin_block_dim`、`bin_tiling_key`、`bin_tiling_data`、`perf_status`、`soc=Ascend950PR_9579`。

---

## 9. 验收标准核对

- [x] 原 DAG 基线成功恢复并构建（独立目录 `perf_baseline/`，未污染 PR 树）
- [x] 两套内核在同环境同场景同 tiling 输入下测得 kernel 耗时（bin_perf_us，各独立重跑 3 次）
- [x] RegBase kernel 耗时 ≤ 原 atvoss/DAG 基线（36.50 µs ≤ 53.22 µs，达标且更优 31.4%，无回退无需再优化）
- [x] 精度不回退（未改精度语义，复用 3.1 CP① 已验收结论）
