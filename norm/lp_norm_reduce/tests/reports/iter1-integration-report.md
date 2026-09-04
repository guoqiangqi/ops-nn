# lp_norm_reduce 迭代 1 汇合（联调）验证报告

- **日期**: 2026-09-04
- **算子**: lp_norm_reduce（ops-nn/norm/lp_norm_reduce，Ascend 950 / arch35，AscendC RegBase 路线）
- **迭代**: iter1（P2 冒烟：fp16/fp32 × 全轴/内层轴）
- **验证人**: A1-Main / A2 / B 汇合验证（Developer Agent）
- **真机环境**: 本机 Ascend950PR（NPU 0），CANN 9.2.0（`/workspace/cannbot-debug/LpNormReduce/Ascend/cann`），ops-test-kit（add_ops_onto_master 分支，Rev 43498c4）

**状态**: ✅通过

**验证摘要**:
| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT验证 | 通过 | 通过率: 100%（25/25；本次联调重跑确认与 test-report.json 一致） |
| ST验证 | 通过 | 通过率: 100%（9/9；TTK kernel binary-only，NPU 结果与 golden 比对，BIN_GOLD 全 PASS），required case_id 缺口: 0 |
| 前序回归 | 不适用 | iter1 无前序 |

**关键指标**:
- UT 总用例数: 25, 通过: 25, 失败: 0
- ST 总用例数: 9, 通过: 9, 失败: 0
- ST 通过率: 100%

---

## 1. ST 验证（核心）

### 1.1 执行方式

- 用例: `tests/ttk/ttk_kernel_lp_norm_reduce.csv`（9 条 P2 冒烟，B 任务资产）
- golden 插件: `tests/assets/golden.py`（`__golden__` kernel 路由，`--plugin` 显式加载，日志确认 `Loaded custom golden: kernel.lp_norm_reduce`）
- 模式: **TTK kernel binary-only**（`-d=false -b=release`），即只跑 A1-Main 预编译 per-dtype binary、关闭 JIT 现编兜底——与线上/aclnn 调用路径一致（ascendc-ttk-devops 踩坑 6 验收口径）
- 命令（ops-test-kit 目录下执行）:

```bash
source .../lp_norm_reduce/tmp/ttk_env_iter1.sh   # 环境见 §3
python3 -m ttk kernel -i .../tests/ttk/ttk_kernel_lp_norm_reduce.csv \
    --plugin .../tests/assets/golden.py \
    -d=false -b=release --pc=1 \
    -o .../tests/reports/ttk_kernel_iter1_result.csv
```

- 结果文件: `tests/reports/ttk_kernel_iter1_result.csv`；原始日志: `tests/reports/ttk_kernel_iter1_run.log`

### 1.2 结果矩阵（NPU 真机执行 × golden 比对）

| testcase | dtype | axes | 输出 shape | bin_compile_s | BIN_GOLD | 精度指标 (mere/mare) | 命中 binary |
|---|---|---|---|---|---|---|---|
| lp_norm_reduce_L1_fp16_p2_1d_full_001 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp16_p2_1d8_full_015 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp16_p2_2d_full_b11_069 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp32_p2_2d_full_b11_074 | fp32 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |
| lp_norm_reduce_L1_fp32_p2_3d_full_250 | fp32 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |
| lp_norm_reduce_L1_fp16_p2_6d_full_474 | fp16 | 空（全轴） | ((),) | BINARY_MATCH | PASS | null/null（0 维标量输出，pass=true） | 5d9db20e… |
| lp_norm_reduce_L1_fp32_p2_8d_full_502 | fp32 | 空（全轴） | ((),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |
| lp_norm_reduce_L1_fp16_p2_2d_axneg_b9_118 | fp16 | [-1] | ((2,),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 5d9db20e… |
| lp_norm_reduce_L1_fp32_p2_2d_axneg_b9_122 | fp32 | [-1] | ((2,),) | BINARY_MATCH | PASS | 0.0 / 0.0 | 8dc2c84d… |

- `bin_compile_s = BINARY_MATCH` × 9：真实匹配到部署 `.o`（非现编兜底）；`dyn_compile_s = DYN_OFF`（JIT 已关闭）
- `BIN_MEM: OK,OK` × 9：无越界
- 容差按 spec：fp16 1e-3 / fp32 1e-4（CSV precision_tolerances 列，比对判据 stat_rel_err）
- per-dtype binary 覆盖：fp16 → `LpNormReduce_5d9db20e…`（5 条），fp32 → `LpNormReduce_8dc2c84d…`（4 条）；第三条 `LpNormReduce_6a062d0b…` 为 bf16 产物，iter1 冒烟范围（fp16/fp32）不含 bf16 用例，属预期未命中
- tiling 链路真机执行：`bin_tiling_time_us` 有实测值（如 (14,15,12)），block_dim/tiling_key/tiling_data/workspaces 均正常解析
- **`STATUS: FAIL` 说明**：该列仅由 profiling cycle 决定，本次 msprof 未采集（`BIN_PERF: UNKNOWN`），与精度无关；精度判读以 `PRECISION_STATUS` / `BIN_GOLD` 为准（ascendc-ttk-devops 踩坑 21），9/9 全 PASS

### 1.3 PLAN iter1 acceptance 对照

| acceptance 项 | 结果 |
|---|---|
| InferShape UT 核心路径 | ✅ 25/25（axes 空→全轴 / 负轴 / keepdim / dtype identity） |
| TTK 冒烟 P2 用例 fp16/fp32 × 全轴/内层轴 | ✅ 9/9（全轴 7 + 负轴内层 2；1D/2D/3D/6D/8D + rank 上限 8D） |

## 2. UT 回归确认

- `tests/ut/test-report.json`: status=**passed**，25/25（iteration 1，InferShape/InferDataType 核心路径）
- 本次联调重跑二进制 `tests/ut/build/op_host/test_lp_norm_reduce_infershape`：**25/25 PASSED**，与报告一致（证据: `tests/reports/ut_rerun_iter1.log`）
- iter1 无前序迭代回归项

## 3. TTK 找到 A1-Main 构建产物的通路（部署说明）

未向系统 CANN 或本目录 `Ascend/` 刷包，采用 **custom 通道（`ASCEND_CUSTOM_OPP_PATH`）指向构建产物 staging**：

```
ops-nn/build/custom_opp/op_impl/ai_core/tbe/
  config/ascend950/aic-ascend950-ops-info.json   # 复制自 build/tbe/op_info_cfg/.../（ops-info，TTK 只认 .json）
  impl/                                           # 真目录 + __init__.py（见 §4 问题 2）
    dynamic -> ops-nn/build/tbe/dynamic           # tiling python（lp_norm_reduce_apt.py，ASC 2.0）
  kernel -> ops-nn/build/binary/ascend950/bin     # binary .o + json + binary_info_config.json（3 条 per-dtype）
  op_tiling/liboptiling.so -> build/libophost_nn.so  # 定向构建 host 库（含 lp_norm_reduce tiling 注册）
```

- TTK 侧推导契约全部对上：ops-info（`aic-ascend950-ops-info.json`，无 category 后缀 → ops_group 为空）→ `impl.dynamic.lp_norm_reduce_apt` import；kernel_root → `bin/config/ascend950/binary_info_config.json`（simplifiedKeyMode=0）→ binPath 解析 `ascend950/lp_norm_reduce/*.o`；tiling so 经 `do_op_tiling` custom 注册链加载（`TbeLoadSoAndSaveToRegistry`）
- 环境脚本: `tmp/ttk_env_iter1.sh`（清旧 CANN 路径 → source 本目录 CANN set_env.sh → export ASCEND_CUSTOM_OPP_PATH / TTK_DISABLE_BUILTIN=0 / TORCH_DEVICE_BACKEND_AUTOLOAD=0；依据踩坑 7/8/9）
- `--validate` 门禁: 9 total, 9 valid, 0 invalid（SOC_NOT_SUPPORT 环境态已解除）

## 4. 问题记录（均为环境/通路问题，未修改主线代码）

1. **旧 CANN 环境残留劫持**（ascendc-ttk-devops 踩坑 9）：登录环境 PYTHONPATH/LD_LIBRARY_PATH/ASCEND_* 指向 `/home/developer/Ascend/cann-9.1.0`，导致 `libophost_nn.so` 依赖解析错库、TTK 读错 opp。修复：执行前置 purge + source 目标 CANN `set_env.sh`（固化在 `tmp/ttk_env_iter1.sh`；另注意每次 shell 调用会重载登录环境，环境初始化须与 ttk 命令同调用执行）。
2. **TTK custom 通道 `impl` 包被 built-in regular `impl` 劫持**：CANN 9.2.0 built-in tbe（`opp/built-in/op_impl/ai_core/tbe/impl/__init__.py`）是 regular package，Python import 规则下永远优先于 staging 的 namespace `impl`，导致 `No module named 'impl.dynamic'` → OPTILING_FAILURE。修复：staging 的 `impl/` 改为真目录并放置空 `__init__.py`（regular + sys.path 最前），`dynamic` 子目录以 symlink 指向 `build/tbe/dynamic`；`realpath` 解析后 kernel 源码相对路径（`PYF_PATH/../ascendc`）不受影响。改动仅落在 `build/custom_opp/` staging（构建产物区），未触碰主线源码/系统 CANN。
3. 首轮失败跑（`No module named 'impl.dynamic'` × 9）已被复跑覆盖，最终证据以 15:56 的 `ttk_kernel_iter1_run.log` / `ttk_kernel_iter1_result.csv` 为准。

## 5. 结论

- iter1 汇合验证 **通过**：UT 25/25 + ST 9/9（NPU 真机 × golden 比对 × 部署 binary），ST 通过率 100%
- A1-Main 的 3 条 per-dtype binary 中 fp16/fp32 两条在真机被正确匹配且精度达标（mere/mare 全 0）；bf16 条目按 iter1 范围留待后续迭代覆盖
- 单 case debug 未覆盖主证据（一次通过，无单点修补重跑）

## 6. 证据文件

| 文件 | 内容 |
|---|---|
| `tests/reports/ttk_kernel_iter1_result.csv` | TTK kernel binary-only 结果（9 条，precision/bin_compile_s 等列） |
| `tests/reports/ttk_kernel_iter1_run.log` | TTK 原始运行日志（golden 加载、simplified_key、tiling、BIN_GOLD 判定） |
| `tests/reports/ut_rerun_iter1.log` | UT 回归重跑证据（25/25） |
| `tests/ut/test-report.json` | A2 UT 报告（passed, 25/25） |
| `tests/reports/ttk_csv_validate_iter1.log` | B 任务 CSV 解析验证（9/9 可解析） |
| `tests/reports/golden_selftest_iter1.log` | B 任务 golden 自测（50/50） |
| `tmp/ttk_env_iter1.sh` | 本次联调环境初始化脚本（可复跑） |
