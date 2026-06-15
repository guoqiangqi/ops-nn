# ApplyAdamD — ATK（Ascend Test Kit）测试报告

> 范围：`experimental/optim/apply_adam_d`（OpType=`ApplyAdamD`，ascend910b / DAV_2201）。
> 真值源：`docs/spec.yaml`（数学契约 / 精度阈值 `numerical_tolerance.per_dtype`）。
> 运行环境：**NPU = Atlas 910B3（ascend910b）**，8 卡，CANN 9.0.0，ATK 26.4.30。
> 工具：`atk-operator-library-testing` skill 工作流。
> 证据：本报告所有精度结论取自真机 ATK 运行产物（见 §6），未重造、未以非 ATK 结果冒充 ATK 结果。

---

**状态**: ✅通过

| 维度 | 结果 |
|------|------|
| 使用后端 | **`kernel`（device-under-test，真机 NPU）vs `cpu`（fp32 融合 golden）** |
| 任务 | `--task accuracy` |
| 用例数 / 通过 / 通过率 | **18 / 18 / 100%** |
| 精度是否达标（ATK 判定） | **Pass**（单标杆 single_bm，阈值取自 spec.yaml） |
| 性能（`performance_device`） | **N/A（见 §5，按本算子 launch 路径不可得有效器件耗时；真机性能已由 `docs/perf` 覆盖）** |
| 被测实现 | **实验自定义 custom_nn 内核**（经 `ASCEND_CUSTOM_OPP_PATH` 优先于 builtin legacy 派发，见 §4） |

---

## 1. 背景：为何不能用 ATK 默认（pyaclnn）后端

ATK 是黑盒算子测试框架：它**调用已部署的算子**，用 CPU/GPU golden 对拍，给出精度/性能结论。其设备侧后端枚举（本环境实测 `atk.tasks.backends`，`NodeType`）为：
`ACLNN / PYACLNN / KERNEL / NPU / CPU / GPU / ATB / TRITON / FUSION / DIST`。**没有 graph / aclop / single-op 后端。**

`ApplyAdamD` 是图模式（TF/GE 风格）融合 Adam 单步算子，**无 aclnn L2 接口**（`aclnn_exclude`）：
- 全仓 / builtin / custom 包均**不存在** `aclnnApplyAdamDGetWorkspaceSize` 符号（`nm -D` 实测为空）→ **`pyaclnn` 后端不可用**（硬缺口，已实证）。
- ATK 无 GE 图后端 → 任务里设想的"graph 后端走 GE 图模式 single-op"**在本 ATK 版本中不存在**（`graph_api` 模块实为 torch golden 辅助类，非 GE 后端）。

因此本算子在 ATK 中**唯一**可行的真机设备后端是 **`kernel`**（device-under-test）。

## 2. 可行接入方案：`kernel` 后端 + 自写 launch 执行器

ATK `kernel` 后端的执行器基类 `KernelBaseApi` 是抽象类，仅要求实现 `__call__`，**不提供内建的 kernel 启动器**（注册表为空，`abstractmethods={'__call__'}`）——即"自带 launch"。利用这一点，对无 aclnn 的算子可这样接入：

```
ATK 负责：用例矩阵生成 + 随机数据 + fp32 golden + 单标杆精度比对 + xlsx 报告
我方执行器负责：把 ATK 生成的输入在真机上 launch 已部署的 ApplyAdamD 并取回输出
```

- **golden**（`api_type=cpu_apply_adam_d`，`BaseApi`）：手写 **fp32 融合 Adam 单步** golden（spec.yaml `math_semantics.formula`；nesterov 分母用更新后 `v_new`）。
- **device-under-test**（`kernel_api_type=kernel_apply_adam_d`，`KernelBaseApi`）：`__call__` 把 10 个输入序列化后，以**子进程**调用 `aclop_runner.py`，后者用 **ctypes → `aclopCompileAndExecuteV2("ApplyAdamD", 10-in, 3-out, attrs, ACL_ENGINE_SYS, ACL_COMPILE_SYS)`** 在真机执行已部署算子（与 `docs/perf/aad_aclop.cpp` 同一被证可跑的单算子路径），取回 `var/m/v`。子进程隔离 ACL context，避免与 ATK / torch_npu 的上下文冲突。

> 多输出（var/m/v）、6 个标量输入、2 个 bool 属性（`use_locking` 无数值影响、`use_nesterov` 决定分支）、6 个 TilingKey（3 dtype × useNesterov）均经 dtype×useNesterov×shape 矩阵覆盖（§3）。

### 2.1 落地过程中实测并解决的 3 个环境性障碍

| 障碍 | 现象 | 处置 |
|------|------|------|
| **TF × torch_npu 共存段错误** | ATK 启动即 eager 导入全部后端，`atb_backend` → `import tensorflow`；TF 与 torch_npu 共存时 `tensorflow.preload_check` **段错误（exit 139，零输出）**，使任意 `atk task` 在启动阶段崩溃 | 本算子无 TF/ATB 路径 → 用 `_shadow/tensorflow/__init__.py`（`PYTHONPATH` 优先）把 `import tensorflow` 变成可捕获的 `ImportError`，ATK 优雅跳过 atb 后端（"tensorflow is not install in env"）。已固化进 `run_atk.sh` |
| **自定义算子部署写权限** | `$ASCEND_OPP_PATH/opp/vendors/custom_nn` 为 root 所有，系统级安装被拒（且会覆盖共享工具链） | 用 `.run --install-path` 安装到**用户可写** `/home/.../aad_custom_opp`，`source .../custom_nn/bin/set_env.bash` 设 `ASCEND_CUSTOM_OPP_PATH`（非侵入，符合任务建议） |
| **OpType=ApplyAdamD 与 builtin 冲突** | builtin legacy OPP 也含 `ApplyAdamD`（`aic-ascend910b-ops-info-legacy.json`） | `ASCEND_CUSTOM_OPP_PATH` 自定义 vendor **优先于 builtin** 派发；plog 实测算子实现从 `aad_custom_opp/vendors/custom_nn/op_impl/ai_core/tbe` 加载、未引用 builtin 路径（§4） |

## 3. 用例覆盖（映射 spec.yaml）

18 条 ATK 用例（`atk_ApplyAdamD.json`，由 `build_cases.py` 生成），覆盖：

| spec.yaml 项 | 覆盖用例 |
|---|---|
| `dtype_policy.supported_combinations` = {fp32, fp16, bf16} | id 0–5 核心矩阵（3 dtype × useNesterov{0,1}）+ 各 dtype 大 shape（9/10/11） |
| `use_nesterov` 双分支（分母用 v_new） | useNesterov ∈ {0,1} 全 dtype 覆盖 |
| `boundary_conditions`：rank2 `[2,3]` / rank1 `[1]` / rank0 `[]` / 空 `[0]` / rank4 `[2,3,4,5]` | id 7 / 6 / 12 / 13 / 8 |
| 多核大 shape `[1024]`/`[2048]` | id 9 / 10 / 11 |
| `extreme_inputs`：grad 全 0 / epsilon=1e-12 / beta1_power=1e-6 | id 14,17 / 15 / 16 |
| `numerical_tolerance.per_dtype`（metric=max_relative） | 单标杆 single_bm 阈值按 dtype 取（§5 表） |
| `determinism`（bitwise_reproducible，纯 Elementwise） | 由 spec 推导，已由现有真机白盒重复执行覆盖；ATK 可加 `--task accuracy_dc`（50×）补充 |

> `extreme_inputs` 的 **grad-NaN 传播**未在 ATK 自动生成（NaN 逐元素比对不适配单标杆标准），该项由算子既有真机白盒/ST 用例覆盖（见 §7）。

## 4. 被测实现确认（custom vs builtin）

- `ASCEND_CUSTOM_OPP_PATH=/home/zhj-container/aad_custom_opp/vendors/custom_nn`，其 `op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json` 含 `ApplyAdamD`，并随包提供 3 个自定义内核 `.o`（`ApplyAdamD_0d1d…/_d67b…/_eca5…_high_performance.o`，对应 3 dtype × nesterov 的 TilingKey）。
- 运行时 plog 实测：算子实现从 **`aad_custom_opp/vendors/custom_nn/op_impl/ai_core/tbe`** 加载，未引用 builtin `opp/built-in/.../apply_adam_d` 路径 → **派发到实验自定义内核**（builtin legacy 同名算子被自定义 vendor 优先级覆盖）。
- 注：日志级别 1 未打印最终被选 `.o` 的 hash；以上以"op-impl 解析路径=自定义包"为派发依据。

## 5. 精度结果（real NPU vs fp32 golden）

ATK 单标杆 `single_bm:high_performance`，阈值逐 dtype 取自 `spec.yaml numerical_tolerance.per_dtype`（与 `aad_aclop.cpp`/`precision-report.md` 一致）：

| dtype | spec rtol/atol 阈值 | 本次实测 max_abs_diff | 实测 max_rel_diff | 判定 |
|---|---|---|---|---|
| float32 | 1.22e-4（2^-13） | ≤ 5.96e-08 | ≤ ~1.3e-07 | ✅ 远裕量（~1000×） |
| float16 | 9.77e-4（2^-10） | ≤ 2.44e-04 | ≤ 2.77e-04 | ✅ |
| bfloat16 | 7.81e-3（2^-7） | ≤ 1.88e-03 | ~0 | ✅ |
| 空 tensor `[0]` | — | NPU 输出为 `[]`，与 golden 相同 | — | ✅ |

**18/18 用例 var/m/v 三输出全部达标，通过率 100%，ATK 精度判定 Pass。**（逐用例见 `tests/atk/report/accuracy_summary.txt` 与 xlsx `statistic` sheet。）

> 排障注记（已修复）：首轮 17/18 的 `v` 输出（output_2）系统性偏差 ≈0.999e-3 → 通过率 22%。根因是执行器在 `init_by_input_data` 里对 `v` 做了 `v=|v|+1e-3` 的输入改写，而该改写在 ATK 里只作用于 cpu(golden) 路径、kernel(device) 路径喂入未改写的 `v`，两侧输入不一致（`v_out≈0.999·v+…` 故差 0.999e-3）——**是测试脚手架 bug，非算子缺陷**（同轮 var/m 误差仅 ~1e-7/1e-8 完全达标）。修复：移除任何输入改写，改在用例 json 用严格正区间生成 `v`（mean≥0.5、std 极小），两侧消费字节一致的同一份生成数据。修复后 18/18 全通过。

## 6. 产物归档

- ATK 报告 xlsx：`tests/atk/report/atk_ApplyAdamD_reports_2026-06-15-12-55-22.xlsx`（sheets：statistic / summary / failed cases / accuracy false cases）。
- ATK 运行日志：`tests/atk/report/atk_accuracy_run.log`。
- 逐用例文本摘要：`tests/atk/report/accuracy_summary.txt`。
- 原始运行目录：`tests/atk/atk_output/atk_ApplyAdamD_2026-06-15-12-55-21-482230/`（report+log；input/db 等临时数据已清理，目录被 `.gitignore`）。

ATK 测试工程（可复跑）：
- `tests/atk/atk_ApplyAdamD.json`（18 用例）、`tests/atk/build_cases.py`（生成器）
- `tests/atk/executor_ApplyAdamD.py`（golden BaseApi + KernelBaseApi device 执行器）
- `tests/atk/aclop_runner.py`（ctypes 单算子 launch 器，含 `--selftest`）
- `tests/atk/run_atk.sh`（环境 + TF shadow 一键复跑）、`tests/atk/summarize_report.py`（xlsx → 摘要）
- 复跑：`bash tests/atk/run_atk.sh accuracy`

## 5b. 性能（performance_device）：N/A，理由

未给出 ATK 性能数值，原因（实事求是）：本算子无 aclnn、ATK 无 GE 后端，只能以"自写 launch 执行器（子进程 + 每次调用 `aclInit`/单算子编译）"接入；ATK `performance_device` 经其 profiler 对**执行器调用整体**计时，会把子进程启动 + `aclInit` + 首次编译 + H2D/D2H 拷贝等**脚手架开销**计入，**无法隔离出器件侧 kernel 耗时**，所测数值无意义。
本算子**真机器件性能已由 `docs/perf` 以正确口径覆盖**：`aad_aclop.cpp`（同进程 warmup+iters，事件计时）对 **builtin vs 自定义** 共 **12 组**（dtype × shape × nesterov）对标，见 `docs/perf/results.csv` 与 `docs/performance-report.md`。如确需 ATK 性能，须算子可在 ATK 进程内被直达（aclnn 两段式或 kernel-direct tiktools 路径），本图模式无-aclnn 算子不满足。

## 7. 可行性结论

- **结论**：对**无 aclnn 的图模式自定义算子**，ATK **可**用于**精度**测试 —— 路径是 `kernel` 后端 + 自写 `KernelBaseApi` 执行器（`__call__` 经 ctypes `aclopCompileAndExecuteV2` 在真机 launch 已部署算子），ATK 负责用例矩阵/golden/比对/报告。本算子据此取得**真机 18/18、100%、精度达标 Pass** 的真实 ATK 结论。
- **ATK 默认路径不可用的硬缺口**（已实证）：(1) 无 aclnn → `pyaclnn` 后端不可用；(2) 本 ATK 版本无 GE/aclop 后端 → 不存在"graph single-op"后端；(3) ATK 启动 eager 导入 `atb_backend`→TF，与 torch_npu 共存段错误（需 TF shadow 规避）。
- **性能**：ATK device-perf 对本 launch 路径不可得有效值（见 §5b）；真机性能由 `docs/perf` 12 组 builtin-vs-custom 对标覆盖。
- **等价/补充覆盖**：本算子功能正确性另有充分真机证据 —— `tests/st` 黑盒 515（509 NPU 功能 + 6 host 负向）+ `tests/whitebox` 73 白盒（6 TilingKey 全覆盖）= **588 真机用例 100% 通过**（`docs/precision-report.md`），dtype fp16/fp32/bf16 全覆盖。本次 ATK 结论与之一致、互为印证。
