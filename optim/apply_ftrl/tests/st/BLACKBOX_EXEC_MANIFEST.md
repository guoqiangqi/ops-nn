# apply_ftrl ST 黑盒执行清单（迭代一 Wave1 B）

> 工作流阶段：阶段二 开发迭代 1 / Wave1 轨道 B（C++ ST 用例开发）
> 测试方式：C++ 原生测试（Mock/Real 双模式）
> 真值源：`docs/spec.yaml`（数学真值 / tolerance / boundary）+ `op_kernel/arch35/apply_ftrl_dag.h`（功能真值）
> scope（PLAN.md wave1.b）：L0 基础 ST 用例 — 4 张量同形标准路径 [8]、rank=0 标量张量 []、空 tensor [0] 三类核心场景，float32 主 dtype。

## 1. 用例清单（case_id 路由）

| case_id | 场景 | shape | dtype | spec 映射 | machine_check | 验证内容 |
|---|---|---|---|---|---|---|
| `APPLY_FTRL_L0_STD_FP32_SHAPE8` | 4 张量同形标准路径 | `[8]` | float32 | boundary_conditions#1 (BND_001) | matches_oracle | var/accum/linear 三路原地对拍 golden，含真/假分支混合 |
| `APPLY_FTRL_L0_RANK0_FP32` | rank=0 标量张量 | `[]` | float32 | boundary_conditions#2 (BND_002) | matches_oracle | 4 张量 0-dim（numel==1），三路原地对拍 |
| `APPLY_FTRL_L0_EMPTY_FP32` | 空 tensor 0 元素 | `[0]` | float32 | boundary_conditions#3 (BND_003) | returns_empty | 输出同形空张量，无计算 |

## 2. CPU Golden 自测清单（离线，独立于 NPU）

| 自测 | 覆盖点 | spec 依据 |
|---|---|---|
| 自测 1 | 标准路径 `|linear|>l1` 真分支手算校验 | math_semantics.formula |
| 自测 2 | `sign(0)=0` / linear_new=0 走 else | boundary_conditions#8 (BND_008) |
| 自测 3 | `|linear|==l1` 相等边界严格 > 走 else | boundary_conditions#7 (BND_007) |
| 自测 4 | 全 False mask → var 处处 0 | invariants.var_zero_in_else_branch / extreme_inputs#5 |
| 自测 5 | lr=0 退化 → Inf/NaN | boundary_conditions#9 (BND_009) |
| 自测 6 | accum=0 且 lr_power!=0 退化 → Inf/NaN | boundary_conditions#10 (BND_010) |
| 自测 7 | 空张量 0 元素 → 输出空 | boundary_conditions#3 (BND_003) |

> 自测 2/3/4/5/6 为 golden 侧提前落地 spec 关键分支断言（后续迭代扩展为 directed BND/EXT 完整用例的 golden 基础）。

## 3. 执行路由

> **路线变更（DESIGN v1.1, 2026-07-28）**：ApplyFtrl 无 op_api/aclnn 接口，ST 改为 **graph/kernel 直调**。
> 原 aclnn 两段式 Mock/Real 路由（`test_aclnn_apply_ftrl.cpp`）已废弃并清理。执行统一走直调 harness。

| 模式 | 命令 | 依赖 | 说明 |
|---|---|---|---|
| Real（直调） | `bash run.sh` | NPU（Ascend950PR）+ CANN 环境 | 编译 `--npu-arch=dav-3510`，`#include apply_ftrl_regbase.h`，device pass 执行生产 kernel `Process()`，NPU 三路原地输出 vs CPU FP32 Golden 对拍 |
| 单 case / 单 dtype | `bash run.sh --case <ID> --dtype <fp32\|fp16\|bf16>` | 同上 | 按 `scripts/cases.py` 路由单个 case × dtype |

**路由证据**：`scripts/cases.py` 为 case 单一真值源（12 case × 3 dtype）；`gen_data.py` 生成 per-case×per-dtype 输入 + golden，`verify_result.py` 逐 tensor 对拍并打印 `case=<ID> dtype=<dt>` 与 PASS/FAIL；真机执行证据见 `tests/reports/st_run_full.log`。三个 L0 核心场景（STD8/RANK0/EMPTY）对应本节 §1 的 case_id。

## 4. 开发期执行结果（Mock 模式）

- 执行命令：`bash run.sh --mock`
- 执行日志：`tests/reports/iter1-st-dev-exec.log`（副本，源自开发期执行）
- 结果摘要：
  - 编译：PASS（build-mock，g++ 13.3.0，C++17）
  - CPU Golden 自测：7/7 PASS
  - L0 用例：3/3 PASS（`APPLY_FTRL_L0_STD_FP32_SHAPE8` / `APPLY_FTRL_L0_RANK0_FP32` / `APPLY_FTRL_L0_EMPTY_FP32`）
  - 总计：通过 3，失败 0

## 5. 精度验收标准（spec numerical_tolerance.per_dtype，metric = max_relative）

| dtype | rtol/atol | 通过判定 |
|---|---|---|
| float32 | 1.3e-04 | MERE < 1.3e-04 且 MARE < 10× |
| float16 | 9.8e-04 | （后续迭代）|
| bfloat16 | 7.8e-03 | （后续迭代）|

特殊值：NaN 同位置一致、±Inf 位置与符号一致、var=0（else 分支）严格等于 0.0。

## 6. 迭代边界

- 本文件记录迭代一 Wave1 B 开发期（Mock 自测）证据，仅 float32 主 dtype 的 3 类 L0 核心场景。
- **后续（阶段三验收）已通过直调 harness 落地全量**：12 case × 3 dtype（bf16/fp16/fp32）= 36 组在真机 Ascend950PR 全部通过（100%），含 directed BND/EXT 全覆盖，见 `tests/reports/ST_DIRECT_INVOKE_ACCEPTANCE.md` 与 `tests/reports/st_run_full.log`。
