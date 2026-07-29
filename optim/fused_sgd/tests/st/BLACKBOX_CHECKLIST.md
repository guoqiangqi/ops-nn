# FusedSgd ST 黑盒执行清单（A5 / DAV_3510，迭代 1 · B 轨道）

> 本清单为「汇合验证」阶段（A1-Main RegBase kernel 就绪后）在 Ascend950PR / CANN 9.0.0-beta.2 上执行的黑盒验证步骤。
> 本任务（B 轨道）已完成工程搭建 + CPU golden 自测（Mock 模式）；Real 模式 NPU 端到端精度验证在汇合验证阶段执行。

## 0. 前置条件

| 项 | 要求 |
|----|------|
| 设备 | Ascend950PR（DAV_3510） |
| 运行时 | CANN 9.0.0-beta.2，`source ${ASCEND_HOME_PATH}/../set_env.sh` |
| 算子包 | fused_sgd 定制算子已编译并安装（含 A5 RegBase kernel + `config/ascend950` binary）|
| 环境变量 | `ASCEND_HOME_PATH` 已设置；`LD_LIBRARY_PATH` 含 `opp/vendors/customize/op_api/lib` |

## 1. 编译验证（工程侧，已完成）

| 步骤 | 命令 | 期望 | 状态 |
|------|------|------|------|
| Mock 编译 | `bash run.sh --mock` | 编译通过 | ✅ 已通过（本任务） |
| CPU golden 自测 | 同上（内置执行） | 10 项自测 ALL PASS | ✅ 已通过（本任务） |
| Mock 框架用例 | 同上（内置执行） | 15 用例全通过 | ✅ 已通过（本任务） |
| Real 编译 | `bash run.sh`（安装算子包后） | 编译通过并链接 cust_opapi | ⏳ 汇合验证阶段 |

## 2. Real 模式黑盒执行清单（汇合验证阶段）

执行入口：`bash run.sh`（默认 Real 模式）。以下用例来源于 `test_aclnn_fused_sgd.cpp::GetTestCases()`，与 TEST.md L0 场景对齐。

| # | 用例 | dtype | 分支覆盖 | 断言 | 精度判据 |
|---|------|-------|---------|------|---------|
| 1 | fp32 主路径(动量+缩放) | fp32 | 动量+缩放+wd，多 tensor(2) | matches_oracle | 2^-13 |
| 2 | fp16 主路径(动量+缩放) | fp16 | 动量+缩放+wd | matches_oracle | 2^-10 |
| 3 | bf16 主路径(动量+缩放) | bf16 | 动量+缩放+wd | matches_oracle | 2^-7 |
| 4 | fp32 无动量无缩放 | fp32 | 无动量分支 | matches_oracle | 2^-13 |
| 5 | fp32 maximize | fp32 | maximize=1 | matches_oracle | 2^-13 |
| 6 | fp32 nesterov 非首步 | fp32 | nesterov+非首步 | matches_oracle | 2^-13 |
| 7 | bf16 阻尼非首步 | bf16 | dampening>0+非首步 | matches_oracle | 2^-7 |
| 8 | rank0 标量 fp32 (L0_026) | fp32 | `[]` 物化 | matches_oracle | 2^-13 |
| 9 | rank0 标量 fp16 (L0_027) | fp16 | `[]` 物化 | matches_oracle | 2^-10 |
| 10 | rank0 标量 bf16 (L0_028) | bf16 | `[]` 物化 | matches_oracle | 2^-7 |
| 11 | 空 tensor fp32 (L0_029) | fp32 | `[0]` returns_empty | returns_empty | — |
| 12 | 空 tensor fp16 (L0_030) | fp16 | `[0]` returns_empty | returns_empty | — |
| 13 | 空 tensor bf16 (L0_031) | bf16 | `[0]` returns_empty | returns_empty | — |
| 14 | fp32 全零输入 | fp32 | all-zero（params 不变、动量 0） | matches_oracle | 2^-13 |
| 15 | 多 tensor（长度=3） | fp32 | TensorList 长度=3 | matches_oracle | 2^-13 |

## 3. 精度判据（对齐 TEST.md §4 / spec numerical_tolerance.per_dtype）

MERE/MARE 单标杆比对，通过标准：MERE < Threshold 且 MARE < 10 × Threshold。
比对函数按 tensor dtype 自动取 Threshold：fp32=2^-13、fp16=2^-10、bf16=2^-7。

## 4. 全量 CSV 用例（批量执行，供扩展）

设计侧全量用例位于 `tests/st/testcases/`（L0×31 / L1×505 / L2×17）。
- 本 C++ 工程内置用例覆盖 L0 关键场景（dtype 矩阵 + 分支 + rank0/空 tensor 边界物化）。
- L1（pairwise 500）/ L2（错误码 17）批量执行由 ttk 框架驱动（`python3 -m ttk aclnn -i <csv>`），在汇合验证阶段结合 A1-Main kernel 执行。

## 5. 通过标准

- [ ] Real 编译通过（链接 fused_sgd 定制算子 op_api）
- [ ] 15 内置用例全部 PASS（含 dtype 矩阵、分支、rank0/空 tensor）
- [ ] CPU golden 自测 ALL PASS
- [ ] L2 错误码用例（161001/161002）经 ttk 驱动全部命中期望错误码
