# apply_ftrl ST 测试设计汇总

> 由 `ascendc-st-design` 工作流生成（工作流阶段 1.4 测试设计）。真值源：`../../docs/spec.yaml`。

## 目录结构

```
tests/harness/
├── design/                          # 设计中间产物（8 步流水线）
│   ├── 03_参数定义.yaml             # 8 tensor 输入 + useLocking + out
│   ├── 04_测试因子.yaml             # 63 因子（dtype/shape/dimensions/value_range/format/exist）
│   ├── 05_约束定义.yaml             # 8 输入同 dtype / 4 张量同形 / 4 标量 numel==1 / out=var
│   ├── 06_求解配置.yaml             # var.dtype + var.dimensions 为 level-0 锚点
│   └── 07_因子值.csv                # 3000 行求解结果（seed=42）
├── testcases/                       # 生成用例
│   ├── aclnnApplyFtrl_l0_test_cases.csv        # L0 门禁 13 条（因子值 100%）
│   ├── aclnnApplyFtrl_l0_coverage_report.yaml  # L0 覆盖报告
│   ├── aclnnApplyFtrl_l1_test_cases.csv        # L1 功能 500 条（pairwise）
│   ├── aclnnApplyFtrl_l2_test_cases.csv        # L2 异常 6 条
│   └── aclnnApplyFtrl_directed_test_cases.csv  # Directed 定向 19 条（spec 10 boundary + 5 extreme + dtype 变体）
└── README.md                        # 本文件
```

## 用例统计

| 级别 | 数量 | 覆盖 |
|---|---|---|
| L0 门禁 | 13 | 单因子 162/162 = 100% |
| L1 功能 | 500 | pairwise，bf16/fp16/fp32 均衡（176/153/171） |
| L2 异常 | 6 | dtype / dtype组合 / 维度超限 / format / shape不匹配 / 空张量 |
| Directed 定向 | 19 | spec boundary_conditions×10 + extreme_inputs×5 + dtype 变体×4 |
| **合计** | **538** | |

## spec 契约覆盖

- **boundary_conditions（10）**：BND_001~BND_010 全覆盖（含 \|linear\|==l1、sign(0)=0、lr=0、accum=0&lr_power!=0、空张量、跨调用状态、标量广播、shape_mismatch）。
- **extreme_inputs（5）**：EXT_001~EXT_005 全覆盖（grad NaN/+inf 传播、全零、全True/全False mask）。
- **invariant**：var_zero_in_else_branch（EXT_005 / BND_007 / BND_008）。
- **determinism**：重复执行逐位一致（bitwise_reproducible）。
- **numerical_tolerance**：bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4，max_relative。

详见 `../../docs/TEST.md`。
