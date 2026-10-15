# reverse_sequence 测试设计评审报告

## 1. 评审概述

- 算子名称：reverse_sequence（REG_OP，kernel 模式，ops-nn 仓库）
- 目标产品：Ascend 950PR / Ascend 950DT
- L0 用例数：31
- L1 用例数：0（按用户要求仅交付 10 条 arch35 ttk 样例）
- L2 用例数：13
- 评审轮次：1（一次通过）

## 2. 自动校验结果

> 引用 qa_auto_report.md，禁止改写。结论：结果: 全部通过 [OK]。

## 3. 修复历史

| 轮次 | 修复问题 | 回退步骤 | 修复动作 |
|------|---------|---------|---------|
| 1 | 无（一次通过） | - | - |

## 4. 交付物

- tests/st/testcases/reverse_sequence_l0_functional.csv（31 条：12 dtype、rank 2-8、轴组合（相邻/不相邻/首轴/默认轴）、边界场景）
- tests/st/testcases/reverse_sequence_l2_exception.csv（13 条异常用例：seq_lengths 值越界、长度不匹配、dtype 不一致等）
- tests/st/arch35/ttk_kernel_reverse_sequence_st.csv（10 条精选样例：10 种 dtype、rank 2~8、多种 seq/batch 轴组合覆盖不同 arch35 合轴模板，约束逐条验证）

## 5. 算子特有设计说明

- 该算子无 README/docs，以 proto + def + arch35 tiling 源码为唯一权威源；x dtype 域取 def 与 tiling X_DTYPES 的交集（12 种）。
- seq_lengths 数据值不影响 shape（y=x），按 [0, seq维长度] 区间随机生成，无精确常量需求。
- seq_dim=0 / batch_dim=0（默认值）经模式因子表达以覆盖各 arch35 合轴模板（SB/BS/BSA/ABS/SBA/ASB/A1SBA/SIMT）。
- x/seq_lengths/y 不支持空 tensor（batch 维长度须 ≥1）。

## 6. 总结

- 最终状态：全部通过
- 残留问题：无
