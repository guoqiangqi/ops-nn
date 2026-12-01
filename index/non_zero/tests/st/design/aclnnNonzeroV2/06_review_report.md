# aclnnNonzeroV2 ST 测试设计评审报告（4D）

## 1. 设计输入与流程

- 接口模式：aclnn（CSV 13 列）
- 资料来源：docs/aclnnNonzeroV2.md + op_api 交叉验证；目标产品 Ascend 950PR/950DT
- 流程：01 参数清洗 → 02 因子定义 → 03 场景枚举 → 04 约束（@solves + validate_constraints）→ 4A 约束校验（05_topology.md）→ 4B 用例生成 → 4C qa_verify_oracle 自动校验 → 4D 本报告

## 2. 约束实现摘要

- R1/R2/R3（dtype/维度值域）：factor-domain 正向实现（02 YAML 域收窄）
- R4（输出申请 shape）：@solves 推导（out/y 申请 shape 按最大输出 [numel, D] / [D, numel]）
- R5（数值语义 0/±0/inf/nan）：DEFAULT_VALUE_RANGES 数据分布场景（[0,0] 全零、[+0,+0]/[-0,-0]/[-0,+0]、[inf,inf]/[nan,nan]、极值段）
- R6+（产品隔离/容量/tiling 分支）：设计说明（产品条件约束对 950 不生效；超限 shape 本地不可执行）

## 3. 4A 约束校验结果

- 约束满足率 100%，NaN 丢弃率 0%，域可达率 100%
- 无 [CONTRACT] / [CONSTRAINT-CONSERVATION] / [TRACE-STRATEGY-MISMATCH] / [SOURCE-UNUSED] 阻断性告警
- TRACE-COVERAGE-WARN（R5~R9 中语义/容量约束以注释登记跳过反向校验）：理由已在 validate_constraints 内注释说明（无参数间组合约束 / 产品隔离 / 无法因子层校验）

## 4. 4B 用例生成结果

| 级别 | 文件 | 条数 |
| --- | --- | --- |
| L0 | aclnnNonzeroV2_l0_functional.csv | 44 |
| L1 全量 | aclnnNonzeroV2_l1_all_functional.csv | 1743 |
| L1 精简 | aclnnNonzeroV2_l1_functional.csv | 1276 |
| L2 | aclnnNonzeroV2_l2_exception.csv | 14 |

场景覆盖：ET-S1~S4、BD-S1~S5（kernel: BD-S1~S7）在 L0 与 L1 全部命中；EX 场景在 L2 命中。

## 5. 4C 自动校验结果

qa_verify_oracle.py 退出码 0，全部检查项通过（Q1 产品支持、Q2 追溯、Q3 输出索引一致性、Q10/Q11 EX 有效性、Q12 场景 ID 格式、Q13/Q14/Q15 场景覆盖 e2e、Q17 locked 一致性、Q18 ET 约束等），详见 qa_auto_report.md。

## 6. 遗留项与风险

- 本环境为 aarch64 CPU 容器、无 NPU：所有用例仅完成设计与生成，未执行上板验证。
- 超限大 shape（输入单维约 2^31-1、输出接近 2GB）仅设计说明，不生成 CSV 条目（BD 上边界场景移入 03 设计说明章节）。
- L2 空指针异常（161001）TTK CSV 无 nullptr 表达位，由算子仓 UT 覆盖（tests/ut/op_host/test_aclnn_nonzero*.cpp）。
- **GAP（dtype 不一致，保留证据）**：V2 文档参数表声明 13 种 dtype 且对 950 无排除，但 `op_api/aclnn_nonzero_v2.cpp` 的 `GetDtypeSupportList()` 在 950（DAV_3510，IsRegbase=true）走 `ASCEND910B_DTYPE_SUPPORT_LIST`（10 种，不含 UINT16/UINT32/UINT64）。功能用例按文档公开契约生成 13 种 dtype，UINT16/UINT32/UINT64 三类用例存在被 161002 拒绝的风险，已标注待上板验证；建议文档或代码侧对齐（V1 无此问题，950 走 REGBASE 列表含 13 种）。

## 7. 结论

aclnnNonzeroV2（V2 接口（转置布局 [D, N]，out 支持非连续））L0/L1/L2 用例生成完成，4A/4B/4C/4D 全部通过，可交付归档。
