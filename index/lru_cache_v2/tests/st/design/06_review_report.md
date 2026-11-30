# lru_cache_v2 ST 用例评审报告（06_review_report.md）

## 1. 设计输入与流程

| 项 | 内容 |
|----|------|
| 接口类型 | reg_op（`op_graph/lru_cache_v2_proto.h` + `op_host/lru_cache_v2_def.cpp` + `README.md`），operator_name = `lru_cache_v2`，csv_mode = kernel |
| 目标产品 | Ascend 950PR / Ascend 950DT |
| 流程 | 01 参数清洗 → 02 测试因子 → 03 场景枚举 → 04 约束实现 → 4A 约束校验 → 4B 用例生成 → 4C 自动校验 → 4D 本报告 |

## 2. 阶段 A：约束校验（generate_factor_values.py --validate）

- 追溯完整性：R1~R11 全部登记 [PASS]
- dtype 等值替换检测 [PASS]；validate_constraints 覆盖 11/11 [PASS]
- 约束提取反向校验（MISMATCH=0）[PASS]；辅助函数隔离 [PASS]
- [CONSTRAINT-CONSERVATION] 约束守恒 [PASS]
- 样本试探求解 100 例：约束满足率 100%，NaN 丢弃 0%
- 产出：`05_topology.md`

## 3. 阶段 B：用例生成（generate_test_cases.py）

| 级别 | 文件 | 条数 | 说明 |
|------|------|------|------|
| L0 | `lru_cache_v2_l0_functional.csv` | 39 | 单因子覆盖 + ET-S1 空访问 + BD-S1~S7 边界 + 从 L1 提升 4 条补齐有限值域 |
| L1 | `lru_cache_v2_l1_functional.csv` | 559 | 全量：两两组合（pairwise 80）+ 边界 + 长度边界 + 值域 + infnan + ET/BD/上边界 |
| L2 | `lru_cache_v2_l2_exception.csv` | 60 | EX-S1~S12 约束违反 + 引擎自动域外/维度溢出 |

用例自检（生成器内置三层）：L0 39 条、L1 559 条全部通过 `validate_constraints`。

> 注：`_l1_all_functional.csv` 与 `_l1_functional.csv` 原为"全量/精简"两份，已合并为单一 `_l1_functional.csv`（保留全量 559 条，上边界大 shape 用例不裁剪，由执行端按需跳过）。

## 4. 阶段 C：自动校验（qa_verify_oracle.py）

结果：**全部通过 [OK]**（FAIL 0 项），详见 `qa_auto_report.md`。

- 修复记录（2 轮）：首轮 Q4_yaml_domain 报 3 条值域一致性问题（pre_route_count/is_last_call 上界标注缺失）→ 在 01 取值范围列以 `测试裁剪值域: [lo, hi]` 语法显式声明测试预算裁剪 → 复跑通过。
- 修复记录（4A 首轮）：追溯表策略括号标注与 SOURCE-UNUSED（value_range 形态兼容）→ 修正后通过。

## 5. 场景覆盖结论

| 场景 | 覆盖 | 证据 |
|------|------|------|
| C11-S1-incremental（is_last_call=0 增量） | ✅ | L0 16 条 / L1 213 条（is_last_call 输入值域 (0,0)） |
| C11-S2-flush（is_last_call≠0 收尾） | ✅ | L0 20 条 / L1 346 条（is_last_call 输入值域 (1,255)） |
| ET-S1（空 index_list） | ✅ | [SCENARIO-COVERAGE] Path B 自动 |
| BD-S1~S7（set_num/emb/rows/pre_route_count 上下界 + INT32_MAX 上边界） | ✅ | [SCENARIO-COVERAGE] |
| EX-S1~S12（R1~R5/R8/R9 约束违反 + 空 tensor 异常） | ✅ | L2 60 条全覆盖 |

## 6. dtype/通路覆盖

- int32×{f16,f32}、int64×{f16,f32} 四个注册组合在 L0/L1 全部出现（dtype 锚点枚举）。
- data/cache 值域未显式约束（嵌入表内容），fp16/fp32 走引擎默认值域 + infnan 覆盖（support_infnan 默认 true）。

## 7. 遗留与建议

- L0 报告 `[WARN] L0 未覆盖场景: ['C11-S1', 'C11-S2']` 为校验器机制性误报：`_parse_scenario_ids` 正则 `C\d+-S\d+` 提取了 C11-S1-incremental 的前缀 C11-S1，而 locked 因子匹配表只收 ET/BD 行；实际双场景由 `_last_call_scenario` 锚点枚举覆盖（见 §5 证据）。06 报告据此豁免，不修改场景文件。
- GEIR 通路说明：本算子为 GE IR 图模式专用（aclnn_exclude），上板验证走 TTK geir 通路（`python3 -m ttk geir -i <csv> --plugin tests/assets/golden.py`）；用例 CSV 兼容 kernel/geir 两种 TTK 通路（GEIR 复用 kernel 用例格式）。
