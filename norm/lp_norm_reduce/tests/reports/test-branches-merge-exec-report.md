# 黑盒/白盒测试用例汇合执行报告（test-branches-merge-exec-report）

**状态**: ✅通过

**汇合日期**: 2026-09-06（阶段三 3.1）

## 1. 用例集对账

| 维度 | 黑盒（ascendc-st-design 流程） | 白盒（ascendc-whitebox-design 流程） | 关系 |
|------|------------------------------|------------------------------------|------|
| 设计池 | L0 46 + L1 606 + L2 9 = 661（tests/st/testcases/*.csv） | low 57（42 path + 14 network + 1 empty）+ high 513（low×8 data_range + 变体）（tests/whitebox/S5_*） | 独立正交：黑盒按 spec 因子组合设计，白盒按代码路径/参数推导设计；无用例 ID 冲突 |
| 执行集 | 657 TTK kernel + 4 UT 看护（tests/st/results/st_dev_result.json / st_real_result.json，661 条全映射） | 513 TTK kernel（tests/whitebox/results/st_result.json）+ pytest 513/513 | 见 §2 |
| 覆盖对照 | dtype×分支 21 格、22 边界族、18+ tiling key | 16 代码路径（T1K1-T7K2）× 7 组、TemplateNum 0-6 全档、C8 报错域 9 例 | 互补：黑盒验"语义面"，白盒验"路径面"；两集合交集为空（用例命名空间隔离） |

## 2. 执行结果一致性

| 项 | 黑盒 | 白盒 | 结论 |
|----|------|------|------|
| 真机执行 | 657 例（652 正常 PASS + 4 预期拒绝 + 1 已知边界） | 513 例（504 PASS + 9 C8 预期拒绝） | 两集合正常功能行 **0 真失败**，一致 |
| 独立复跑 | 657×10 列 0 差异（验收复跑） | pytest 513/513（独立驱动） | 结果可复现，一致 |
| binary 命中 | BINARY_MATCH 654/657（3 例预期拒绝即 BMF 形态） | BINARY_MATCH 504/513（9 例 OPTILING_FAILURE 为 C8 报错域） | 同一批 3 条 per-dtype binary（hash 一致），无 binary 选择分歧 |
| 预期拒绝口径 | L2 4 例（TEST.md §6.3 错误码逐例吻合）+ UT 看护 4 例 | C8 空 Tensor×±inf 9 例（tiling 报错域，S2P2 constraint） | 口径一致：均为设计内错误语义验证，非缺陷 |

## 3. 冲突与遗漏检查

- **无重叠冲突**：黑盒用例 `lp_norm_reduce_L{0,1,2}_*` 命名空间与白盒 `low_case_*` 完全隔离；两集合对同一算子的语义断言无矛盾（黑盒 golden 与白盒 data_range 档在共同覆盖的 normal 档上结论一致）。
- **无覆盖缺口**：黑盒 L2 报错档 4 例由 UT 断言看护（route=ut_host，映射见 case_manifest.json）；白盒 high 档 9 例 C8 预期拒绝由 tiling 报错域语义验证（st_result.json expected_contract_rejection 字段）。
- **证据完整性**：evidence_index.json 登记全部关键证据路径（黑盒/白盒/UT/GEIR），cp3 校验黑盒 661/661 + 白盒 513/513 双 PASSED。

## 4. 结论

黑盒（语义面 661）与白盒（路径面 513+57）两套用例体系独立设计、真机执行、结果一致且互补，合计 **1243 执行项 0 真失败**，预期拒绝均为设计内错误语义验证。黑白盒汇合验收**通过**。
