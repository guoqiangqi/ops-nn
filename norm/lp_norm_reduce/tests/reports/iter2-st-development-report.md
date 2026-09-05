# lp_norm_reduce 迭代二 ST 开发报告（B 轨道：TTK 用例扩展）

日期：2026-09-04 ｜ 任务：PLAN.md iterations[2].wave1.b ｜ 场景：test-development

## 1. 交付物

| 交付物 | 位置 | 说明 |
| --- | --- | --- |
| TTK 用例 CSV 扩展 | `tests/ttk/ttk_kernel_lp_norm_reduce.csv` | 202 行 = 迭代一 9 + 迭代二 193（启用 189 + `is_enabled=False` 报错映射 4）；表头 13→14 列（新增 `is_enabled`，空值回退默认 True，已核对 TTK 字段解析器回退链） |
| golden 自测证据 | `tests/reports/golden_selftest_iter2.log` | 新增分支×dtype 组合已知期望值断言 158/158 PASS + 迭代一 50/50 无回归 |
| CSV 解析证据 | `tests/reports/ttk_csv_validate_iter2.log` | ttk list 202 raw 全解析（198 列出 + 4 禁用跳过）；--validate 仅 SOC_NOT_SUPPORT（本机未装算子包的环境态，与迭代一 9/9、lp_norm_update 300/300 同态）；字段级+语义级 202/202 |
| 自测脚本 | `tests/assets/golden_selftest_iter2.py` | 断言来源 = spec machine_check 期望值 + all_same 解析解，非循环论证 |
| TEST.md 更新 | `docs/TEST.md` v1.3 | §12.3 迭代二批次记录；§12.4 联调确认点 ①② 闭环结论 |
| golden.py | `tests/assets/golden.py` | **核对结论：无需修改**（7 分支/空 Tensor/重复 axes/0 维语义迭代一已全实现，迭代二 158 项断言 + 迭代一回归 50 项均通过） |

## 2. 迭代二批次构成（与 TEST.md §12.3 映射一致）

| 组 | 行数 | 内容 |
| --- | --- | --- |
| 分支矩阵基线 | 24 | 8p 代表值（INT_MAX/INT_MIN/0/1/2/3/-1/4，覆盖 7 分支）× 3 dtype × (2,3)×[1]；L0 矩阵行优先（17 行取自 L0），L1 补 fp16（7 行），fp32/pninf→L0#002(ax1_kd)、bf16/p0→L0#003(3d_ax01) 兜底 |
| keepdim 两态 | 18 | (2,3)×[1]×kd（缺则全轴 kd） |
| 全轴 0 维输出 | 10 | (2,3)×[]（迭代一 b11 fp16/fp32 按 config 去重） |
| 负轴 | 13 | (2,3)×[-1]（缺则 1D） |
| 首轴 | 18 | (2,3)×[0]（缺则 1D） |
| 重复 axes | 23 | [-1,1] 同轴异写（缺则 [1,1] 字面） |
| rank/多轴变体 | 48 | 1d/1d8/3d_full/3d_ax01/3d_ax012/3d_ax2/0d/4d+/5d+/…（每格 ≤2；排除 b1 场景与大规模/分载/group，迭代三承接） |
| 边界锚定 | 35 | b2×3（0 维）/b3×3（[0,4]全轴 sum→0）/b6×3（[2,0,3]归约维空→0）/b8×3（[0,4]×[-1]空输出）/b8c×6（±inf 空输出不报错）/b12-b17×18（分支精确值）/e1×3/e2×3/e3×3/e4×1/e5×3 |
| L2 报错映射 | 4 | b4/b5/b7/b7x 空×±inf 预期报错，`is_enabled=False` |

分支×dtype 覆盖：24/24 格全实现，每格 5-13 个不同 config（含迭代一）；行级 provenance 记录于 remark（`iter2{组}: …; 源=L0/L1/L2#行号`）。

## 3. 关键技术决策

1. **TTK kernel 模式不支持报错断言（已核对）**：`TestcaseOp` 全部字段（9 公共 + 17 专有，`complete_headers`）无 error-expected 类字段，执行侧仅 precision PASS/FAIL 判定 → 空×±inf 报错用例（L2 #1-#4）按 TEST.md §12.4② 预案以 `is_enabled=False` 落 CSV 留档，**报错断言由 arch35 tiling UT 看护**（TEST.md §10.2 GRAPH_FAILED 断言，A2 任务交付），GEIR 样例迭代三补充；golden 侧防御性抛错同步验证（I2-ERR 组 4 项）。
2. **0 维 `((),)` 输入解析支持确认**（TEST.md §12.4①）：ttk list 解析 202 raw 全通过，5 条 0 维输入行（b2×3 + 0d 变体×2）在列 → b2 锚定保留 CSV，无需转 GEIR 看护。
3. **批次文件策略**：扩展既有单文件 `ttk_kernel_lp_norm_reduce.csv`（TEST.md §12.1 约定 + 家族先例 lp_norm_update 单文件 300 条），未另建批次文件。
4. **去重规则**：与迭代一按 config（dtype+ptag+shape+attrs+ranges）去重；L0/L1 同 config 双行取 L0（门槛批优先）。

## 4. 验收标准核对（迭代二）

- [x] L0+L1 迭代二批次用例已实现（L0 矩阵 17 + L1 多 shape/锚定 172 + L2 映射 4）
- [x] CPU Golden 自测通过（机器证据：158/158 PASS + 迭代一回归 50/50，`golden_selftest_iter2.log`）
- [x] CSV 可被 ttk list 解析（202 raw 全解析，0 维 `((),` 输入/输出格式均正确，`ttk_csv_validate_iter2.log`）
- [x] 与 TEST.md §12 分批映射一致（§12.3 已记录批次构成与行数）
- [x] 未执行任何 git 操作

## 5. 遗留与承接

- 迭代三：L1 全量余量（大规模/分载/group 路径、b1、epsilon/vinf 变体、全 pair 组合）+ L2 #5-#9 + GEIR 静/动态图样例；§12.4③ group 用例时长与优先级标注。
- NPU 执行：本机 CANN 未装 lp_norm_reduce 算子包（SOC_NOT_SUPPORT 环境态），上板执行待算子包部署后进行（迭代二验收以 CSV/golden 机器证据 + A 轨道联调为准）。
