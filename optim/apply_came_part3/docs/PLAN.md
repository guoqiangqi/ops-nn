# ApplyCamePart3 开发与验收记录

本文记录实现基线和已取得的验收结论。结果只对应生成这些证据时的同源源码、release binary 和用例；任一项发生变化后，应重新执行相应门禁，不沿用旧结论。统一复现入口见[测试说明](../tests/README.md)；正式验收主表和原始证据见 myOpen 交付件 `changwei_deliverables/august/ApplyCamePart3/05_test_result/`。

## 实现基线

- 接口保持 A2 的输入、输出、可选 `global_shape` 和 `use_first_moment` 语义；Ascend 950 复用
  CANN 已有的内部 `aclnnApplyCamePart3` ABI，并以 `aclnn_exclude` 避免重复生成。
- host 侧完成二维非空 shape、dtype、四输出 shape/dtype、可选输入和 workspace 溢出检查；tiling
  根据矩阵形状选择行切分或列切分，并按 UB 容量生成 64 元素对齐 tile。
- arch35 kernel 使用 RegBase/VF 实现 FP32 中间计算，支持 FP16、FP32、BF16 moment；统计量使用
  fused square-add，行/列 partial 按固定 producer 顺序合并。
- 归约的初始 fold 参数在 Scalar 侧预计算。VF/callee 调用链内没有运行时 `if`、`while`、三元表达式、`break`
  或 `continue`，只使用 `uint16_t` 规范 `for` 循环和编译期 `if constexpr`。归约内层边界在该次内层循环期间不变，后续 stage 仍由外层状态驱动；不凭源码声称已生成特定 VLOOP。最终总和使用
  TwoSum 补偿归约并保留 IEEE 特殊值传播。
- 设计约束、数值顺序和边界语义以 [DESIGN.md](DESIGN.md) 与
  [REQUIREMENTS.md](REQUIREMENTS.md) 为准。

## 已确认验收记录

| 验收项 | 覆盖 | 结果与证据 |
|---|---|---|
| VF 静态约束与 arch35 构建 | 5 个 `__simd_vf__`、2 个 `__simd_callee__`、Ascend 950 kernel | 静态检查和 kernel 构建通过 |
| host UT | infer-shape/dtype、行/列 tiling、三种 moment dtype、非法 shape/dtype | 10/10 通过；复现见 [tests/README.md](../tests/README.md) |
| golden UT | moment 更新/保持、两轴归约、零阈值边界、FP64 cross-check、非法 shape | 6/6 通过；复现见 [tests/README.md](../tests/README.md) |
| 内部 ACLNN ABI | 72条普通数值、12条非有限标量、72条`sum_u_rc=[]`负例 | 84/84合法用例执行与公式通过；72/72负例按预期拒绝；正式结果见 myOpen `05_test_result/invoke_path/ApplyCamePart3_invoke_path.csv` |
| GEIR图通路 | 25个shape、50条动态图用例、四输出三方cross-check、XPU耗时 | 连通50/50 PASS，三方精度200/200 PASS，XPU状态50/50 PASS且`device_us`均为正数；正式结果见 myOpen `05_test_result/invoke_path/ApplyCamePart3_invoke_path.csv` |
| 三方精度 | 104 个 case，CPU FP64、A100 compiled PyTorch、Ascend 950 release binary，四路输出 | 严格 L1 为 380/416 PASS、36/416 FAIL，失败均为 FP32 reduction 的 RMSE-only 超限；正式结果见 myOpen `05_test_result/precision/ApplyCamePart3_new_precision_3way.csv` |
| release-kernel 泛化 | 100个shape、800个case、三dtype、optional/属性双分支 | 800 PASS / 0 FAIL / 0 SKIP；正式结果见 myOpen `05_test_result/generalization/ApplyCamePart3_generalization.csv` |
| 跨设备性能 | Ascend 950 release-kernel与A100 `torch.compile(fullgraph=True)`的200个同名case | NPU 200/200 PASS；NPU耗时min/median/mean/P95/max为3.916/21.0265/31.32143/73.8012/140.418 us，A100为113.684483/186.6905595/183.04823407/229.4871093/459.960327 us；折算G/N为2.205831/8.532693/9.242724/25.673682/28.305764，mean与min门禁均PASS；正式结果见 myOpen `05_test_result/performance/ApplyCamePart3_performance.csv` |

跨设备性能门禁为**PASS**。独立三方精度门禁仍存在36/416项严格L1失败，诊断性dtype is-close结果不用于兜底；即使GEIR 50/50、泛化800/800和性能200/200均通过，当前算子整体正式验收结论仍为**FAIL**。

## 回归入口

基础构建、host/golden UT、ACLNN harness、GEIR、release-kernel泛化、三方精度和跨设备性能的固定用例、命令及判据统一维护在 [tests/README.md](../tests/README.md)，不在本文重复保留命令快照。本地执行产生的 CSV、JSON、log 和 summary 不提交到 ops-nn；需要保留的正式证据归档到 myOpen `05_test_result/*/raw/`。
