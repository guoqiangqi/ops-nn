# A16W8 ND Per-Group Blaze 迁移验证报告

验证时间：2026-08-12 UTC

## 验证结论

目标 A16W8 per-group 子集已在本机 Ascend950PR_958b（DAV_3510）完成自定义算子包安装和 ACLNN 功能验证。扩展后的 20 个正向 case 在同一次 TTK 执行中全部 PASS（20/20，100%，绝对精度门限 0.001），覆盖小/中/大 shape 6/6/8、V2/V3 10/10、FP16/BF16 11/9、Weight 非转置/转置 13/7、6 组 group size，以及 K 与 group size 整除/非整除 9/11。另有一个 transposeX 负向探针按预期被 DAV_3510 参数校验拒绝。

## 验证范围

- A：FP16/BF16；W：INT8 ND；A16W8 伪量化。
- `transA=false`；`transB=false/true`；per-group scale，可选 antiquant offset 和 bias。
- group size 覆盖 32/64/96/128/160/256，覆盖 M/N/K 尾块及 K 与 group size 整除、非整除。
- 仅 `SUB_ALGORITHM == WQBMMV2_SUB_ALGO_ANTI_REG_SCSC`、A16/W8/ND、per-group、`transA=false` 且 `Y` 与 `A` 同类型时选择 Blaze；`Y=INT8` 保留原 RegBase 输出 ABI，其余路径保留原 RegBase/N-first 行为。

## 代码改动

`ops-tensor` 新增 per-group Scheduler、BlockMmad/prologue、反量化、layout/policy 支持，以及正负向主机测试。`ops-nn` 新增 RegBase 到 Blaze 的适配器、分发选择、Blaze 系统测试用例和迁移方案。

适配器的活动依赖闭包中无旧转换器依赖；共享入口的最终树内容与原实现一致，未作为本次迁移改动文件。Blaze 接入通过 RegBase 的受限模板特化完成，避免改变其他输出类型的 ABI。

修复记录：初始宽泛特化将所有 per-group 输出类型送入 Blaze，`Y=INT8` 参数在编译期触发 `CType != AType` 静态断言。已将特化收窄为 `Y == A`，INT8 输出继续使用原 RegBase；目标 4 组重新编译通过。

## 构建与算子包

环境：CANN 9.1.0（`V100R001C11B063`），ccec clang 15.0.5。构建使用 `/tmp/a16w8-pergroup-blaze-20260811/cann-overlay` 隔离 tensor_api overlay，固定 ops-tensor tensor_api SHA 为 `ad3d3bf04dddfb94370c534c39bdd305d8e38d88`。

- 算子包配置包含 34 个兼容参数组合；本次迁移验证集按 A16W8 per-group 约束筛出 4 个代表性变体（FP16/BF16、ND/兼容布局），4 个 `.o` 和 4 个 `.json` 均非空。其余组合不是本次功能结论。
- host tiling、opapi、opmaster、opsproto 目标构建成功。聚合 package 目标尝试下载本机不存在的 Eigen/Abseil 后被受限网络阻断；随后离线构建各包组件，并通过 `cmake -P build/cmake_install.cmake` 完成标准安装清单 staging。
- 算子包：`/home/d00607560/repo/ops-nn/build_out/cann-ops-nn-wqbmm_blaze_linux-x86_64.run`
- SHA256：`d9182ae869c510687270b19418f9c66f7b7bf51dcd976534b8877317a778ab10`
- Makeself `--check`：`SHA256 checksums are OK. All good.`
- 隔离安装目录：`/tmp/a16w8-pergroup-blaze-20260811/install-fixed4`
- 隔离安装返回 `SUCCESS`，生成 `vendors/wqbmm_blaze_nn/bin/set_env.bash`；当前包布局包含 `libcust_opmaster_rt2.0.so` 和 `libes_nn.so`，系统目录校验因只读文件系统跳过，使用 `--force --install-path` 完成安装验证。

## 功能验证

| 检查项 | 结果 |
|---|---|
| Scheduler 正常、尾块、N-major 场景 | PASS（`per-group scheduler harness: PASS`） |
| Scheduler 非法尺寸、core、offset、buffer 场景 | PASS（主机测试） |
| Group-window 对齐、跨组、空区间、group size 为零 | PASS（主机测试） |
| 目标 A16W8 per-group kernel 编译与 manifest | PASS，4/4 非空 `.o` + `.json` |
| 算子包完整性与隔离安装共享库加载 | PASS |
| Ascend950 ACLNN 设备数值对比 | PASS，3/3，`aclnn-fixed4-all.csv` |
| 扩展 A16W8 per-group ACLNN 正向回归 | PASS，20/20，`results/a16w8-pergroup-20cases-final2.csv`；case 定义为 `tests/st/arch35/ttk_aclnn_wqbmm_a16w8_pergroup_20cases.csv` |
| transposeX 支持域负向探针 | PASS（按预期拒绝），`results/a16w8-pergroup-transx-negative.log`；DAV_3510 要求 x 不转置且连续 |
| K=96、group=32 小 shape 原实现基线探针 | 原实现与自定义包均在 tiling 阶段失败，未计入 20 个正向通过率 |
| 大尺寸 tail/ND->NZ 路径 | PASS，`st_v2_fp16_s8_pergroup_bias`，100% |
| 20 次设备采样功能回归 | PASS，`aclnn-fixed4-perf.csv` |
| ops-tensor 官方 kernel UT | PASS，6/6，`ops-tensor-kernel-ut-final.log` |

功能验证使用 TTK ACLNN 原调用链、相同手工输入和 CPU golden；自定义包通过 `ASCEND_CUSTOM_OPP_PATH` 注入。20-case 结果中 FP16/BF16、V2/V3、非转置/Weight 转置、bias/offset 和 K-tail 均有覆盖。初始探针 `M=8,K=96,N=33/32,group=32` 在系统原实现和自定义包均返回 `Failed to execute tiling`，因此替换为可执行的 `M=8,K=128,N=32,group=32` 并纳入最终 20/20；该替换不改变覆盖维度，原始失败日志保留在 `results/a16w8-pergroup-20cases.log` 和 `results/a16w8-pergroup-s02-baseline.log`。此前大尺寸用例的错误 82 在 fixed4 中消失，输出精度为 100%。

## 性能验证结果

fixed4 与原实现按交错 A/B 顺序各运行 3 个独立进程，每进程预热后执行 `--run 21`，保留 20 条原始 `aicore_time(us)` 记录。三进程样本中位数的再中位数如下：FP16 小用例 2.980/2.900 us（fixed4/原实现，1.0276，回退 2.76%）；BF16 V3 小用例 3.115/2.980 us（1.0453，回退 4.53%）；大尺寸 bias 10.295/10.205 us（1.0088，回退 0.88%）。默认 `<=1.0` 门限下性能门禁未通过；尚无性能负责人例外验收决定。原始 CSV 位于 `perf-raw/`，运行日志为 `perf-*.log`。

## 复现证据

完整命令与输出证据位于 `/tmp/a16w8-pergroup-blaze-20260811/`，重点包括 `results/a16w8-pergroup-20cases-final2.csv`、`results/a16w8-pergroup-20cases-final2.log`、`results/a16w8-pergroup-transx-negative.log`、`results/a16w8-pergroup-s02-baseline.log`、`results/dump-fixed-final.csv`、`results/dump-base-final.csv`、`dump-fixed-final/`、`dump-base-final/`、`ops-tensor-kernel-ut-final.log`、`perf-raw/`、`results/perf-*.log`、`install-fixed4/`、`pkg-fixed4/` 和 `per_group_scheduler_harness`。
