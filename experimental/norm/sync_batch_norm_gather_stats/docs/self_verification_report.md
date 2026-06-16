# SyncBatchNormGatherStats 算子自验证报告

| 项 | 值 |
| --- | --- |
| 算子 | `SyncBatchNormGatherStats`（社区任务 7） |
| 仓库 | `ops-nn`，目标目录 `experimental/norm/sync_batch_norm_gather_stats/` |
| commitId | `2009943ed69279c9f4cd11af4123eb8d7209da5a`（自验证证据绑定的 clean PR 候选代码；master 为 squash 提交） |
| 分支 | `master`（由 `work/07-ops-nn/codex/clean-pr-20260615` squash 生成） |
| 910B 包 SHA256 | `56a40b8722f3659bf1add32b69c7f9348041589ee393a4855b9be9ad385aec4a`（`opp/vendors/custom_nn`） |
| 310P 修复包 SHA256 | `01a0e1d3bb99bccff12b44cff120ad220c9af748f9f6595094e0c2fe76483668` |
| CANN | `cann-9.1.0-beta.1` |
| SoC / 设备 | Ascend `910B1`（Atlas 800T A2）；Ascend `310P3`（Atlas 300V Pro，复验使用 physical device 1） |
| 测试日期 | 2026-06-16（+0800） |

> 本文档基于当前已有实测数据整理。910B full18 精度/性能与 I01-I04 写回已绑定当前 commit `2009943ed`；310P int32 graph 精度矩阵已在真实 310P physical device 1 通过。310P public aclnn 的 FLOAT16/FLOAT `sampleCount` 已确认无需单独追加；当前 commit 的 YOLO-World 复跑仍待追加。

## 1. 测试步骤

测试人员在指定 CANN 版本、带 910B 或 310P 的环境中，可按以下流程完成自验证。约定：

- `$ASCEND=/usr/local/Ascend/cann-9.1.0-beta.1`
- `$REPO` 为克隆出的 `ops-nn` 根目录
- `$AOT` 为 AscendOpTest 根目录
- `$OPP=$ASCEND/opp/vendors/custom_nn`

**1. 构建 910B 算子包**

```bash
cd $REPO
git checkout work/07-ops-nn/codex/clean-pr-20260615
source $ASCEND/set_env.sh
bash build.sh --pkg --experimental --soc=ascend910b --ops=sync_batch_norm_gather_stats -j8
sha256sum build_out/cann-ops-nn-custom_linux-aarch64.run
```

实测包 SHA256：

```text
56a40b8722f3659bf1add32b69c7f9348041589ee393a4855b9be9ad385aec4a  build_out/cann-ops-nn-custom_linux-aarch64.run
```

**2. 安装算子**

```bash
chmod +x build_out/cann-ops-nn-custom_linux-aarch64.run
./build_out/cann-ops-nn-custom_linux-aarch64.run --quiet --force --install-for-all
export ASCEND_CUSTOM_OPP_PATH=$OPP
export LD_LIBRARY_PATH=$OPP/op_api/lib:$ASCEND/lib64:$LD_LIBRARY_PATH
```

**3. 运行 aclnn example smoke**

```bash
cd $REPO
bash build.sh --experimental --soc=ascend910b --ops=sync_batch_norm_gather_stats \
  --examples=sync_batch_norm_gather_stats -j8
```

基础 example 覆盖 `aclnnSyncBatchNormGatherStatsGetWorkspaceSize` 与 `aclnnSyncBatchNormGatherStats` 两段接口调用。写回语义使用 dedicated example `test_aclnn_sync_batch_norm_gather_stats_inplace.cpp` 验证。

**4. 运行 AscendOpTest 精度与性能矩阵**

正式验证使用 full18 泛化矩阵，覆盖主张量 `FLOAT/FLOAT16`、`sampleCount` 的 `INT32/FLOAT/FLOAT16`、小 C、非对齐 C、大 C、N 边界和 not-full-load 边界。case 文件与原始输入数据在任务证据目录归档；AscendOpTest 命令形态如下：

```bash
cd $AOT

# builtin/TBE 基线，干净 OPP
python3 run_test.py -i sync_batch_norm_gather_stats_generalize_prototype.json \
  -c sync_batch_norm_gather_stats_generalize_cases.json \
  -a sbngs_builtin_full18 --op-type builtin \
  -r result_builtin_full18.csv --build --msprof --op

# custom 当前包
python3 run_test.py -i sync_batch_norm_gather_stats_generalize_prototype.json \
  -c sync_batch_norm_gather_stats_generalize_cases.json \
  -a sbngs_custom_full18 --op-type custom \
  --op-path $OPP/op_api \
  -r result_custom_full18.csv --build --msprof --op
```

**5. 310P 复验规则**

310P 复验使用真实 Atlas 300V Pro，不使用 simulator 作为验收结论。当前复验按非 0 物理卡规则执行：

```bash
export ASCEND_RT_VISIBLE_DEVICES=1
# 测试工具中的 -d 0 表示 logical device 0，映射到 physical device 1
```

310P 构建命令：

```bash
cd $REPO
source $ASCEND/set_env.sh
bash build.sh --pkg --experimental --soc=ascend310p --ops=sync_batch_norm_gather_stats -j8
```

## 2. 功能与精度

### 2.1 算子语义

`SyncBatchNormGatherStats` 收集各 device 的 `totalSum`、`totalSquareSum`、`sampleCount`，计算全局 `batchMean` 与 `batchInvstd`，并按照 `momentum` 更新 `mean` 与 `variance`。算子支持 ND 格式：

| 参数 | 类型 | dtype 覆盖 |
| --- | --- | --- |
| `totalSum` / `totalSquareSum` | 输入 | `FLOAT16`、`FLOAT` |
| `sampleCount` | 输入 | `INT32`、`FLOAT16`、`FLOAT` |
| `mean` / `variance` | 输入并写回 | `FLOAT16`、`FLOAT` |
| `batchMean` / `batchInvstd` | 输出 | `FLOAT16`、`FLOAT` |

### 2.2 910B full18 精度矩阵 -- 18 case / 36 输出 PASS

当前 commit `2009943ed` 在 910B 上使用 AscendOpTest 默认阈值通过 full18 矩阵。每个 case 验证 `batchMean` 与 `batchInvstd` 两个输出，合计 36/36 输出 PASS。

原始结果：

```text
/root/workdir/tasks/07-SyncBatchNormGatherStats/example/loop-20260616-task07-run-all-once-01/round-003-910b-full18/result_2009943_custom_full18_20260616.csv
```

| case | dtype / sampleCount | shape | 覆盖点 | 结果 |
| --- | --- | --- | --- | --- |
| G01_min_f32_i32_N1_C1 | fp32 / int32 | N=1, C=1 | 最小 N/C | pass |
| G02_tail_f16_i32_N1_C7 | fp16 / int32 | N=1, C=7 | 小 C 尾块 | pass |
| G03_countf16_f32_N2_C63 | fp32 / fp16 | N=2, C=63 | 非对齐 C + fp16 count | pass |
| G04_countf32_f32_N2_C64 | fp32 / fp32 | N=2, C=64 | 对齐 C + fp32 count | pass |
| G05_tail_f16_i32_N4_C31 | fp16 / int32 | N=4, C=31 | 小中 C 尾块 | pass |
| G06_mid_f32_i32_N8_C127 | fp32 / int32 | N=8, C=127 | 中等非对齐 C | pass |
| G07_mid_f16_i32_N8_C256 | fp16 / int32 | N=8, C=256 | 中等对齐 C | pass |
| G08_scale_f32_i32_N16_C512 | fp32 / int32 | N=16, C=512 | 扩展 C | pass |
| G09_tail_f16_i32_N16_C513 | fp16 / int32 | N=16, C=513 | 大尾块 C | pass |
| G10_large_f32_i32_N32_C1024 | fp32 / int32 | N=32, C=1024 | 大 C | pass |
| G11_large_f16_i32_N32_C1024 | fp16 / int32 | N=32, C=1024 | fp16 大 C | pass |
| G12_n_boundary_f32_i32_N33_C1024 | fp32 / int32 | N=33, C=1024 | N=32/33 边界 | pass |
| G13_n64_f32_i32_N64_C256 | fp32 / int32 | N=64, C=256 | N 扩展 | pass |
| G14_countf16_f16_N128_C128 | fp16 / fp16 | N=128, C=128 | fp16 主输入 + fp16 count | pass |
| G15_notfull_f32_i32_N513_C64 | fp32 / int32 | N=513, C=64 | not-full-load | pass |
| G16_notfull_f16_i32_N1024_C64 | fp16 / int32 | N=1024, C=64 | fp16 not-full-load | pass |
| G17_bigc_f32_i32_N128_C2048 | fp32 / int32 | N=128, C=2048 | 大 C 多核 | pass |
| G18_bigtail_f16_i32_N32_C4095 | fp16 / int32 | N=32, C=4095 | 超大非对齐 C | pass |

### 2.3 910B inplace 写回 -- I01-I04 PASS

dedicated aclnn example 验证 `batchMean`、`batchInvstd`、`mean`、`variance` 四类输出/写回语义。当前 commit 手工编译运行通过：

```text
/root/workdir/tasks/07-SyncBatchNormGatherStats/example/loop-20260616-task07-run-all-once-01/round-004-910b-inplace/i01_i04_910b_current_manual_customtest_retry.log
```

| case | 覆盖 | 结果 |
| --- | --- | --- |
| I01 | fp32 主输入，int32 sampleCount，momentum=0.5，eps=1e-5 | pass |
| I02 | fp16 主输入，int32 sampleCount | pass |
| I03 | fp32 主输入，fp16 sampleCount | pass |
| I04 | fp32 主输入，fp32 sampleCount，momentum=0.99，eps=1e-10 | pass |

日志结论：`inplace I01-I04 overall PASS, totalFails=0`。

### 2.4 310P int32 graph 精度矩阵 -- 15/15 PASS

310P 使用真实 Atlas 300V Pro，设置 `ASCEND_RT_VISIBLE_DEVICES=1`，工具内 logical device 0 映射到 physical device 1。graph primitive 当前覆盖 int32 `sampleCount` 子集，15/15 case PASS。

原始结果：

```text
/root/workdir/tasks/07-SyncBatchNormGatherStats/example/loop-20260614-task07-acceptance-evidence-01/round-008-nonzero-device/full18_310p/result_310p_int32_graph_precision.csv
```

覆盖 case：G01、G02、G05、G06、G07、G08、G09、G10、G11、G12、G13、G15、G16、G17、G18。G03、G04、G14 的 `sampleCount` 为 FLOAT16/FLOAT，已在 910B full18 public aclnn 矩阵覆盖；310P 侧经确认无需单独追加 public aclnn FLOAT16/FLOAT `sampleCount` 复测。

## 3. 性能（910B custom vs builtin/TBE）

任务要求：Atlas 800T A2 上整体性能不低于原 TBE 的 95%。当前 commit `2009943ed` 使用 AscendOpTest 对 full18 矩阵分别运行 builtin/TBE 与 custom，双方同 case、同输入、同设备，均使用 `--msprof --op` 采集 `OpBasicInfo.csv` 的 `Task Duration(us)`。

原始结果：

```text
/root/workdir/tasks/07-SyncBatchNormGatherStats/example/loop-20260616-task07-run-all-once-01/round-003-910b-full18/custom_vs_builtin_perf_summary.csv
```

结论：18/18 case custom 快于 builtin/TBE，满足不低于 TBE 95% 的任务要求。

| case | custom(us) | builtin/TBE(us) | custom/TBE | 结果 |
| --- | ---: | ---: | ---: | --- |
| G01_min_f32_i32_N1_C1 | 5.260105 | 6.080122 | 0.865 | faster |
| G02_tail_f16_i32_N1_C7 | 5.720114 | 6.440129 | 0.888 | faster |
| G03_countf16_f32_N2_C63 | 2.460049 | 3.120062 | 0.788 | faster |
| G04_countf32_f32_N2_C64 | 2.500050 | 3.000060 | 0.833 | faster |
| G05_tail_f16_i32_N4_C31 | 5.660113 | 7.160143 | 0.791 | faster |
| G06_mid_f32_i32_N8_C127 | 3.100062 | 5.340107 | 0.581 | faster |
| G07_mid_f16_i32_N8_C256 | 3.420069 | 8.920178 | 0.383 | faster |
| G08_scale_f32_i32_N16_C512 | 5.360107 | 9.840197 | 0.545 | faster |
| G09_tail_f16_i32_N16_C513 | 4.680094 | 13.480269 | 0.347 | faster |
| G10_large_f32_i32_N32_C1024 | 6.240125 | 14.300286 | 0.436 | faster |
| G11_large_f16_i32_N32_C1024 | 5.900118 | 21.420429 | 0.275 | faster |
| G12_n_boundary_f32_i32_N33_C1024 | 6.260125 | 14.740294 | 0.425 | faster |
| G13_n64_f32_i32_N64_C256 | 5.840117 | 19.160383 | 0.305 | faster |
| G14_countf16_f16_N128_C128 | 6.200124 | 50.961018 | 0.122 | faster |
| G15_notfull_f32_i32_N513_C64 | 22.820456 | 104.222084 | 0.219 | faster |
| G16_notfull_f16_i32_N1024_C64 | 40.980820 | 316.546326 | 0.129 | faster |
| G17_bigc_f32_i32_N128_C2048 | 12.300246 | 43.880878 | 0.280 | faster |
| G18_bigtail_f16_i32_N32_C4095 | 8.000160 | 30.160603 | 0.265 | faster |

## 4. aclnn 多组调用 example

代码目录包含多组 aclnn 调用样例：

| 文件 | 覆盖 |
| --- | --- |
| `examples/test_aclnn_sync_batch_norm_gather_stats.cpp` | 基础两段式 public aclnn 调用，fp32 + int32 sampleCount |
| `examples/test_aclnn_sync_batch_norm_gather_stats_inplace.cpp` | `batchMean`、`batchInvstd`、`mean`、`variance` 写回校验，I01-I04 |
| `examples/arch20/test_aclnn_sync_batch_norm_gather_stats.cpp` | 310P/arch20 public aclnn 入口样例 |
| `examples/test_geir_sync_batch_norm_gather_stats.cpp` | GE/graph 路径样例 |

当前已绑定的 example 结果：I01-I04 在 910B 当前 commit 上 PASS，`totalFails=0`。

## 5. 310P 缺陷定位与修复复验

历史 310P 大规模泛化精度曾暴露真实缺陷：G17（fp32, N=128, C=2048）和 G09（fp16, N=16, C=513）出现间歇性精确 0 漏写，同 case 在 910B 通过。定位结果为 310P arch20 标量 kernel 直写 GM 后 cache flush 不充分。

最终修复仅作用于 `op_kernel/arch20/sync_batch_norm_gather_stats_kernel.h`：保留 `PipeBarrier<PIPE_ALL>()` 与四路 `ENTIRE_DATA_CACHE` 回写，并在 `nTotal < 32` 的 arch20 标量分支每写满一个 cache line 周期 flush。

复验结果：

| 项 | 结果 |
| --- | --- |
| round-007 G09 单点复测 | pass |
| round-008 310P int32 graph 矩阵 | 15/15 pass |

## 6. YOLO-World 模型验证

任务要求：Atlas 300V Pro 上接入 YOLO-World，和 Atlas 800T A2 对比，`box_loss`、`cls_loss`、`dfl_loss` 差值均小于 0.1。

已有历史 commit `9dcf387c6` 的 DDP loss probe 结果如下，且 profiler 证明 `SyncBatchNormGatherStats` 被调用：

| 指标 | 910B | 310P | abs diff | 阈值 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| box_loss | 3.20271 | 3.19011 | 0.01260 | <0.1 | pass |
| cls_loss | 2.46996 | 2.51055 | 0.04059 | <0.1 | pass |
| dfl_loss | 2.07238 | 2.06984 | 0.00254 | <0.1 | pass |

调用计数：910B `syncbn_op_count=2214`，310P `syncbn_op_count=729`。

说明：该模型证据绑定历史 `9dcf387c6`，不直接等同当前 commit `2009943ed` 的最终验收证据；当前 commit 的 YOLO-World 复跑结果待追加。

## 7. 当前结论与待追加项

基于已有数据，当前实现已经完成以下自验证：

- 910B full18 泛化精度：18 case / 36 输出 PASS。
- 910B full18 性能：18/18 custom 快于 builtin/TBE，满足不低于 TBE 95% 的要求。
- 910B public aclnn 写回 example：I01-I04 PASS，`totalFails=0`。
- 310P int32 graph 精度：真实 310P physical device 1 上 15/15 PASS。
- 310P public aclnn FLOAT16/FLOAT `sampleCount`：已确认无需单独追加复测。
- 310P 大 C 漏写缺陷：已修复并通过 G09 单点与 int32 graph 矩阵复验。
- YOLO-World：历史 `9dcf387c6` 证据满足 loss diff < 0.1，当前 commit 待复跑。

仍需追加到最终版自验证报告的项目：

| 项 | 状态 |
| --- | --- |
| 当前 commit `2009943ed` 的 YOLO-World 模型复跑 | 待补 |
