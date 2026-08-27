# Conv3DTransposeV2 small-kernel 性能优化验证报告

## 基本信息

- 分支提交：`906136920`（验证期间工作区包含未提交优化）
- 测试平台：`Ascend950DT_9592`
- 测试模式：ops-test-kit `kernel` 在线编译
- 测试算子：`Conv3DTransposeV2`
- 原始用例：`case/a16w16-fp16-case.csv`，共 210 条
- 历史对比：`case/perf-compare-result.csv`，其中劣化 95 条、提升 95 条、持平 20 条
- 核数约束：small-kernel 固定 8 AIC；其他 tiling 保留自身核数策略
- 时间口径：UTC
- 隔离测试目录：`/tmp/opsnn-smallkernel-perf.b5uPPz`
- Kernel 接线：隔离包 `tbe/impl` 指向当前工作区 `build/tbe`；上板测试时源码与生成目录中的 `conv3d_dx_small_kernel.h` SHA256 均为 `ed6be581ec3c7658acc17b90d0f1d50ea6db6ed7af52edaa72a39febb40a9ed7`

## 改动简述

当前候选最终版本为 V5，自 V1 到 V5 的演进如下。

| 版本 | 改动简述 | 状态 |
|---|---|---|
| V1 | small-kernel 在能力判断阶段统一约束为 8 AIC；候选与最终 tiling 使用同一套 L0A/L0B 容量计算；FP16 group=1 分段 K 的目标下限为 32；Kernel 用 L0A/L0B ping/pong 预取下一 K 块并与当前 Mmad 重叠。 | 有效实验 |
| V2 | 尝试移除宽 N 必须 full-K 的限制。 | 无效实验：只编译了对象集合，未重新链接 host 共享库；实测仍加载 V1，不作为代码结论。 |
| V3 | group=1 全部场景把 FP16 目标 `baseK` 从 32 提升到 64。 | 有效实验，但全局策略不成立：大空间工作量场景受益，小场景因 M 工作块增多而劣化。 |
| V4 | group=1 按每核平均空间工作量自适应：超过 `MAX_BASE_MN` 时目标 K=64，否则目标 K=32；group>1 只保留真实 L0 容量与硬件边界约束。 | 有效实验，但条件过粗：单 N 块也会被压缩 baseM，造成 15 条用例 tiling 退化。 |
| V5 | 在 V4 基础上增加 N 维条件：仅当每核空间工作量超过 `MAX_BASE_MN` 且 `cinAlign > n0` 时优先扩大 baseK；单 N 块优先保留 baseM。 | 当前候选；95 条历史劣化集上板验收完成。 |

V5 的实现要点：

1. `baseM/baseN/baseK` 都来自 host tiling，group=1 与 group>1 共用同一 Kernel 物理块契约。
2. L0A/L0B 在 K 维开启双缓冲；L0C 保持单缓冲，不跨 M/N 工作块复用。
3. Kernel 先装载 K0，随后在当前 K 块 Mmad 前预取下一 K 块到另一个 L0A/L0B bank，并在 Mmad 后释放当前 bank。
4. group=1 的 M/K 权衡同时考虑每核空间工作量和 N 块数。只有存在多个 N 基础块、可从 N 维并行获益时，才允许为更大的 baseK 主动压缩 baseM；单 N 块避免增加 M/Fixpipe 工作块。
5. group>1 不进入上述 group=1 启发式，但与 group=1 一样严格使用 host 下发的 `baseM/baseN/baseK`，并受真实 L0A/L0B/L0C 容量约束。

## 事件记录

| UTC 时间 | 事件 | 改动或测试 | 结果 |
|---|---|---|---|
| 2026-08-27 10:13:39 | host 首轮编译 | `bash build.sh --ophost -j16` | 成功，生成 `build/libophost_nn.so`。 |
| 2026-08-27 11:38:19 | 隔离自定义包构建 | `--jit --soc=ascend950 --vendor_name=smallkernel_perf --ops=conv3d_transpose_v2` | 成功，生成自定义 run 包。 |
| 2026-08-27 11:40:27 | 隔离安装 | 安装到 `/tmp/opsnn-smallkernel-perf.b5uPPz` | 成功，未覆盖系统 CANN。 |
| 2026-08-27 11:42:31 | ads84 接线检查 1 | 自定义包缺少动态 Python 入口 | `DYN_OPERATOR_NOT_FOUND`，Kernel 未执行，结果无效。 |
| 2026-08-27 11:46:06 | ads84 接线检查 2 | 增加源码目录链接 | 仍命中内置 `impl`，Kernel 未执行，结果无效。 |
| 2026-08-27 11:48:49 | ads84 接线检查 3 | 显式增加自定义 TBE 路径 | 自定义 `impl` 缺少包入口，Kernel 未执行，结果无效。 |
| 2026-08-27 11:53:43 | V1 ads84 冒烟 | 8 核、5 次计时 | 精度、内存 PASS，`22.881 us`。 |
| 2026-08-27 11:56:52 | V1 ads84 稳定计时 | 8 核、20 次计时 | 精度、内存 PASS，`23.003 us`。 |
| 2026-08-27 11:59:36 | 转换用例校验 | 6 条 Conv3DTransposeV2 代表用例 | 6/6 CSV 校验通过。 |
| 2026-08-27 12:04:42 | V1 代表集回归 | 6 条、每条 10 次 | 6/6 精度与内存 PASS，无挂死。 |
| 2026-08-27 12:12:38 | V2 对象编译 | 去除宽 N full-K 限制 | 对象编译成功，但误用 `cust_opmaster` 对象集合目标，未重新链接共享库。 |
| 2026-08-27 12:16:49 | 名义 V2 ads84 | 实际加载 V1 host | `22.964 us`，只作为 V1 重复性数据。 |
| 2026-08-27 12:20:13 | 名义 V2 代表集 | 实际加载 V1 host | 6/6 PASS，只作为 V1 重复性数据。 |
| 2026-08-27 12:24:31 | V3 正确链接 | 使用真实共享库目标，host SHA256=`8a426e40...` | 成功；隔离目录完成哈希核对。 |
| 2026-08-27 12:29:46 | V3 ads84 | 全局目标 K=64、10 次计时 | `256/32/64`，`24.597 us`，相对 V1 变慢。 |
| 2026-08-27 12:33:10 | V3 代表集 | 6 条、每条 10 次 | 6/6 PASS；确认不同空间工作量下收益方向相反。 |
| 2026-08-27 12:35:45 | V4 正确链接 | 自适应 M/K，host SHA256=`e3ac9f04...` | 成功；仅替换隔离目录。 |
| 2026-08-27 12:39:07 | V4 代表集 | 6 条、每条 10 次 | 6/6 精度与内存 PASS，无挂死。 |
| 2026-08-27 12:40:50 | 历史结果盘点 | 解析 `perf-compare-result.csv` | 210 条中有 95 条历史劣化，后续扩大回归集。 |
| 2026-08-27 12:45:04 | V4 ads84 稳定计时 | 8 核、20 次计时 | 精度、内存 PASS，`23.023 us`。 |
| 2026-08-27 12:49:00 | 95 条转换集校验 1 | 未指定完整 950 平台 | DSMI 平台探测失败，未校验用例；结果无效。 |
| 2026-08-27 12:50:00 | 95 条转换集校验 2 | `--plat=Ascend950` | 平台 ini 不存在，未校验用例；结果无效。 |
| 2026-08-27 12:50:07 | 95 条转换集校验 3 | `--plat=Ascend950DT_9592` | 95/95 CSV 校验通过。 |
| 2026-08-27 12:52:52～13:02:49 | V4 历史劣化集回归 | 95 条、每条 10 次 | 88 条执行并通过；7 条 `DYN_OPERATOR_BUILD_LOST`，Kernel 未执行。74 条命中 8 核 small-kernel。 |
| 2026-08-27 13:05:55 | pad 形状 NCDHW 补充校验 | 7 条同形状重复用例 | 7/7 CSV 校验通过。 |
| 2026-08-27 13:06:48～13:08:04 | pad 形状 NCDHW 补充回归 | 7 条、每条 10 次 | 7/7 `DYN_OPERATOR_BUILD_LOST`，Kernel 未执行；不能作为功能失败。 |
| 2026-08-27 13:10:49～13:12:06 | V4 三条退化例独立复测 | 独立在线编译 | 3/3 `DYN_OPERATOR_BUILD_LOST`，Kernel 未执行；结果无效。 |
| 2026-08-27 13:13:32～13:14:51 | V4 三条退化例加 anchor 复测 | 尝试稳定在线编译代表名 | 4/4 `DYN_OPERATOR_BUILD_LOST`，Kernel 未执行；结果无效。 |
| 2026-08-27 13:16:22～13:18:06 | V4 ads75 稳定别名 | 8 核、20 次 | `256/16/64`，`33.426 us`，精度、内存 PASS。 |
| 2026-08-27 13:18:33～13:20:13 | V4 ads82 稳定别名 | 8 核、20 次 | `512/16/32`，`49.405 us`，精度、内存 PASS。 |
| 2026-08-27 13:21:11～13:22:52 | V1 ads75 稳定别名 | 临时切换 V1 host，8 核、20 次 | `512/16/32`，`26.029 us`，精度、内存 PASS；证明 V4 单 N 块策略错误。 |
| 2026-08-27 13:27:49 | V5 host 正确链接 | 增加“多 N 块”条件，host SHA256=`6e9da7f2...` | 编译成功；仅替换 `/tmp` 隔离包并完成哈希核对。 |
| 2026-08-27 13:29:35～13:30:56 | V5 ads75 首轮 | 8 核、20 次，遗漏 Golden 插件 | `512/16/32`，`26.100 us`，内存 PASS；Golden `UNSUPPORTED`，仅性能有效、精度无效。 |
| 2026-08-27 13:40:06～13:41:55 | V5 ads75 有效复测 | 加载 Conv3DTransposeV2 Golden，8 核、20 次 | `512/16/32`，`26.028 us`，精度 99.9967%、内存 PASS。 |
| 2026-08-27 13:44:55～13:55:49 | V5 历史劣化集全量回归 | 95 条、每条 10 次 | 95/95 性能、精度、内存 PASS；无超时、挂死或在线编译缺失。 |
| 2026-08-27 14:01:27 | 最终静态检查 | `git diff --check` 与 Kernel 同步配对 strict 扫描 | 均通过；扫描 1 个变更 Kernel 文件，0 finding。 |

## 环境与接线失败记录

| 用例 | 事件 | 是否执行 Kernel | 状态 | 结论 |
|---|---|---:|---|---|
| `ads_0516_testcase_84` | 11:42 接线检查 1 | 否 | `DYN_OPERATOR_NOT_FOUND` | 不计入精度或性能结论。 |
| `ads_0516_testcase_84` | 11:46 接线检查 2 | 否 | `DYN_OPERATOR_NOT_FOUND` | 不计入精度或性能结论。 |
| `ads_0516_testcase_84` | 11:48 接线检查 3 | 否 | `DYN_OPERATOR_NOT_FOUND` | 不计入精度或性能结论。 |
| 6 条代表集 | 名义 V2 | 是 | 实际加载 V1 host | 可用于 V1 重复性观察，不可用于评价 V2 源码改动。 |

## 用例测试结果

表中的基本块顺序统一为 `baseM/baseN/baseK`。

### ads84 主劣化用例

| 版本 | group | 核数 | baseM/baseN/baseK | K 次数 | 耗时 (us) | 精度 | 内存 | 相对历史 current | 相对 baseline |
|---|---:|---:|---|---:|---:|---:|---|---:|---:|
| 历史 current | 1 | 8 | `688/32/16` | 32 | 42.810 | - | - | - | +94.32% |
| 历史 baseline | 1 | - | - | - | 22.031 | - | - | -48.54% | - |
| 修改前在板安装包复测 | 1 | 8 | `688/32/16` | 32 | 24.341 | 99.99609375% | PASS | -43.14% | +10.49% |
| V1，20 次 | 1 | 8 | `496/32/32` | 16 | 23.003 | 99.99609375% | PASS | -46.27% | +4.41% |
| 名义 V2，实际 V1，5 次 | 1 | 8 | `496/32/32` | 16 | 22.964 | 99.99609375% | PASS | -46.36% | +4.23% |
| V3，10 次 | 1 | 8 | `256/32/64` | 8 | 24.597 | 99.99609375% | PASS | -42.54% | +11.65% |
| V4，20 次 | 1 | 8 | `496/32/32` | 16 | 23.023 | 99.99609375% | PASS | -46.22% | +4.50% |

### 代表集：V1 与 V4 对比

| 用例 | group | 历史 current / baseline (us) | V1 baseM/baseN/baseK | V1 (us) | V4 baseM/baseN/baseK | V4 (us) | 精度 | 内存 | V4 相对 current | V4 相对 baseline |
|---|---:|---:|---|---:|---|---:|---:|---|---:|---:|
| `e2e_bev...10758...1657` | 1 | 155.030 / 71.745 | `336/32/48` | 95.285 | `336/32/48` | 95.231 | 99.99224344889322% | PASS | -38.57% | +32.74% |
| `ads_0516_testcase_66` | 1 | 32.550 / 15.182 | `512/16/32` | 12.137 | `256/16/64` | 12.119 | 100.0% | PASS | -62.77% | -20.18% |
| `ads_0516_testcase_64` | 1 | 49.350 / 26.484 | `288/32/48` | 15.747 | `288/32/48` | 15.934 | 99.99321831597221% | PASS | -67.71% | -39.84% |
| `ads_0516_testcase_23` | 1 | 20.000 / 9.557 | `480/32/32` | 8.574 | `480/32/32` | 8.566 | 99.99657346491229% | PASS | -57.17% | -10.37% |
| `ads_0516_testcase_50` | 1 | 63.490 / 31.302 | `512/32/32` | 37.215 | `128/64/256` | 35.783 | 99.99622163318452% | PASS | -43.64% | +14.32% |
| `ads_0516_testcase_72` | 4 | 23.460 / 12.604 | `512/32/64` | 20.523 | `960/32/16` | 14.682 | 99.99891493055556% | PASS | -37.42% | +16.49% |

### V3 全局 K=64 反例实验

| 用例 | V3 baseM/baseN/baseK | V3 (us) | 对 V1 的方向 | 结论 |
|---|---|---:|---|---|
| `ads_0516_testcase_84` | `256/32/64` | 24.597 | 变慢 6.93% | 小场景不应全局压缩 M。 |
| `e2e_bev...10758...1657` | `256/32/64` | 97.412 | 变慢 2.23% | batch 已提供并行度，继续增加 M 块无收益。 |
| `ads_0516_testcase_23` | `224/32/64` | 9.567 | 变慢 11.58% | 空间工作量小，工作块开销主导。 |
| `ads_0516_testcase_64` | `128/32/128` | 17.177 | 变慢 9.08% | 大 K 不代表必须缩小 M，空间工作量仍是关键。 |
| `ads_0516_testcase_50` | `128/64/256` | 35.708 | 提升 4.05% | 大空间工作量可用更大 K 减少 K 循环。 |
| `ads_0516_testcase_66` | `256/16/64` | 11.682 | 提升 3.75% | 每核需多轮 M，扩大 K 有收益。 |
| `ads_0516_testcase_72` | `960/32/16` | 14.742 | 提升 28.17% | group>1 不受 group=1 M/K 启发式约束时更优。 |

### V4 扩大回归与 V5 修复验证

| 测试集/版本 | 总数 | Kernel 执行 | 精度 PASS | 内存 PASS | 8 核 small-kernel | 说明 |
|---|---:|---:|---:|---:|---:|---|
| V4 历史劣化集 | 95 | 88 | 88 | 88 | 74 | 7 条在线产物缺失，未执行 Kernel。 |
| V4 pad NCDHW 补充 | 7 | 0 | 0 | 0 | 0 | 7 条均为 `DYN_OPERATOR_BUILD_LOST`，结果无效。 |
| V4 独立三例复测 | 3 | 0 | 0 | 0 | 0 | 3 条均为 `DYN_OPERATOR_BUILD_LOST`，结果无效。 |
| V4 加 anchor 复测 | 4 | 0 | 0 | 0 | 0 | 4 条均为 `DYN_OPERATOR_BUILD_LOST`，结果无效。 |
| V5 ads75 无 Golden | 1 | 1 | 0 | 1 | 1 | 性能有效，精度未评估。 |
| V5 ads75 有 Golden | 1 | 1 | 1 | 1 | 1 | 有效稳定计时。 |
| V5 历史劣化集 | 95 | 95 | 95 | 95 | 74 | 全部执行完成，无挂死或超时。 |

V5 全量测试的路径分布：8 核 small-kernel 74 条（group=1 为 71 条、group=4 为 3 条）；其他 tiling 21 条（1 核 7 条、2 核 3 条、32 核 1 条、36 核 10 条）。以下性能汇总只用 74 条目标 small-kernel 评价本次改动。

| 对比口径 | 改善 | 劣化 | 平均变化 | 中位变化 | 最好 | 最差 |
|---|---:|---:|---:|---:|---:|---:|
| V5 对历史 current | 73 | 1 | -41.44% | -44.35% | -68.26% | +1.98% |
| V5 对历史 baseline | 61 | 13 | -14.10% | -10.83% | -51.38% | +33.06% |

唯一相对历史 current 仍劣化的目标用例是 `ads_0516_testcase_82`：V5 为 `49.215 us`，历史 current 为 `48.260 us`，劣化 1.98%。该用例在 V4 全量回归为 `49.192 us`、V4 稳定别名为 `49.405 us`，且 V4/V5 均为 `512/16/32`，因此它不是 V5 启发式改动引入的回退，而是当前 Conv3DTransposeV2 实测与历史 ExtendConvTranspose 数据之间的残余差异。

V5 相对 V4 有 15 条用例改变 tiling，15/15 均改善，平均改善 11.62%，范围 1.26%～21.49%。典型结果如下。

| 用例 | V4 M/N/K | V4 us | V5 M/N/K | V5 us | V5 对 V4 |
|---|---|---:|---|---:|---:|
| `ads_0516_testcase_75` | `256/16/64` | 33.494 | `512/16/32` | 26.352 | -21.32% |
| `ads_0516_testcase_76` | `256/16/64` | 53.535 | `320/16/48` | 49.769 | -7.03% |
| `ads_0516_testcase_40` | `256/16/64` | 27.309 | `512/16/32` | 23.784 | -12.91% |
| `pv...nets_80...155` | `256/16/64` | 33.436 | `512/16/32` | 26.263 | -21.45% |
| `ads_0516_testcase_66` | `256/16/64` | 12.086 | `512/16/32` | 11.916 | -1.41% |

### L0 双缓冲覆盖

| 路径 | 数量 | L0A/L0B/L0C buffer 数 | 说明 |
|---|---:|---|---|
| 分段 K small-kernel | 71 | `2/2/1` | L0A/L0B 真正 ping/pong，L0C 单缓冲。 |
| 单次 full-K small-kernel | 3 | `1/1/1` | 仅一个 K 块，无下一块可预取，双缓冲不会产生收益。 |

因此，目标不是无条件把 L0 buffer 数设为 2，而是在 `kIter >= 2` 且容量合法时开启真实 producer→consumer 的 L0A/L0B ping/pong。V5 的 74 条目标用例中有 71 条实际启用，另外 3 条为单 K 迭代。

### V5 全量逐用例结果

表中基本块顺序为 `baseM/baseN/baseK`；`L0A/B/C=2/2/1` 表示 A、B 双缓冲且 C 单缓冲。历史 current/baseline 来源于 `perf-compare-result.csv`，V5 来源于本次 Conv3DTransposeV2 Kernel 模式上板结果。

| # | 用例 | group | 路径/核数 | L0A/B/C | M/N/K | V5 us | 精度 | 内存 | 历史 current | baseline | 对 current | 对 baseline | 结果 |
|---:|---|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| 1 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_21_deconv_Conv2DTranspose_23` | 4 | small-8/8 | 2/2/1 | 960/32/16 | 14.680 | 99.99891493055556 | OK,OK | 23.490 | 16.771 | -37.51% | -12.47% | PASS |
| 2 | `god_net_stage1_cut_custom_PartitionedCall_god_model_ConvTranspose_448_Conv2DTranspose_485` | 1 | 其他/1 | 2/2/1 | 512/128/32 | 77.748 | 99.99224950396825 | OK,OK | 80.760 | 61.979 | -3.73% | +25.44% | PASS |
| 3 | `ads_0516_testcase_36` | 1 | small-8/8 | 2/2/1 | 368/32/32 | 11.325 | 99.99457465277779 | OK,OK | 21.930 | 13.490 | -48.36% | -16.05% | PASS |
| 4 | `ads_0516_testcase_75` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 26.352 | 99.99782986111111 | OK,OK | 32.370 | 24.870 | -18.59% | +5.96% | PASS |
| 5 | `ads_0516_testcase_76` | 1 | small-8/8 | 2/2/1 | 320/16/48 | 49.769 | 99.99240451388889 | OK,OK | 57.140 | 50.833 | -12.90% | -2.09% | PASS |
| 6 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_88_deconv_Conv2DTranspose_279` | 1 | small-8/8 | 2/2/1 | 320/16/48 | 49.829 | 99.9921875 | OK,OK | 58.440 | 51.719 | -14.73% | -3.65% | PASS |
| 7 | `mono3d_side_lite_8c_PartitionedCall_ConvTranspose_105_Conv2DTranspose_3` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 13.949 | 99.99567667643228 | OK,OK | 34.820 | 22.135 | -59.94% | -36.98% | PASS |
| 8 | `ads_0516_testcase_84` | 1 | small-8/8 | 2/2/1 | 496/32/32 | 22.923 | 99.9950284090909 | OK,OK | 42.810 | 22.031 | -46.45% | +4.05% | PASS |
| 9 | `pv_fe_fr_lane_8c_PartitionedCall_ConvTranspose_91_Conv2DTranspose_9` | 1 | small-8/8 | 2/2/1 | 288/32/48 | 15.708 | 99.99050564236111 | OK,OK | 48.050 | 27.917 | -67.31% | -43.73% | PASS |
| 10 | `e2e_bev_base_quant_final_PartitionedCall_ConvTranspose_10758_Conv2DTranspose_1657` | 1 | small-8/8 | 2/2/1 | 336/32/48 | 95.467 | 99.992307027181 | OK,OK | 155.030 | 71.745 | -38.42% | +33.06% | PASS |
| 11 | `cognition_NN_int8_no_quant_dry_8c_PartitionedCall_ConvTranspose_598_Conv2DTranspose_70` | 1 | 其他/36 | 2/2/2 | 256/64/64 | 22.106 | 99.99671088324654 | OK,OK | 49.610 | 43.828 | -55.44% | -49.56% | PASS |
| 12 | `ads_0516_testcase_56` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 13.829 | 99.99423556857639 | OK,OK | 28.150 | 17.214 | -50.87% | -19.66% | PASS |
| 13 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_84_deconv_Conv2DTranspose_273` | 1 | small-8/8 | 2/2/1 | 320/16/48 | 49.810 | 99.99782986111111 | OK,OK | 54.820 | 51.719 | -9.14% | -3.69% | PASS |
| 14 | `fisheye_element_mod_quant_8c_PartitionedCall_ConvTranspose_801_Conv2DTranspose_260` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 24.005 | 99.99565972222221 | OK,OK | 32.420 | 25.573 | -25.96% | -6.13% | PASS |
| 15 | `ads_0516_testcase_48` | 1 | 其他/36 | 2/2/2 | 256/64/64 | 21.662 | 99.99476841517857 | OK,OK | 72.420 | 66.120 | -70.09% | -67.24% | PASS |
| 16 | `cognition_NN_int8_no_quant_dry_8c_PartitionedCall_ConvTranspose_466_Conv2DTranspose_122` | 1 | small-8/8 | 2/2/1 | 256/32/64 | 25.686 | 99.99503152412281 | OK,OK | 54.270 | 44.687 | -52.67% | -42.52% | PASS |
| 17 | `ads_0516_testcase_13` | 1 | 其他/36 | 2/2/2 | 256/64/64 | 22.095 | 99.99637179904514 | OK,OK | 50.290 | 44.115 | -56.06% | -49.91% | PASS |
| 18 | `ads_0516_testcase_69` | 1 | small-8/8 | 2/2/1 | 128/16/128 | 22.030 | 99.99457465277779 | OK,OK | 31.610 | 29.818 | -30.31% | -26.12% | PASS |
| 19 | `ads_0516_testcase_40` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 23.784 | 99.99782986111111 | OK,OK | 33.070 | 25.052 | -28.08% | -5.06% | PASS |
| 20 | `ads_0516_testcase_62` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 11.877 | 99.99430338541667 | OK,OK | 23.910 | 16.719 | -50.33% | -28.96% | PASS |
| 21 | `qr_det_8c_PartitionedCall_ConvTranspose_95_Conv2DTranspose_3` | 1 | small-8/8 | 2/2/1 | 496/32/32 | 22.905 | 99.99431818181819 | OK,OK | 41.150 | 25.104 | -44.34% | -8.76% | PASS |
| 22 | `god_net_stage2_8c_PartitionedCall_ConvTranspose_1863_Conv2DTranspose_71` | 1 | 其他/36 | 2/2/2 | 256/64/64 | 21.594 | 99.99534970238095 | OK,OK | 72.160 | 66.406 | -70.07% | -67.48% | PASS |
| 23 | `ads_0516_testcase_34` | 1 | small-8/8 | 2/2/1 | 96/32/160 | 33.823 | 99.99186197916666 | OK,OK | 61.300 | 32.943 | -44.82% | +2.67% | PASS |
| 24 | `pv_fe_fr_lane_8c_PartitionedCall_ConvTranspose_96_Conv2DTranspose_3` | 1 | small-8/8 | 2/2/1 | 320/32/48 | 21.433 | 99.99186197916666 | OK,OK | 48.150 | 30.339 | -55.49% | -29.35% | PASS |
| 25 | `ads_0516_testcase_64` | 1 | small-8/8 | 2/2/1 | 288/32/48 | 15.664 | 99.99050564236111 | OK,OK | 49.350 | 26.484 | -68.26% | -40.85% | PASS |
| 26 | `cognition_NN_int8_8c_PartitionedCall_ConvTranspose_466_Conv2DTranspose_156` | 1 | small-8/8 | 2/2/1 | 256/32/64 | 25.727 | 99.99605948464912 | OK,OK | 54.270 | 43.906 | -52.59% | -41.40% | PASS |
| 27 | `ads_0516_testcase_61` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 14.130 | 99.99491373697916 | OK,OK | 35.000 | 20.078 | -59.63% | -29.62% | PASS |
| 28 | `fisheye_depth_mod_quant_8c_PartitionedCall_ConvTranspose_136_Conv2DTranspose_36` | 1 | small-8/8 | 2/2/1 | 368/32/32 | 11.119 | 99.99457465277779 | OK,OK | 21.120 | 19.115 | -47.35% | -41.83% | PASS |
| 29 | `fisheye_element_mod_quant_8c_PartitionedCall_ConvTranspose_804_Conv2DTranspose_172` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 23.976 | 99.99472966269842 | OK,OK | 37.210 | 25.651 | -35.57% | -6.53% | PASS |
| 30 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_80_deconv_Conv2DTranspose_155` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 26.263 | 99.99782986111111 | OK,OK | 32.810 | 25.859 | -19.95% | +1.56% | PASS |
| 31 | `ads_0516_testcase_33` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 23.987 | 99.99198717948717 | OK,OK | 37.210 | 24.401 | -35.54% | -1.70% | PASS |
| 32 | `god_net_stage2_8c_PartitionedCall_ConvTranspose_2187_Conv2DTranspose_65` | 1 | small-8/8 | 1/1/1 | 128/64/256 | 35.549 | 99.99675447978672 | OK,OK | 63.570 | 32.031 | -44.08% | +10.98% | PASS |
| 33 | `ads_0516_testcase_41` | 1 | small-8/8 | 2/2/1 | 336/32/48 | 95.262 | 99.99128977457681 | OK,OK | 155.940 | 73.359 | -38.91% | +29.86% | PASS |
| 34 | `fisheye_depth_mod_quant_8c_PartitionedCall_ConvTranspose_97_Conv2DTranspose_28` | 1 | small-8/8 | 2/2/1 | 368/32/32 | 11.201 | 99.99348958333333 | OK,OK | 21.020 | 16.745 | -46.71% | -33.11% | PASS |
| 35 | `fisheye_element_mod_quant_8c_PartitionedCall_ConvTranspose_138_Conv2DTranspose_13` | 1 | small-8/8 | 2/2/1 | 96/32/160 | 33.834 | 99.98589409722223 | OK,OK | 60.940 | 34.271 | -44.48% | -1.28% | PASS |
| 36 | `ads_0516_testcase_50` | 1 | small-8/8 | 1/1/1 | 128/64/256 | 35.507 | 99.99597943018354 | OK,OK | 63.490 | 31.302 | -44.07% | +13.43% | PASS |
| 37 | `ads_0516_testcase_22` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 27.346 | 99.99554951985678 | OK,OK | 48.980 | 38.073 | -44.17% | -28.17% | PASS |
| 38 | `ads_0516_testcase_79` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 29.835 | 99.99479166666667 | OK,OK | 40.760 | 30.573 | -26.80% | -2.41% | PASS |
| 39 | `fisheye_depth_mod_quant_8c_PartitionedCall_ConvTranspose_154_Conv2DTranspose_18` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 23.985 | 99.99432425213676 | OK,OK | 36.800 | 25.729 | -34.82% | -6.78% | PASS |
| 40 | `ads_0516_testcase_26` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 20.875 | 99.99435424804688 | OK,OK | 45.940 | 34.609 | -54.56% | -39.68% | PASS |
| 41 | `pv_net_front_narrow_cut_PartitionedCall_ConvTranspose_1322_Conv2DTranspose_462` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 30.117 | 99.98871527777777 | OK,OK | 41.510 | 31.406 | -27.45% | -4.10% | PASS |
| 42 | `ads_0516_testcase_65` | 1 | small-8/8 | 2/2/1 | 320/32/48 | 21.505 | 99.98914930555556 | OK,OK | 47.210 | 29.922 | -54.45% | -28.13% | PASS |
| 43 | `ads_0516_testcase_32` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 26.730 | 99.99593098958334 | OK,OK | 45.310 | 27.839 | -41.01% | -3.98% | PASS |
| 44 | `ads_0516_testcase_31` | 1 | small-8/8 | 2/2/1 | 368/32/32 | 11.074 | 99.9951171875 | OK,OK | 21.590 | 13.646 | -48.71% | -18.85% | PASS |
| 45 | `god_net_stage1_8c_PartitionedCall_ConvTranspose_1745_Conv2DTranspose_207` | 1 | small-8/8 | 2/2/1 | 304/32/48 | 5.407 | 99.99609375 | OK,OK | 10.990 | 8.255 | -50.80% | -34.50% | PASS |
| 46 | `cognition_NN_int8_8c_PartitionedCall_ConvTranspose_598_Conv2DTranspose_98` | 1 | 其他/36 | 2/2/2 | 256/64/64 | 22.064 | 99.99637179904514 | OK,OK | 49.530 | 44.635 | -55.45% | -50.57% | PASS |
| 47 | `ads_0516_testcase_81` | 1 | small-8/8 | 2/2/1 | 496/32/32 | 22.929 | 99.99573863636364 | OK,OK | 42.710 | 22.865 | -46.31% | +0.28% | PASS |
| 48 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_53_deconv_Conv2DTranspose_555` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 29.670 | 99.9982638888889 | OK,OK | 41.480 | 31.484 | -28.47% | -5.76% | PASS |
| 49 | `ads_0516_testcase_9` | 1 | 其他/36 | 2/2/2 | 256/128/64 | 15.070 | 99.99496459960938 | OK,OK | 59.710 | 45.625 | -74.76% | -66.97% | PASS |
| 50 | `god_net_stage1_cut_custom_PartitionedCall_fm_model_ConvTranspose_145_Conv2DTranspose_150` | 1 | 其他/36 | 2/2/2 | 256/128/64 | 20.401 | 99.99648805648562 | OK,OK | 88.850 | 46.016 | -77.04% | -55.67% | PASS |
| 51 | `det_model_8c_PartitionedCall_ConvTranspose_96_Conv2DTranspose_13` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 8.561 | 99.9940035635965 | OK,OK | 20.550 | 13.724 | -58.34% | -37.62% | PASS |
| 52 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_93_deconv_Conv2DTranspose_480` | 1 | 其他/2 | 2/2/1 | 368/128/32 | 41.092 | 99.99240451388889 | OK,OK | 69.140 | 65.052 | -40.57% | -36.83% | PASS |
| 53 | `pv_net_front_narrow_cut_PartitionedCall_ConvTranspose_1910_Conv2DTranspose_68` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 26.431 | 99.99891493055556 | OK,OK | 34.060 | 26.771 | -22.40% | -1.27% | PASS |
| 54 | `ads_0516_testcase_12` | 1 | small-8/8 | 2/2/1 | 256/32/64 | 25.775 | 99.99486019736842 | OK,OK | 53.670 | 43.438 | -51.98% | -40.66% | PASS |
| 55 | `ads_0516_testcase_82` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 49.215 | 99.99160766601562 | OK,OK | 48.260 | 45.078 | +1.98% | +9.18% | PASS |
| 56 | `obstacle_narrowcrop_8c_PartitionedCall_wrappers_0_nets_1_ups_0_0_Conv2DTranspose_3` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 33.392 | 99.99338785807291 | OK,OK | 58.570 | 50.391 | -42.99% | -33.73% | PASS |
| 57 | `pv_net_front_narrow_cut_PartitionedCall_ConvTranspose_1779_Conv2DTranspose_426` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 29.887 | 99.99457465277779 | OK,OK | 41.720 | 31.302 | -28.36% | -4.52% | PASS |
| 58 | `fisheye_depth_mod_quant_8c_PartitionedCall_ConvTranspose_146_Conv2DTranspose_23` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 26.768 | 99.99416775173611 | OK,OK | 45.000 | 29.036 | -40.52% | -7.81% | PASS |
| 59 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_50_deconv_Conv2DTranspose_549` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 29.848 | 99.99131944444444 | OK,OK | 41.690 | 31.667 | -28.40% | -5.74% | PASS |
| 60 | `ads_0516_testcase_70` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 15.451 | 99.99593098958334 | OK,OK | 31.640 | 20.573 | -51.17% | -24.90% | PASS |
| 61 | `fisheye3d_avp_8c_PartitionedCall_ConvTranspose_124_Conv2DTranspose_3` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 20.562 | 99.99374389648438 | OK,OK | 45.390 | 42.292 | -54.70% | -51.38% | PASS |
| 62 | `traffic_light_sign_tolox_8c_PartitionedCall_wrappers_0_nets_1_ups_1_0_Conv2DTranspose_220` | 1 | small-8/8 | 2/2/1 | 496/32/32 | 22.938 | 99.9950284090909 | OK,OK | 42.010 | 22.760 | -45.40% | +0.78% | PASS |
| 63 | `det_model_8c_PartitionedCall_ConvTranspose_105_Conv2DTranspose_7` | 1 | small-8/8 | 2/2/1 | 448/32/32 | 20.170 | 99.99486019736842 | OK,OK | 38.490 | 25.156 | -47.60% | -19.82% | PASS |
| 64 | `collision_det_8c_PartitionedCall_ConvTranspose_105_Conv2DTranspose_87` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 27.266 | 99.99402364095053 | OK,OK | 50.490 | 44.062 | -46.00% | -38.12% | PASS |
| 65 | `ads_0516_testcase_77` | 1 | small-8/8 | 2/2/1 | 320/16/48 | 49.868 | 99.99479166666667 | OK,OK | 58.490 | 53.646 | -14.74% | -7.04% | PASS |
| 66 | `pv_net_front_narrow_cut_PartitionedCall_ConvTranspose_1775_Conv2DTranspose_421` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 29.819 | 99.98263888888889 | OK,OK | 39.710 | 34.635 | -24.91% | -13.91% | PASS |
| 67 | `ads_0516_testcase_66` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 11.916 | 99.99457465277779 | OK,OK | 32.550 | 15.182 | -63.39% | -21.51% | PASS |
| 68 | `e2e_bev_base_quant_final_PartitionedCall_ConvTranspose_7992_Conv2DTranspose_478` | 1 | 其他/36 | 2/2/2 | 256/128/64 | 15.443 | 99.99595642089844 | OK,OK | 61.930 | 48.516 | -75.06% | -68.17% | PASS |
| 69 | `ads_0516_testcase_24` | 1 | small-8/8 | 2/2/1 | 448/32/32 | 20.278 | 99.9937894051535 | OK,OK | 37.600 | 23.411 | -46.07% | -13.38% | PASS |
| 70 | `ipm_new_mod_quant_8c_PartitionedCall_ConvTranspose_96_Conv2DTranspose_102` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 13.627 | 99.99525282118056 | OK,OK | 28.460 | 16.562 | -52.12% | -17.72% | PASS |
| 71 | `ads_0516_testcase_73` | 1 | 其他/2 | 2/2/1 | 368/128/32 | 41.007 | 99.99131944444444 | OK,OK | 68.570 | 61.432 | -40.20% | -33.25% | PASS |
| 72 | `pv_net_front_narrow_cut_PartitionedCall_ConvTranspose_1783_Conv2DTranspose_431` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 29.557 | 99.99305555555556 | OK,OK | 40.960 | 31.510 | -27.84% | -6.20% | PASS |
| 73 | `e2e_sparsebev_mod_8c_PartitionedCall_ConvTranspose_92_Conv2DTranspose_405` | 1 | 其他/36 | 2/2/2 | 256/128/64 | 15.270 | 99.99526977539062 | OK,OK | 60.420 | 46.536 | -74.73% | -67.19% | PASS |
| 74 | `god_net_stage2_8c_PartitionedCall_ConvTranspose_2280_Conv2DTranspose_83` | 1 | 其他/36 | 2/2/2 | 256/64/64 | 21.433 | 99.99423556857639 | OK,OK | 73.050 | 65.833 | -70.66% | -67.44% | PASS |
| 75 | `ads_0516_testcase_43` | 1 | small-8/8 | 2/2/1 | 304/32/48 | 5.400 | 99.99609375 | OK,OK | 11.510 | 7.109 | -53.08% | -24.04% | PASS |
| 76 | `pv_fe_fr_lane_8c_PartitionedCall_ConvTranspose_128_Conv2DTranspose_21` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 12.095 | 99.99457465277779 | OK,OK | 32.030 | 15.755 | -62.24% | -23.23% | PASS |
| 77 | `pv_front_narrow_front_8c_PartitionedCall_wrappers_0_nets_4_ups_1_0_Conv2DTranspose_372` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 15.198 | 99.99430338541667 | OK,OK | 32.030 | 18.880 | -52.55% | -19.50% | PASS |
| 78 | `ads_0516_testcase_57` | 1 | 其他/32 | 2/2/2 | 256/128/64 | 13.060 | 99.99432033962674 | OK,OK | 46.170 | 43.307 | -71.71% | -69.84% | PASS |
| 79 | `ads_0516_testcase_80` | 1 | small-8/8 | 2/2/1 | 160/16/96 | 30.107 | 99.99305555555556 | OK,OK | 42.600 | 31.198 | -29.33% | -3.50% | PASS |
| 80 | `fisheye_depth_mod_quant_8c_PartitionedCall_ConvTranspose_107_Conv2DTranspose_13` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 26.990 | 99.99525282118056 | OK,OK | 44.870 | 28.958 | -39.85% | -6.80% | PASS |
| 81 | `god_net_stage2_8c_PartitionedCall_ConvTranspose_2347_Conv2DTranspose_89` | 1 | small-8/8 | 1/1/1 | 128/64/256 | 35.572 | 99.99675447978672 | OK,OK | 63.930 | 32.682 | -44.36% | +8.84% | PASS |
| 82 | `ads_0516_testcase_23` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 8.575 | 99.99914336622807 | OK,OK | 20.000 | 9.557 | -57.12% | -10.28% | PASS |
| 83 | `ads_0516_testcase_39` | 1 | small-8/8 | 2/2/1 | 512/16/32 | 24.008 | 99.99627976190476 | OK,OK | 36.540 | 25.443 | -34.30% | -5.64% | PASS |
| 84 | `god_net_stage1_cut_custom_PartitionedCall_fm_model_ConvTranspose_236_Conv2DTranspose_550` | 1 | 其他/2 | 2/2/1 | 256/256/64 | 67.430 | 99.98973059275794 | OK,OK | 90.520 | 70.651 | -25.51% | -4.56% | PASS |
| 85 | `ads_0516_testcase_63` | 1 | small-8/8 | 2/2/1 | 512/32/32 | 33.474 | 99.99338785807291 | OK,OK | 57.270 | 48.099 | -41.55% | -30.41% | PASS |
| 86 | `obstacle_narrowcrop_8c_PartitionedCall_wrappers_0_nets_1_ups_1_0_Conv2DTranspose_51` | 1 | small-8/8 | 2/2/1 | 480/32/32 | 11.805 | 99.99348958333333 | OK,OK | 24.110 | 16.094 | -51.04% | -26.65% | PASS |
| 87 | `god_net_stage1_cut_custom_PartitionedCall_god_model_ConvTranspose_2237_Conv2DTranspose_409` | 1 | small-8/8 | 2/2/1 | 304/32/48 | 5.356 | 99.99609375 | OK,OK | 11.090 | 6.771 | -51.70% | -20.90% | PASS |
| 88 | `backbone_8c_PartitionedCall_ConvTranspose_470_Conv2DTranspose_22` | 1 | 其他/1 | 2/2/1 | 512/128/32 | 78.000 | 99.98876178075396 | OK,OK | 81.300 | 68.021 | -4.06% | +14.67% | PASS |
| 89 | `testcase_quant_ultra_net_0002` | 1 | 其他/1 | 2/2/1 | 512/128/32 | 77.797 | 99.98566158234127 | OK,OK | 79.870 | 58.281 | -2.60% | +33.49% | PASS |
| 90 | `testcase_ultra_net_0002` | 1 | 其他/1 | 2/2/1 | 512/128/32 | 77.844 | 99.99302455357143 | OK,OK | 79.640 | 50.573 | -2.26% | +53.92% | PASS |
| 91 | `testcase_requant_relu_ultra_net_0002` | 1 | 其他/1 | 2/2/1 | 512/128/32 | 77.735 | 99.98759920634922 | OK,OK | 81.150 | 54.089 | -4.21% | +43.72% | PASS |
| 92 | `testcase_requant_ultra_net_0002` | 1 | 其他/1 | 2/2/1 | 512/128/32 | 77.973 | 99.98527405753968 | OK,OK | 80.700 | 61.146 | -3.38% | +27.52% | PASS |
| 93 | `testcase_quant_relu_ultra_net_0002` | 1 | 其他/1 | 2/2/1 | 512/128/32 | 77.801 | 99.98837425595238 | OK,OK | 81.380 | 58.750 | -4.40% | +32.43% | PASS |
| 94 | `ads_0516_testcase_72` | 4 | small-8/8 | 2/2/1 | 960/32/16 | 14.823 | 99.99803331163194 | OK,OK | 23.460 | 12.604 | -36.82% | +17.61% | PASS |
| 95 | `pv_net_front_narrow_parking_8c_PartitionedCall_wrappers_0_nets_13_deconv_Conv2DTranspose_19` | 4 | small-8/8 | 2/2/1 | 960/32/16 | 14.561 | 99.99844021267361 | OK,OK | 23.120 | 16.432 | -37.02% | -11.39% | PASS |

## 最终总结

1. V5 在 95 条历史劣化用例上实现 95/95 性能执行、精度和内存检查通过，无超时、挂死或在线编译缺失；其中 74 条为本次关注的 8 核 small-kernel。
2. 74 条目标用例相对历史 current 为 73 条改善、1 条残余劣化，平均改善 41.44%；相对 baseline 为 61 条改善、13 条仍慢，平均改善 14.10%。
3. V4 的根因不是“baseK 越大越好”，而是单 N 块被空间工作量条件误判后，baseM 从 512 压到 256，M/Fixpipe 工作块翻倍。V5 增加多 N 块条件后，15 条受影响用例全部改善。
4. group=1 和 group>1 都由 host tiling 下发 `baseM/baseN/baseK`，Kernel 不再固定按 16 列推进；group>1 不受 group=1 启发式影响。3 条 group=4 目标用例保持 `960/32/16`。
5. L0A/L0B 双缓冲已在 71 条分段 K 用例真实启用，3 条单次 full-K 场景保留单缓冲；这与实际 K 迭代数和容量契约一致。
6. `ads_0516_testcase_82` 的 1.98% 残余差异在 V4/V5 tiling 与耗时上均稳定，不属于 V5 回退；若要求所有用例都严格反超历史 current，应单独分析 Conv3DTransposeV2 与 ExtendConvTranspose 的调用/测量口径或该 shape 的其他流水开销。

## 结果产物

| 产物 | SHA256 | 说明 |
|---|---|---|
| `case/conv3d_transpose_v2-small-kernel-v4-results.csv` | `729d37266cac9529478da45a5e224cc027fe4f634fb5db8bf47a174fd3fd202a` | V4 的 95 条原始 TTK 输出，含 7 条在线编译缺失。 |
| `case/conv3d_transpose_v2-small-kernel-v5-results.csv` | `e192b349d03d87986e2725d2fd2d231f648422afa072080a741593809f581118` | V5 的 95 条原始 TTK 输出，95/95 执行完成。 |
| `case/conv3d_transpose_v2-a16w16-fp16-degraded95-cases.csv` | `206bff86db6f2fe58567369b02b09ef055ff29017e59fc221c359d2e4238c770` | 从原始 ExtendConvTranspose 用例转换出的 Conv3DTransposeV2 输入。 |
