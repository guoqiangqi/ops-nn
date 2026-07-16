# MuonBmmScaleAdd Tiling UT 输出报告

## 1. 测试目标

验证 Host Tiling 在给定输入 shape、alpha、beta 和 AIC 数量后，写入的 raw `MuonBmmScaleAddTilingData`、
tilingKey、blockDim 和 workspace 与设计公式一致。本测试不验证 Kernel 数值计算。

测试源码：

```text
optim/muon_bmm_scale_add/tests/ut/op_host/test_muon_bmm_scale_add_tiling.cpp
```

## 2. 校验范围

`OutputsMatchExpectedForRepresentativeShapes` 对以下输出逐项断言：

- 问题规模：`batch/m/n/k`；
- 调度信息：`taskNum/coreNum/activeCoreNum/roundNum/batchSplit/mBlockNum/nBlockNum`；
- tile：`mTile/nTile/kL1Tile/kL0Tile`；
- 物理对齐：`cubeMAlign/cubeNAlign/cubeKAlign/fixpipeMAlign/fixpipeNAlign`；
- buffer：`l0ABufNum/l0BBufNum/epilogueBufNum`；
- ASW：`aswWindowLen/scheduleReserved`；
- epilogue：`alpha/beta`；
- context 输出：tilingKey、blockDim、workspace 和 raw TilingData size。

固定输出的实际值如下：

| 字段 | 实际值 |
| --- | ---: |
| `batchSplit` | 1 |
| `nTile` | 256 |
| `kL1Tile` | 128 |
| `kL0Tile` | 64 |
| `cubeMAlign/cubeNAlign/cubeKAlign` | 16/16/32 |
| `fixpipeMAlign/fixpipeNAlign` | 16/16 |
| `l0ABufNum/l0BBufNum/epilogueBufNum` | 2/2/1 |
| `scheduleReserved` | 0 |
| workspace | 0 B |
| raw TilingData size | 128 B |

## 3. 输出用例与结果

测试环境使用 DAV_3510 能力模型，AIV 数固定为 AIC 数的 2 倍，输入输出 dtype/format 固定为 BF16/ND。

| Case | B/M/N/K | alpha/beta | AIC | mTile/nTile/kL1/kL0 | mBlock/nBlock | task/active/round | window | key | 结果 |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `baseline_no_beta` | 2/128/256/64 | 0.5/1.0 | 8 | 32/256/128/64 | 4/1 | 8/8/1 | 2 | 0 | PASS |
| `baseline_scaled_beta` | 2/128/256/64 | 0.5/0.25 | 8 | 32/256/128/64 | 4/1 | 8/8/1 | 2 | 1 | PASS |
| `mn_tail_two_rounds` | 1/300/513/128 | 1.25/-0.5 | 8 | 100/256/128/64 | 3/3 | 9/8/2 | 2 | 1 | PASS |
| `single_task_m1` | 1/1/1/32 | 2.0/1.0 | 8 | 2/256/128/64 | 1/1 | 1/1/1 | 2 | 0 | PASS |
| `full_32_cores` | 1/1024/512/128 | 1.0/1.0 | 32 | 64/256/128/64 | 16/2 | 32/32/1 | 4 | 0 | PASS |
| `task_52_tail_round` | 13/256/1024/128 | 0.75/2.0 | 32 | 256/256/128/64 | 1/4 | 52/32/2 | 4 | 1 | PASS |

`08_asw_algorithm_implementation.md` 第 12 节的 5 组推导用例也已加入同一个表驱动测试：

| Case | B/M/N/K | alpha/beta | AIC | mTile/nTile/kL1/kL0 | mBlock/nBlock | task/active/round | window | key | 结果 |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- |
| `asw_doc_case1_single_row` | 1/1/128/64 | 1.0/1.0 | 8 | 2/256/128/64 | 1/1 | 1/1/1 | 2 | 0 | PASS |
| `asw_doc_case2_nk_tail` | 1/300/600/130 | 1.0/1.0 | 4 | 150/256/128/64 | 2/3 | 6/4/2 | 2 | 0 | PASS |
| `asw_doc_case3_snake_tail_window` | 1/1100/600/64 | 1.0/1.0 | 32 | 100/256/128/64 | 11/3 | 33/32/2 | 4 | 0 | PASS |
| `asw_doc_case4_batch_stride` | 2/300/512/64 | 1.0/1.0 | 4 | 150/256/128/64 | 2/2 | 8/4/2 | 2 | 0 | PASS |
| `asw_doc_case5_large_5012` | 1/5012/5012/64 | 1.0/1.0 | 32 | 252/256/128/64 | 20/20 | 400/32/13 | 4 | 0 | PASS |

结果说明：

- `beta == 1.0F` 的 case 均生成 NO_BETA key 0；
- 其他 beta 值均原样写入 TilingData，并生成 HAS_BETA key 1；
- `blockDim` 在所有 case 中均等于 `activeCoreNum`；
- `task_52_tail_round` 验证 32 核下两轮执行，第二轮只有 20 个有效 task；
- 11 个 case 的期望字段与实际 raw TilingData 完全一致；新增 `DocumentExamplesMatchAswCoordinateOrder` 对文档用例中的主窗口、尾窗口、N 蛇形和大尺寸窗口边界进行了坐标断言。

## 4. 失败路径

| 场景 | 期望状态 | 实际状态 | 结果 |
| --- | --- | --- | --- |
| 输入 dtype 改为 FP16 | `GRAPH_FAILED` | `GRAPH_FAILED` | PASS |
| NPU 架构改为 DAV_2201 | `GRAPH_PARAM_INVALID` | `GRAPH_PARAM_INVALID` | PASS |
| raw TilingData 容量为 127 B | `GRAPH_FAILED` | `GRAPH_FAILED` | PASS |

## 5. 执行方法

编译 Host UT：

```bash
cmake --build build --target nn_op_host_ut -j8
```

开启 CANN 日志并只执行 Tiling 输出用例：

```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_GLOBAL_LOG_LEVEL=0
LD_LIBRARY_PATH="build/tests/ut/op_host:/usr/local/Ascend/cann-9.1.0-beta.3/x86_64-linux/lib64:/usr/local/Ascend/cann-9.1.0-beta.3/lib64:${LD_LIBRARY_PATH}" \
  build/tests/ut/op_host/nn_op_host_ut \
  --gtest_filter='MuonBmmScaleAddTiling.*' \
  --gtest_color=no
```

本次执行结果：`OutputsMatchExpectedForRepresentativeShapes` 和 `DocumentExamplesMatchAswCoordinateOrder` 均通过，前者覆盖 11 组 Tiling 输出，后者覆盖文档用例的关键 ASW 坐标边界。测试进程退出码为 0。

## 6. 结论

当前 Host Tiling 对代表性静态 shape、M/N 尾块、单任务、满核、多轮调度和两个 beta 模板分支均生成了符合设计的输出。
raw TilingData ABI、tilingKey、blockDim 和 workspace 的 Host 侧契约已经由 UT 固定。
