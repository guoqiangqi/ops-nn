# SituGlu msprof op 性能数据报告

- 生成时间: 2026-07-29
- 用例: shape=[112048, 6144], dtype=bfloat16, dim=-1, beta=4.0, linear_beta=25.0, activate_left=True
- 采集工具: `msprof op`（msopprof）
- 采集命令:
  ```
  msprof op \
    --application="python3 tests/net_perf/msprof_op_runner.py" \
    --output=tests/net_perf/msprof_op_output \
    --aic-metrics=PipeUtilization,ArithmeticUtilization,MemoryUB,Occupancy,Memory \
    --warm-up=0 --launch-count=50 --kill=off
  ```
- 采集 metrics: PipeUtilization / ArithmeticUtilization / MemoryUB / Occupancy / Memory
- 运行脚本: `tests/net_perf/msprof_op_runner.py`（warmup=5, active=10, 正向+situ_glu_grad）
- 输出目录: `tests/net_perf/msprof_op_output/OPPROF_20260729172050_HTIZDXADWAZGGDAU/`
- 设备: Ascend910B3, Device Id=0, 频率 1800MHz

## 1. 算子基本信息 (OpBasicInfo)

| 指标 | SituGlu (正向) | SituGluGrad (反向) |
| ---- | --------------- | ------------------ |
| Op Name | SituGlu_bf16_high_performance_1 | SituGluGrad_bf16_high_performance_1 |
| Op Type | vector | vector |
| Task Duration (us) | 7100.58 | 8380.01 |
| Block Dim | 40 | 40 |
| Soc Version | Ascend910B3 | Ascend910B3 |
| Current/Rated Freq | 1800 / 1800 | 1800 / 1800 |

> Task Duration 为单次 kernel 执行耗时（不含 host 侧 launch 开销）。

## 2. 流水利用率 (PipeUtilization)

instance 0，40 个核均值。

| 指标 | SituGlu (正向) | SituGluGrad (反向) | 说明 |
| ---- | --------------- | ------------------ | ---- |
| aiv_time (us) | 7064.85 | 8348.32 | Vector 核总执行时间 |
| aiv_vec_ratio | 0.8604 | 0.8983 | Vector 计算流水占比 |
| aiv_vec_time (us) | 6080.18 | 7482.34 | Vector 计算时间 |
| aiv_mte2_ratio | 0.0873 | 0.1367 | MTE2 搬入流水占比 |
| aiv_mte3_ratio | 0.0342 | 0.0568 | MTE3 搬出流水占比 |
| aiv_scalar_ratio | 0.1076 | 0.1469 | Scalar 流水占比 |

- 正反向均为 **Vector 计算密集型**（vec_ratio > 0.86），MTE2/MTE3 占比较低，说明 kernel 主要瓶颈在计算而非搬数。
- 反向 vec_ratio（0.898）高于正向（0.860），计算更充分；反向 MTE2/MTE3 占比也更高（搬入 grad_y + x，搬出 grad_x），访存压力更大。

## 3. 算术利用率 (ArithmeticUtilization)

| 指标 | SituGlu (正向) | SituGluGrad (反向) |
| ---- | --------------- | ------------------ |
| aiv_vec_fops（每核） | 276,220,858 | 537,203,059 |
| aiv_vec_fp32_ratio | 0.8551 | 0.8861 |
| aiv_vec_misc_ratio | 0.0053 | 0.0122 |
| 全核 FLOPs | ~11.05 G | ~21.49 G |
| 理论算力 (TFLOPS) | ~1.56 | ~2.56 |

- 反向每核 FLOPs（537M）约为正向（276M）的 1.94 倍，反向计算量更大（需计算 situ_a、sigmoid、tanh 导数等多条链路）。
- fp32_ratio 高（正向 0.855、反向 0.886）：bf16 输入在 kernel 内部提升至 fp32 计算精度，计算类型以 fp32 为主。

## 4. UB 带宽 (MemoryUB)

| 指标 | SituGlu (正向) | SituGluGrad (反向) |
| ---- | --------------- | ------------------ |
| aiv_ub_read_bw (GB/s) | 151.40 | 295.88 |
| aiv_ub_write_bw (GB/s) | 145.16 | 238.63 |

- 反向 UB 读写带宽均高于正向（读 295.9 vs 151.4、写 238.6 vs 145.2），反向中间结果更多、UB 压力更大。

## 5. 主存带宽 (Memory)

| 指标 | SituGlu (正向) | SituGluGrad (反向) |
| ---- | --------------- | ------------------ |
| aiv_main_mem_read_bw (GB/s) | 4.54 | 5.77 |
| aiv_main_mem_write_bw (GB/s) | 2.27 | 3.85 |
| GM_to_UB bw_usage_rate (%) | 2.061 | 2.623 |
| UB_to_GM bw_usage_rate (%) | 1.214 | 2.060 |
| GM_to_UB datas (KB) | 33624.125 | — |
| UB_to_GM datas (KB) | 16812.000 | 33624.000 |

- 主存带宽利用率均较低（<3%），说明算子 **非 memory-bound**，瓶颈在计算侧，与 vec_ratio 高一致。
- 正向：读 ~32.8 MB（x 全量 112048×6144×2B≈1.30 GB？实际 per-core 搬入 33624 KB），写 ~16.4 MB（输出减半）。
- 反向：输出 grad_x 与输入 x 同 shape，写出数据量翻倍（33624 KB）。

## 6. Occupancy 摘要

msprof 输出提示：
- vector0/vector1 部分核耗时略高于其他核（负载轻微不均，block 39 最后一个核数据量略少）。
- 个别 core cache 命中率偏低。
- MTE2/MTE3 带宽利用率 < 80%（实际远低于，确认计算 bound）。

## 7. 与 torch_npu.profiler 耗时对照

| 方向 | msprof Task Duration (us) | torch_npu.profiler per_step (us) | 差值(host开销) |
| ---- | ------------------------- | -------------------------------- | -------------- |
| 正向 | 7100.58 | 12746.05 | ~5645 |
| 反向 | 8380.01 | 15069.46 | ~6689 |

- torch_npu.profiler per_step 包含单次 forward/backward 的 host 侧 aclnn 调用框架开销与 op_statistic 全量求和；msprof op 的 Task Duration 为纯 kernel 执行时间。
- 两者差值（~5.6~6.7 ms）为 host launch + aclnn 框架开销，占比约 37%~44%。

## 8. 原始数据位置

```
tests/net_perf/msprof_op_output/OPPROF_20260729172050_HTIZDXADWAZGGDAU/
├── SituGlu_bf16_high_performance_1/       # 正向 kernel（15 个 instance 0-14）
│   └── {0..14}/
│       ├── OpBasicInfo_*.csv
│       ├── PipeUtilization_*.csv
│       ├── ArithmeticUtilization_*.csv
│       ├── MemoryUB_*.csv
│       ├── Memory_*.csv
│       └── dump/  (op_basic_info.txt, aicore_binary.o, DeviceProf*.bin, ...)
└── SituGluGrad_bf16_high_performance_1/  # 反向 kernel（15 个 instance 0-14）
    └── {0..14}/ ...
```
