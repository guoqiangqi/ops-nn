# Whitebox Final Report — gemma_rms_norm_cust

> 本报告对 gemma_rms_norm_cust 算子（broadcast + reduce 复合，RMSNorm 风格）的 whitebox **130** 个用例（**123** runnable + **7** error case）
> 在真实 NPU（Ascend950PR / arch35 / regbase）上完成端到端验证：runnable 用例做 device 输出与 CPU golden 的严格数值比对，并以**每用例独立 msprof 启动**采集 kernel 性能；error 用例确认 host 拒收返回码。

## 1. 总体结果

- 总用例数：**130**（123 runnable + 7 error case）
- **Kernel 崩溃（device ACL 507035 等执行异常）：0**——123 个 runnable 全部产出 device 输出。
- **正确性（runnable 严格数值比对）**：
  - PASS：**119 / 123**（含 1 个 epsilon=-1 退化用例，详见下条）
  - 空 tensor（aclnn 短路 / 无 kernel）：**4**（2 个 A=0 前导空 PASS；2 个 R=0 空 reduce PASS，rstd=NaN 已修复并上板复核，见下）
  - 失败：**0**
- **epsilon=-1 退化用例（contract 外）**：按其 `nan_inf_structure+relative` 判据为 **PASS**——nan 位置 device==golden==torch（519168 个，对应 507/1024 行 mean(x²)<1，sqrt(负)→NaN，IEEE-754 直通）；残留有限值 `max_abs≈4.5e-2` 仅出现在 mean(x²)≈1 奇点行（1/sqrt 条件数放大，mean 误差 2.3e-5），非 bug。
- **R=0 空 reduce（2 例 ci114/115，x=[4,0]/[8,0]，gamma=[0]）：已修复，PASS**。原标 disputed（device=0/~1.0031 vs golden 1/sqrt(eps)）已查明为两个独立 bug：①kernel EMPTY_R 分支 NaN 写错槽（写 OUTBUF_RSTD 而 CopyOutRstd 读 RSTD_FP32），②golden R=0 误取 1/sqrt(eps)。正确语义经四方共识（torch/numpy/reduce 蒸馏知识/kernel 意图）= **rstd=NaN, y 空**。两 bug 已修 + 上板独立复核：device rstd=[NaN] 位模式 0x7fc00000 与 golden 逐位一致。详见 `CRASH_FIX_REPORT.md §7`。
- **Error case 命中**：**7/7**——7 个 expect_failure 用例的 host 实际返回码与 expected_err_code 全部一致（5×561002 + 2×161002）。
- **性能采集**：成功 **119/123**；空 tensor 无 kernel 跳过 **4**；timeout/no_data 跳过 **0**。
- anomaly_flag（崩溃/数值异常）用例：**0**。

## 2. 用例分布

| Group | 用例数 | dtype 分布 | 规模 |
|---|---:|---|---|
| disputed_main | 20 | bfloat16:7, float16:5, float32:8 | small:20 |
| epsilon_sweep | 5 | float32:5 | medium:5 |
| error_cases | 5 | double:1, float16:1, float32:3 | -:5 |
| large | 20 | bfloat16:7, float16:7, float32:6 | large:20 |
| medium | 70 | bfloat16:22, float16:22, float32:26 | medium:70 |
| small | 10 | bfloat16:2, float16:4, float32:4 | small:10 |

- 规模划分：small <100K / medium 1M–20M / large 20M–50M（按 elem_count）。
- runnable dtype 比例：bfloat16×38, float16×38, float32×47。

## 3. 路径与场景覆盖

- **dtype**：float32 / float16 / bfloat16（OpDef 未注册 DOUBLE → 走 error 路径拒收 161002）。
- **RANK 模板**：rank4（rank∈{1,2,3,4}）+ rank8（rank∈{5,6,7,8}）；TilingKey = RANK∈{4,8} × isTailR∈{0,1}。
- **broadcast 模式**：gamma 全轴广播 / 部分前导轴广播 / 同 shape；前导 1 维与 scalar gamma 均覆盖。
- **data_range**：all_ones×1, negative×3, normal×110, tiny_pos×2, with_inf×2, with_nan×2, zero×3（含 with_inf / with_nan / zero / tiny_pos / negative）。
- **epsilon 边界**：epsilon_sweep 覆盖 0 / -1 / inf / nan / 1e-7（退化与 contract 外域）。
- **空 tensor**：A=0 前导空（aclnn 短路，y/rstd 空）、R=0 空 reduce（y 空，rstd=NaN，已修复并上板复核，见 §1 / CRASH_FIX_REPORT §7）。
- **error_cases**：7 个 host 拒收路径（dtype 非法 / dtype 不一致 / gamma shape 不匹配 / rank 溢出 / R 超 cacheCount 上限）。

error case 实测命中明细：

| orig_idx | case_id | 场景 | expected_err | actual_err | 命中 |
|---|---|---|---:|---:|:--:|
| 87 | large_008 | rtotalbucket3_overflow_postfixA (fp32 ndim2, R=108544) | 561002 | 561002 | ✓ |
| 88 | large_009 | rtotalbucket3_overflow_postfixA (fp32 ndim3, R=108544) | 561002 | 561002 | ✓ |
| 120 | error_cases_001 | dtype_rejected (DOUBLE 未注册) | 161002 | 161002 | ✓ |
| 121 | error_cases_002 | dtype_mismatch (x fp16 / gamma fp32) | 161002 | 161002 | ✓ |
| 122 | error_cases_003 | main_shape_mismatch (gamma.shape != x.shape[n:]) | 561002 | 561002 | ✓ |
| 123 | error_cases_004 | rank_overflow (x.rank=9 > 8) | 561002 | 561002 | ✓ |
| 124 | error_cases_005 | rtotalbucket3_overflow (R=131072 > 16*rChunk) | 561002 | 561002 | ✓ |

## 4. msprof 采集方法

**核心策略：每个 runnable case 独立启动一次 `msprof op`，OPPROF 目录中的所有 launches 都属于同一个 case，消除 launch→case 映射环节。**

具体流程：

1. 对每个 runnable case：profile_harness 自身做 1 warmup + 多次 measure，外层 `msprof op` 捕获全部 launches：
   ```bash
   msprof op --warm-up=0 --launch-count=10 \
     --aic-metrics=PipeUtilization,BasicInfo \
     --output=<per-case-dir> \
     ./build/profile_harness <dtype> <x_shape_csv> <gamma_shape_csv> <eps> <n_launches>
   ```
2. 解析 `OPPROF_*/<bin_subdir>/<idx>/`：
   - `OpBasicInfo.csv` → `Task Duration(us)`、`Block Dim`
   - `PipeUtilization.csv` → `aiv_vec/scalar/mte2/mte3_ratio`、`aiv_time(us)`（按活跃 block 取均值）
3. 丢弃 launch `idx==0`（warmup），其余 launches 取**中位数**。
4. 每 case 跑完即清理临时 prof 目录避免磁盘填满；空 tensor 无 kernel、超时用例跳过并标记。

## 5. 130 case 完整 profiling 表

排序：dtype → scale → elem_count。空 tensor / timeout / error case 标 N/A。

| case_id | group | dtype | x_shape | gamma_shape | elem_count | scale | blk | dur_us | aiv_us | vec% | mte2% | mte3% | scalar% | 主流水 |
|---|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| disputed_main_016 | disputed_main | bfloat16 | 8×0 | 0 | 0 | small | N/A | N/A | N/A | N/A | N/A | N/A | N/A | ∅ empty(无 kernel) |
| disputed_main_003 | disputed_main | bfloat16 | 1×1×1×1×1 | 1 | 1 | small | 1 | 3.82 | 2.81 | 29.0 | 29.9 | 6.1 | 53.5 | SCALAR |
| small_007 | small | bfloat16 | 3072 | 3072 | 3072 | small | 1 | 4.62 | 3.56 | 31.2 | 38.7 | 8.6 | 37.7 | MTE2 |
| small_008 | small | bfloat16 | 8×2048 | 2048 | 16384 | small | 8 | 4.45 | 3.29 | 24.1 | 41.0 | 21.8 | 42.9 | SCALAR |
| disputed_main_008 | disputed_main | bfloat16 | 2×3×4×1024 | 4×1024 | 24576 | small | 6 | 4.64 | 3.70 | 29.2 | 39.1 | 13.9 | 39.7 | SCALAR |
| disputed_main_005 | disputed_main | bfloat16 | 4×8×2048 | 2048 | 65536 | small | 32 | 6.27 | 3.90 | 20.9 | 33.0 | 35.2 | 41.3 | SCALAR |
| disputed_main_012 | disputed_main | bfloat16 | 1×65536 | 65536 | 65536 | small | 1 | 28.81 | 27.60 | 50.1 | 47.4 | 11.0 | 19.0 | VEC |
| disputed_main_020 | disputed_main | bfloat16 | 64×3072 | 3072 | 196608 | small | 56 | 6.39 | 4.32 | 25.4 | 34.3 | 29.4 | 40.6 | SCALAR |
| disputed_main_017 | disputed_main | bfloat16 | 128×2048 | 2048 | 262144 | small | 56 | 6.99 | 5.47 | 26.2 | 42.2 | 29.9 | 41.3 | MTE2 |
| medium_014 | medium | bfloat16 | 4×4×8×8192 | 8192 | 1048576 | medium | 56 | 13.49 | 10.36 | 40.7 | 44.4 | 19.2 | 30.9 | MTE2 |
| medium_036 | medium | bfloat16 | 256×4096 | 4096 | 1048576 | medium | 56 | 12.50 | 10.49 | 41.1 | 40.3 | 19.6 | 32.4 | VEC |
| medium_060 | medium | bfloat16 | 128×8192 | 8192 | 1048576 | medium | 56 | 13.60 | 10.37 | 40.7 | 43.4 | 18.8 | 31.9 | MTE2 |
| medium_026 | medium | bfloat16 | 3×1×43×8192 | 8192 | 1056768 | medium | 56 | 13.65 | 10.55 | 40.3 | 44.4 | 19.0 | 31.0 | MTE2 |
| medium_042 | medium | bfloat16 | 192×5568 | 5568 | 1069056 | medium | 56 | 11.60 | 9.53 | 42.7 | 38.3 | 18.7 | 30.1 | VEC |
| medium_051 | medium | bfloat16 | 193×5568 | 5568 | 1074624 | medium | 56 | 11.51 | 9.64 | 42.4 | 39.0 | 18.5 | 29.9 | VEC |
| medium_039 | medium | bfloat16 | 256×5120 | 5120 | 1310720 | medium | 56 | 13.69 | 11.61 | 44.3 | 38.6 | 17.6 | 29.8 | VEC |
| medium_045 | medium | bfloat16 | 320×4096 | 4096 | 1310720 | medium | 56 | 14.57 | 12.77 | 42.3 | 41.0 | 18.1 | 31.2 | VEC |
| medium_017 | medium | bfloat16 | 4×4×8×11008 | 11008 | 1409024 | medium | 56 | 15.51 | 11.66 | 44.9 | 41.6 | 17.5 | 27.9 | VEC |
| medium_063 | medium | bfloat16 | 128×11008 | 11008 | 1409024 | medium | 56 | 15.56 | 11.79 | 44.4 | 42.9 | 18.5 | 27.3 | VEC |
| medium_029 | medium | bfloat16 | 3×1×43×11008 | 11008 | 1420032 | medium | 56 | 15.25 | 11.68 | 45.1 | 41.1 | 17.1 | 28.4 | VEC |
| medium_023 | medium | bfloat16 | 4×4×4×22272 | 22272 | 1425408 | medium | 56 | 18.83 | 11.68 | 45.5 | 42.5 | 19.2 | 26.8 | VEC |
| medium_054 | medium | bfloat16 | 256×5568 | 5568 | 1425408 | medium | 56 | 14.11 | 12.00 | 45.2 | 38.4 | 17.0 | 28.6 | VEC |
| medium_069 | medium | bfloat16 | 64×22272 | 22272 | 1425408 | medium | 56 | 18.85 | 11.72 | 45.8 | 42.7 | 19.6 | 27.2 | VEC |
| medium_048 | medium | bfloat16 | 320×5120 | 5120 | 1638400 | medium | 56 | 15.76 | 13.94 | 46.2 | 38.7 | 16.7 | 28.4 | VEC |
| medium_020 | medium | bfloat16 | 4×4×8×13568 | 13568 | 1736704 | medium | 56 | 21.42 | 16.56 | 49.8 | 40.5 | 16.9 | 23.2 | VEC |
| medium_066 | medium | bfloat16 | 128×13568 | 13568 | 1736704 | medium | 56 | 21.45 | 16.44 | 50.2 | 40.4 | 17.5 | 23.2 | VEC |
| medium_032 | medium | bfloat16 | 3×1×43×13568 | 13568 | 1750272 | medium | 56 | 21.62 | 16.69 | 49.9 | 40.8 | 17.2 | 23.0 | VEC |
| medium_057 | medium | bfloat16 | 320×5568 | 5568 | 1781760 | medium | 56 | 16.55 | 14.52 | 46.8 | 38.8 | 15.5 | 27.2 | VEC |
| medium_005 | medium | bfloat16 | 1024×4096 | 4096 | 4194304 | medium | 56 | 37.62 | 35.52 | 48.6 | 40.4 | 16.2 | 28.1 | VEC |
| medium_006 | medium | bfloat16 | 2×1024×2048 | 2048 | 4194304 | medium | 56 | 58.08 | 55.51 | 41.5 | 46.3 | 19.1 | 33.4 | MTE2 |
| medium_011 | medium | bfloat16 | 896×11008 | 11008 | 9863168 | medium | 56 | 68.26 | 66.42 | 55.4 | 40.3 | 13.2 | 23.2 | VEC |
| large_001 | large | bfloat16 | 2×4096×2560 | 2560 | 20971520 | large | 56 | 236.09 | 231.00 | 45.6 | 44.4 | 18.7 | 30.6 | VEC |
| large_010 | large | bfloat16 | 16×16×89088 | 89088 | 22806528 | large | 56 | 161.28 | 146.51 | 56.5 | 43.8 | 12.4 | 20.6 | VEC |
| large_017 | large | bfloat16 | 4×4×4×3×3×40960 | 40960 | 23592960 | large | 56 | 169.36 | 157.44 | 55.8 | 43.9 | 12.8 | 21.7 | VEC |
| large_020 | large | bfloat16 | 8×8×9×40960 | 40960 | 23592960 | large | 56 | 169.48 | 156.83 | 56.0 | 43.8 | 12.9 | 21.8 | VEC |
| large_013 | large | bfloat16 | 5120×5120 | 5120 | 26214400 | large | 56 | 192.55 | 189.41 | 54.4 | 38.3 | 15.0 | 23.8 | VEC |
| large_003 | large | bfloat16 | 4×4096×2048 | 2048 | 33554432 | large | 56 | 440.54 | 432.24 | 42.7 | 46.7 | 19.7 | 32.4 | MTE2 |
| large_007 | large | bfloat16 | 2×4096×5120 | 5120 | 41943040 | large | 56 | 307.68 | 303.97 | 54.2 | 38.7 | 14.7 | 23.5 | VEC |
| disputed_main_013 | disputed_main | float16 | 0×2048 | 2048 | 0 | small | N/A | N/A | N/A | N/A | N/A | N/A | N/A | ∅ empty(无 kernel) |
| disputed_main_002 | disputed_main | float16 | 1×1 | 1 | 1 | small | 1 | 3.70 | 2.43 | 24.8 | 34.7 | 7.1 | 53.1 | SCALAR |
| small_004 | small | float16 | 1×2048 | 2048 | 2048 | small | 1 | 4.40 | 3.17 | 22.7 | 41.3 | 9.4 | 42.4 | SCALAR |
| disputed_main_010 | disputed_main | float16 | 2×2×2×2×2×64 | 64 | 2048 | small | 32 | 5.92 | 3.64 | 19.7 | 25.0 | 31.3 | 47.4 | SCALAR |
| small_009 | small | float16 | 63×192 | 192 | 12096 | small | 56 | 5.93 | 3.88 | 17.6 | 29.7 | 34.0 | 45.9 | SCALAR |
| small_006 | small | float16 | 64×1536 | 1536 | 98304 | small | 56 | 6.14 | 4.17 | 19.7 | 32.8 | 31.0 | 42.7 | SCALAR |
| small_005 | small | float16 | 32×4096 | 4096 | 131072 | small | 32 | 6.19 | 4.06 | 27.4 | 33.3 | 31.1 | 39.7 | SCALAR |
| disputed_main_006 | disputed_main | float16 | 2×4×16×2048 | 16×2048 | 262144 | small | 8 | 15.53 | 14.53 | 48.0 | 45.3 | 12.8 | 21.5 | VEC |
| disputed_main_018 | disputed_main | float16 | 128×2048 | 2048 | 262144 | small | 56 | 7.03 | 5.45 | 26.3 | 41.6 | 29.7 | 41.9 | SCALAR |
| medium_001 | medium | float16 | 512×2048 | 2048 | 1048576 | medium | 56 | 17.64 | 15.61 | 36.9 | 46.0 | 19.2 | 35.4 | MTE2 |
| medium_013 | medium | float16 | 8×16×8192 | 8192 | 1048576 | medium | 56 | 13.55 | 10.38 | 40.6 | 44.1 | 19.4 | 31.1 | MTE2 |
| medium_035 | medium | float16 | 4×4×16×4096 | 4096 | 1048576 | medium | 56 | 12.40 | 10.55 | 40.9 | 41.0 | 19.2 | 31.8 | MTE2 |
| medium_059 | medium | float16 | 4×4×8×8192 | 8192 | 1048576 | medium | 56 | 13.69 | 10.40 | 40.5 | 44.0 | 19.7 | 31.1 | MTE2 |
| medium_025 | medium | float16 | 3×43×8192 | 8192 | 1056768 | medium | 56 | 13.63 | 10.53 | 40.3 | 44.7 | 18.8 | 30.7 | MTE2 |
| medium_041 | medium | float16 | 6×4×8×5568 | 5568 | 1069056 | medium | 56 | 11.47 | 9.55 | 42.5 | 38.7 | 18.6 | 30.2 | VEC |
| medium_050 | medium | float16 | 1×1×193×5568 | 5568 | 1074624 | medium | 56 | 11.51 | 9.62 | 42.4 | 39.7 | 18.4 | 29.1 | VEC |
| medium_038 | medium | float16 | 4×4×16×5120 | 5120 | 1310720 | medium | 56 | 13.76 | 11.61 | 44.3 | 38.9 | 18.1 | 29.3 | VEC |
| medium_044 | medium | float16 | 5×4×16×4096 | 4096 | 1310720 | medium | 56 | 14.47 | 12.65 | 42.7 | 40.4 | 18.6 | 31.3 | VEC |
| medium_016 | medium | float16 | 8×16×11008 | 11008 | 1409024 | medium | 56 | 15.45 | 11.74 | 44.5 | 42.8 | 17.4 | 26.8 | VEC |
| medium_062 | medium | float16 | 4×4×8×11008 | 11008 | 1409024 | medium | 56 | 15.35 | 11.60 | 45.1 | 41.2 | 17.9 | 28.2 | VEC |
| medium_028 | medium | float16 | 3×43×11008 | 11008 | 1420032 | medium | 56 | 15.42 | 11.70 | 45.0 | 41.1 | 17.7 | 28.2 | VEC |
| medium_022 | medium | float16 | 8×8×22272 | 22272 | 1425408 | medium | 56 | 18.72 | 11.66 | 45.5 | 42.5 | 19.8 | 26.9 | VEC |
| medium_053 | medium | float16 | 4×4×16×5568 | 5568 | 1425408 | medium | 56 | 14.22 | 12.01 | 45.2 | 38.8 | 16.8 | 28.4 | VEC |
| medium_068 | medium | float16 | 4×4×4×22272 | 22272 | 1425408 | medium | 56 | 18.98 | 11.73 | 45.0 | 43.0 | 20.0 | 26.8 | VEC |
| medium_047 | medium | float16 | 5×4×16×5120 | 5120 | 1638400 | medium | 56 | 15.86 | 14.03 | 45.9 | 40.2 | 16.7 | 27.3 | VEC |
| medium_019 | medium | float16 | 8×16×13568 | 13568 | 1736704 | medium | 56 | 21.64 | 16.53 | 50.0 | 40.8 | 16.8 | 23.0 | VEC |
| medium_065 | medium | float16 | 4×4×8×13568 | 13568 | 1736704 | medium | 56 | 21.57 | 16.49 | 50.1 | 40.8 | 17.2 | 23.1 | VEC |
| medium_031 | medium | float16 | 3×43×13568 | 13568 | 1750272 | medium | 56 | 21.68 | 16.66 | 50.0 | 40.4 | 16.8 | 23.1 | VEC |
| medium_056 | medium | float16 | 5×4×16×5568 | 5568 | 1781760 | medium | 56 | 16.59 | 14.48 | 46.9 | 39.5 | 15.3 | 26.5 | VEC |
| medium_003 | medium | float16 | 768×3072 | 3072 | 2359296 | medium | 56 | 27.06 | 25.05 | 44.4 | 42.4 | 16.8 | 30.8 | VEC |
| medium_008 | medium | float16 | 1024×11008 | 11008 | 11272192 | medium | 56 | 79.63 | 75.49 | 55.7 | 40.1 | 13.3 | 23.1 | VEC |
| large_014 | large | float16 | 8×8×8×40960 | 40960 | 20971520 | large | 56 | 154.88 | 140.27 | 55.7 | 44.1 | 12.8 | 21.8 | VEC |
| large_016 | large | float16 | 5×4×4×8×34816 | 34816 | 22282240 | large | 56 | 168.97 | 159.61 | 58.4 | 41.1 | 12.3 | 18.3 | VEC |
| large_002 | large | float16 | 2048×11008 | 11008 | 22544384 | large | 56 | 152.62 | 148.57 | 56.6 | 40.1 | 13.5 | 22.6 | VEC |
| large_019 | large | float16 | 16×32×44544 | 44544 | 22806528 | large | 56 | 161.00 | 145.66 | 57.1 | 42.8 | 12.5 | 21.0 | VEC |
| large_011 | large | float16 | 4096×8192 | 8192 | 33554432 | large | 56 | 263.84 | 257.40 | 52.7 | 43.5 | 15.1 | 25.7 | VEC |
| large_005 | large | float16 | 8192×5120 | 5120 | 41943040 | large | 56 | 308.45 | 303.96 | 54.2 | 38.8 | 14.7 | 23.4 | VEC |
| large_006 | large | float16 | 4096×11008 | 11008 | 45088768 | large | 56 | 304.68 | 297.46 | 56.6 | 40.6 | 13.4 | 22.3 | VEC |
| disputed_main_014 | disputed_main | float32 | 0×4×1024 | 1024 | 0 | small | N/A | N/A | N/A | N/A | N/A | N/A | N/A | ∅ empty(无 kernel) |
| disputed_main_015 | disputed_main | float32 | 4×0 | 0 | 0 | small | N/A | N/A | N/A | N/A | N/A | N/A | N/A | ∅ empty(无 kernel) |
| disputed_main_001 | disputed_main | float32 | 1 | 1 | 1 | small | 1 | 3.24 | 2.17 | 17.0 | 38.7 | 7.9 | 58.0 | SCALAR |
| disputed_main_004 | disputed_main | float32 | 1×1×1×1 | 1×1 | 1 | small | 1 | 3.57 | 2.16 | 17.1 | 38.8 | 8.0 | 58.0 | SCALAR |
| small_001 | small | float32 | 768 | 768 | 768 | small | 1 | 4.03 | 2.76 | 14.9 | 45.8 | 11.2 | 47.0 | SCALAR |
| small_010 | small | float32 | 63×100 | 100 | 6300 | small | 56 | 6.21 | 4.07 | 10.7 | 31.6 | 35.7 | 43.2 | SCALAR |
| disputed_main_009 | disputed_main | float32 | 2×2×2×2×2×2×2×64 | 64 | 8192 | small | 56 | 7.11 | 5.02 | 14.3 | 32.0 | 39.2 | 45.2 | SCALAR |
| small_002 | small | float32 | 8×2048 | 2048 | 16384 | small | 8 | 4.32 | 3.18 | 18.2 | 45.0 | 18.8 | 44.1 | MTE2 |
| small_003 | small | float32 | 32×4096 | 4096 | 131072 | small | 32 | 6.09 | 4.04 | 20.8 | 38.8 | 33.7 | 38.5 | MTE2 |
| disputed_main_007 | disputed_main | float32 | 8×32×512 | 512 | 131072 | small | 56 | 9.08 | 7.44 | 22.5 | 50.9 | 25.8 | 43.4 | MTE2 |
| disputed_main_011 | disputed_main | float32 | 64×4096 | 4096 | 262144 | small | 56 | 6.64 | 4.41 | 21.2 | 44.5 | 29.1 | 36.6 | MTE2 |
| disputed_main_019 | disputed_main | float32 | 256×1024 | 1024 | 262144 | small | 56 | 9.68 | 8.04 | 25.2 | 51.1 | 25.3 | 39.4 | MTE2 |
| medium_012 | medium | float32 | 128×8192 | 8192 | 1048576 | medium | 56 | 14.27 | 10.78 | 33.9 | 51.5 | 19.5 | 29.2 | MTE2 |
| medium_034 | medium | float32 | 16×16×4096 | 4096 | 1048576 | medium | 56 | 12.93 | 11.23 | 33.6 | 48.8 | 18.3 | 29.3 | MTE2 |
| medium_058 | medium | float32 | 8×16×8192 | 8192 | 1048576 | medium | 56 | 13.98 | 10.76 | 34.0 | 52.2 | 18.3 | 29.0 | MTE2 |
| epsilon_sweep_001 | epsilon_sweep | float32 | 1024×1024 | 1024 | 1048576 | medium | 56 | 27.20 | 25.41 | 31.9 | 52.6 | 21.4 | 37.0 | MTE2 |
| epsilon_sweep_002 | epsilon_sweep | float32 | 1024×1024 | 1024 | 1048576 | medium | 56 | 27.24 | 25.44 | 31.8 | 52.4 | 21.5 | 37.1 | MTE2 |
| epsilon_sweep_003 | epsilon_sweep | float32 | 1024×1024 | 1024 | 1048576 | medium | 56 | 27.25 | 25.46 | 31.8 | 52.5 | 21.4 | 37.0 | MTE2 |
| epsilon_sweep_004 | epsilon_sweep | float32 | 1024×1024 | 1024 | 1048576 | medium | 56 | 27.20 | 25.34 | 32.0 | 52.3 | 21.5 | 37.2 | MTE2 |
| epsilon_sweep_005 | epsilon_sweep | float32 | 1024×1024 | 1024 | 1048576 | medium | 56 | 27.29 | 25.38 | 31.9 | 52.4 | 21.5 | 37.1 | MTE2 |
| medium_024 | medium | float32 | 129×8192 | 8192 | 1056768 | medium | 56 | 14.14 | 10.91 | 33.8 | 52.5 | 18.4 | 28.5 | MTE2 |
| medium_070 | medium | float32 | 3×43×8192 | 8192 | 1056768 | medium | 56 | 14.14 | 10.98 | 33.6 | 51.8 | 18.8 | 29.1 | MTE2 |
| medium_040 | medium | float32 | 12×16×6784 | 6784 | 1302528 | medium | 56 | 16.61 | 13.88 | 35.5 | 52.7 | 19.8 | 29.4 | MTE2 |
| medium_049 | medium | float32 | 1×193×6784 | 6784 | 1309312 | medium | 56 | 16.74 | 13.99 | 35.3 | 52.4 | 19.4 | 29.7 | MTE2 |
| medium_018 | medium | float32 | 64×20480 | 20480 | 1310720 | medium | 56 | 18.82 | 11.80 | 35.2 | 53.2 | 20.3 | 25.9 | MTE2 |
| medium_037 | medium | float32 | 16×16×5120 | 5120 | 1310720 | medium | 56 | 14.18 | 11.97 | 36.9 | 46.1 | 17.3 | 27.8 | MTE2 |
| medium_043 | medium | float32 | 16×20×4096 | 4096 | 1310720 | medium | 56 | 14.83 | 13.04 | 36.2 | 47.7 | 17.4 | 29.0 | MTE2 |
| medium_064 | medium | float32 | 8×8×20480 | 20480 | 1310720 | medium | 56 | 19.00 | 11.88 | 35.0 | 54.5 | 20.7 | 24.8 | MTE2 |
| medium_030 | medium | float32 | 65×20480 | 20480 | 1331200 | medium | 56 | 19.06 | 12.11 | 34.8 | 53.8 | 19.5 | 25.7 | MTE2 |
| medium_046 | medium | float32 | 16×20×5120 | 5120 | 1638400 | medium | 56 | 16.52 | 14.51 | 38.1 | 47.3 | 16.2 | 25.9 | MTE2 |
| medium_015 | medium | float32 | 128×13568 | 13568 | 1736704 | medium | 56 | 22.17 | 17.06 | 43.7 | 48.0 | 16.5 | 21.6 | MTE2 |
| medium_021 | medium | float32 | 64×27136 | 27136 | 1736704 | medium | 56 | 23.88 | 14.80 | 38.1 | 54.0 | 18.1 | 22.0 | MTE2 |
| medium_052 | medium | float32 | 16×16×6784 | 6784 | 1736704 | medium | 56 | 20.31 | 17.71 | 37.1 | 53.2 | 17.9 | 28.6 | MTE2 |
| medium_061 | medium | float32 | 8×16×13568 | 13568 | 1736704 | medium | 56 | 22.18 | 17.01 | 43.8 | 47.9 | 16.6 | 21.5 | MTE2 |
| medium_067 | medium | float32 | 8×8×27136 | 27136 | 1736704 | medium | 56 | 23.70 | 14.79 | 38.1 | 53.3 | 18.0 | 22.3 | MTE2 |
| medium_027 | medium | float32 | 129×13568 | 13568 | 1750272 | medium | 56 | 22.35 | 17.23 | 43.5 | 48.0 | 16.7 | 21.5 | MTE2 |
| medium_033 | medium | float32 | 65×27136 | 27136 | 1763840 | medium | 56 | 23.92 | 15.08 | 37.9 | 53.4 | 18.2 | 22.5 | MTE2 |
| medium_002 | medium | float32 | 512×4096 | 4096 | 2097152 | medium | 56 | 22.05 | 19.57 | 38.7 | 47.5 | 16.5 | 27.8 | MTE2 |
| medium_055 | medium | float32 | 16×20×6784 | 6784 | 2170880 | medium | 56 | 23.83 | 21.62 | 38.0 | 53.4 | 17.4 | 27.9 | MTE2 |
| medium_004 | medium | float32 | 1024×3072 | 3072 | 3145728 | medium | 56 | 35.33 | 33.07 | 39.5 | 48.5 | 17.9 | 28.8 | MTE2 |
| medium_007 | medium | float32 | 2048×2048 | 2048 | 4194304 | medium | 56 | 57.90 | 55.60 | 37.7 | 50.4 | 20.0 | 32.2 | MTE2 |
| medium_010 | medium | float32 | 1024×13568 | 13568 | 13893632 | medium | 56 | 124.52 | 118.12 | 50.7 | 47.4 | 13.2 | 17.8 | VEC |
| medium_009 | medium | float32 | 2048×8192 | 8192 | 16777216 | medium | 56 | 141.17 | 136.45 | 43.2 | 53.2 | 15.5 | 24.0 | MTE2 |
| large_015 | large | float32 | 4×4×4×8×40960 | 40960 | 20971520 | large | 56 | 168.19 | 153.50 | 43.5 | 56.8 | 13.3 | 18.5 | MTE2 |
| large_018 | large | float32 | 16×28×54272 | 54272 | 24313856 | large | 56 | 185.80 | 180.18 | 43.8 | 56.9 | 12.5 | 17.0 | MTE2 |
| large_012 | large | float32 | 3200×8192 | 8192 | 26214400 | large | 56 | 220.66 | 214.38 | 42.9 | 53.8 | 15.4 | 23.6 | MTE2 |
| large_004 | large | float32 | 4096×8192 | 8192 | 33554432 | large | 56 | 284.55 | 278.42 | 42.3 | 54.6 | 15.1 | 23.1 | MTE2 |
| error_cases_001 | error_cases | double | 256 | 256 |  | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — error: dtype_rejected (DOUBLE 未注册) |
| error_cases_002 | error_cases | float16 | 128×2048 | 2048 |  | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — error: dtype_mismatch (x fp16 / gamma fp32) |
| error_cases_003 | error_cases | float32 | 128×2048 | 1024 |  | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — error: main_shape_mismatch (gamma.shape != x.shape[n:]) |
| error_cases_004 | error_cases | float32 | 2×2×2×2×2×2×2×2×2 | 2 |  | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — error: rank_overflow (x.rank=9 > 8) |
| error_cases_005 | error_cases | float32 | 4×131072 | 131072 |  | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — error: rtotalbucket3_overflow (R=131072 > 16*rChunk) |
| large_008 | large | float32 | 256×108544 | 108544 | 27787264 | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — error: rtotalbucket3_overflow_postfixA (fp32 ndim2, R=108544) |
| large_009 | large | float32 | 16×16×108544 | 108544 | 27787264 | - | N/A | N/A | N/A | N/A | N/A | N/A | N/A | — error: rtotalbucket3_overflow_postfixA (fp32 ndim3, R=108544) |

## 6. block_dim 分布（按 scale）

| scale | n | blk 分布 (Counter) | dur_us 范围 |
|---|---:|---|---|
| small | 26 | blk=1: 8, blk=6: 1, blk=8: 3, blk=32: 4, blk=56: 10 | 3.24 – 28.81 us |
| medium | 75 | blk=56: 75 | 11.47 – 141.17 us |
| large | 18 | blk=56: 18 | 152.62 – 440.54 us |

## 7. 主流水分布

| scale | MTE2 | VEC | MTE3 | SCALAR |
|---|---:|---:|---:|---:|
| small | 7 | 2 | 0 | 17 |
| medium | 39 | 36 | 0 | 0 |
| large | 5 | 13 | 0 | 0 |
| **TOTAL** | 51 | 51 | 0 | 17 |

## 8. Bound 类型判定

依据各 pipeline ratio：

- mte2_ratio > 80% → **MTE2 BOUND**
- mte2_ratio 70–80% 且为最大 → **MTE2 BOUND (weak)**
- vec_ratio 最大 → **VEC bound**
- 其他 → mixed / no clear bound

| Bound | 全量 | small | medium | large |
|---|---:|---:|---:|---:|
| mixed / no clear bound | 68 | 24 | 39 | 5 |
| VEC bound | 51 | 2 | 36 | 13 |

