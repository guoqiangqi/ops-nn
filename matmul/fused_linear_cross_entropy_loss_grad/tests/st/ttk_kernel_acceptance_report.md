# fused_linear_cross_entropy_loss_grad V=19392 大 shape 验收结果汇总

## 1. 测试范围

| 维度 | 值 | 数量 |
|------|-----|:---:|
| BT | 8192, 12288, 16384, 24576, 32768, 49152, 65536 | 7 |
| H | 4096, 5120 | 2 |
| V | 19392 | 1 |
| dtype | bfloat16 / float16 | 2 |
| target_mask | bool / uint8 | 2 |
| masked_target | int32 / int64 | 2 |
| 分支 | 高性能(hp) / 省显存(mem) | 2 |
| **总计** | 7 × 2 × 1 × 2 × 2 × 2 × 2 | **224** |

## 2. 精度验证结果

### 2.1 总览

| 分支 | 用例数 | Output 0 (input_grad) | Output 1 (weight_grad) | 双输出 PASS |
|------|:---:|:---:|:---:|:---:|
| **hp (高性能)** | 112 | **94 PASS (83%)** | 8 PASS (7%) | 0 |
| **mem (省显存)** | 112 | 13 PASS (11%) | 49 PASS (43%) | 0 |
| **合计** | **224** | **107 PASS (47%)** | **57 PASS (25%)** | **0** |

### 2.2 失败模式分析

| 分支/输出 | FAIL 数 | NaN | 精度误差 | 根因 |
|-----------|:---:|:---:|:---:|------|
| hp / Output 1 | 102 | **100** | 2 | weight_grad matmul tiling 对 V=19392 支持有缺陷，大量 NaN |
| mem / Output 0 | 97 | 53 | 44 | mem_friendly.h 未应用 DataCopyPad→SetValue 修复 |
| mem / Output 1 | 61 | 15 | 46 | 同上 + weight_grad tiling 问题 |

### 2.3 hp 分支按 dtype 组合

| dtype 组合 | Output 0 PASS | Output 1 PASS |
|------------|:---:|:---:|
| bf16_bool_i32 | 12/14 | 0/14 |
| bf16_bool_i64 | 12/14 | 0/14 |
| bf16_u8_i32 | 12/14 | 0/14 |
| bf16_u8_i64 | 11/14 | 0/14 |
| fp16_bool_i32 | 12/14 | 2/14 |
| fp16_bool_i64 | 12/14 | 2/14 |
| fp16_u8_i32 | 11/14 | 2/14 |
| fp16_u8_i64 | 12/14 | 2/14 |

> Output 0 (input_grad) 精度与 dtype 无关，均 ~86% PASS。Output 1 (weight_grad) 仅 fp16 有少量通过。

## 3. NPU 性能数据

### 3.1 hp 分支 (高性能)

| BT | H=4096 (us) | H=5120 (us) | H5120/H4096 |
|------|:---:|:---:|:---:|
| 8,192 | 12,815 | 15,853 | 1.24× |
| 12,288 | 19,239 | 23,816 | 1.24× |
| 16,384 | 25,757 | 30,761 | 1.19× |
| 24,576 | 38,631 | 47,669 | 1.23× |
| 32,768 | 51,377 | 63,523 | 1.24× |
| 49,152 | 77,339 | 95,222 | 1.23× |
| 65,536 | 103,339 | 127,104 | 1.23× |

### 3.2 mem 分支 (省显存)

| BT | H=4096 (us) | H=5120 (us) | H5120/H4096 |
|------|:---:|:---:|:---:|
| 8,192 | 74,823 | 90,819 | 1.21× |
| 12,288 | 112,943 | 137,163 | 1.21× |
| 16,384 | 153,297 | 184,353 | 1.20× |
| 24,576 | 240,829 | 285,257 | 1.18× |
| 32,768 | 345,091 | 397,238 | 1.15× |
| 49,152 | 599,729 | 669,028 | 1.12× |
| 65,536 | 920,553 | 1,005,827 | 1.09× |

### 3.3 hp vs mem 性能对比

| BT | hp H=4096 (us) | mem H=4096 (us) | mem/hp |
|------|:---:|:---:|:---:|
| 8,192 | 12,815 | 74,823 | 5.8× |
| 16,384 | 25,757 | 153,297 | 6.0× |
| 32,768 | 51,377 | 345,091 | 6.7× |
| 65,536 | 103,339 | 920,553 | 8.9× |

> mem 分支比 hp 慢 6-9×，且随 BT 增大差距扩大（省显存分支需额外计算 mm0: input@weight^T）。

## 4. 修复状态

| 修复项 | 文件 | 状态 | 效果 |
|--------|------|:---:|------|
| ProcessUpdate DataCopyPad→SetValue | high_perf.h | ✅ 已修复 | hp Output 0 从全 NaN → 83% PASS |
| 同上修复同步到 mem | mem_friendly.h | ❌ 未修复 | mem Output 0 仍有 53 个 NaN |
| weight_grad tiling bug | tiling.cpp | ❌ 未修复 | hp Output 1 有 100 个 NaN |
| .run 包重新编译 | build_out | ❌ 未编译 | 源码直接更新到安装目录 |

## 5. 测试环境

| 项目 | 值 |
|------|-----|
| NPU | Ascend950PR_9589 (DAV_3510) |
| CANN | 9.2.0 (cann_20260812) |
| 比对方法 | stat_rel_err (NPU vs CPU golden) |
| 测试时长 | ~6.25 小时 (22,487s) |
| 测试日期 | 2026-08-18 |

## 6. 结果文件

| 文件 | 路径 |
|------|------|
| 用例 CSV (224 条) | `tests/st/ttk_kernel_acceptance.csv` |
| 结果 CSV | `tests/st/ttk_kernel_acceptance_result.csv` |
| 单用例比对日志 | `log/kernel/fused_linear_cross_entropy_loss_grad/ttk-compare-flce_grad_*.log` |
| 本报告 | `tests/st/ttk_kernel_acceptance_report.md` |

## 7. 后续建议

1. **修复 weight_grad tiling bug** — hp 分支 100/102 个失败为 NaN，集中在 V=19392 的 weight_grad (V×H) matmul tiling 边界
2. **将 high_perf.h 修复同步到 mem_friendly.h** — mem 分支 53 个 NaN 由相同 DataCopyPad 踩踏问题导致
3. **重新编译 .run 包** — 当前修复仅直接更新安装目录源码，需正式编译安装
4. **GPU 性能对比** — SSH 隧道无法传输 V=19392 大 shape 数据（~1GB+），需优化传输机制
