# SituGlu torch_npu.profiler 性能对比

- 生成时间: 2026-07-29T17:18:18
- 用例文件: `/opt/gjw/ops-nn/torch_extension/tests/net_perf/situ_glu_single_case.jsonl`
- Trace: `/opt/gjw/ops-nn/torch_extension/tests/net_perf/profiler_trace/situ_glu_torch_npu`（`custom/case_XXX` 与 `baseline/case_XXX` 各对应一次 `with profile`；目录内为以 **`_ascend_pt` 为后缀** 的导出文件夹）
- 指标: `ASCEND_PROFILER_OUTPUT/op_statistic.csv` 各算子 **Total Time(us)** 求和 ÷ **5**（divisor_mode=`active_steps`）
- **固定 schedule**：warmup=5、active=5（技能 torch-ops-profiler）
- 自定义算子路径: `torch.ops.cann_ops_nn.situ_glu` / `situ_glu_grad`
- 标杆路径: **无标杆等价接口，标杆为小算子拼接**（`situ_glu_cpu` / `situ_glu_grad_cpu` 以 NPU 张量运行：`torch.tanh`+`torch.sigmoid`+`torch.cat`+`split`+逐元素乘）
- 网络参数: dim=-1, beta=4.0, linear_beta=25.0, activate_left=True

所有用例在同一张表中展示，**加速比 = 标杆 / 自定义算子**（>1 表示自定义算子更快）。

## 性能对比 - 正向 (situ_glu)

| Case | Shape | DType | 自定义算子(us) | 标杆(us) | 加速比 |
| ---- | ----- | ----- | ------------- | -------- | -------------- |
| 0 | [112048, 6144] | bfloat16 | 12746.051 | 58457.404 | 4.586 |

小节汇总: 用例 1，平均加速比 4.586，自定义算子更优 1，标杆更优 0。

## 性能对比 - 反向 (situ_glu_grad)

| Case | Shape | DType | 自定义算子(us) | 标杆(us) | 加速比 |
| ---- | ----- | ----- | ------------- | -------- | -------------- |
| 0 | [112048, 6144] | bfloat16 | 15069.461 | 137549.596 | 9.128 |

小节汇总: 用例 1，平均加速比 9.128，自定义算子更优 1，标杆更优 0。

## 全量汇总

| 指标 | 值 |
| ---- | -- |
| 用例数 | 2 |
| 平均 加速比（>1 表示自定义算子更快） | 6.857 |
| 自定义算子更优（比值>1） | 2 |
| 标杆更优（比值<1） | 0 |

### 按数据类型汇总

| DType | 用例数 | 平均 加速比 | 自定义算子更优 | 标杆更优 |
| ----- | ------ | ------------------- | ------------- | -------- |
| bfloat16 | 2 | 6.857 | 2 | 0 |

## 简短分析

- 自定义算子在全部 2 组用例中更优 2 个、标杆更优 0 个，整体平均加速比 6.857。
- 反向加速比更高（反向 9.128 vs 正向 4.586）：反向标杆需串行更多基础算子，融合算子消除的 launch 与中间访存开销更大。
- 按 dtype，bfloat16（6.857）加速比最高、bfloat16（6.857）最低：低精度下融合算子减少的 HBM 访问量折算收益更高，float32 因元素体积大、搬运占比高而加速比相对较低。
- 单用例最高加速比 9.128（backward [112048, 6144] bfloat16），最低 4.586（forward [112048, 6144] bfloat16）：大 shape 下融合算子的访存与 launch 优势更显著，小 shape 因 launch 开销占比高、相对优势被稀释。
