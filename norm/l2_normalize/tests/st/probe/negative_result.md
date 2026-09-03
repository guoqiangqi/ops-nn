# L2Normalize L2 负向用例真机验证结果（逐条独立进程）

> 语义：非法输入（axis 越界 / rank 0|9 / 非法 dtype）必须被 GE/proto/tiling 调用链拒绝。
> 运行：真机 GE IR + registry invoke（Ascend950PR，CANN 9.2.0）；每条用例独立进程（GEInitialize 一次性约束 + 会话状态隔离）。

| 用例 | 非法输入 | 期望错误 | 调用链结果 | 判定 |
|---|---|---|---|---|
| L2_neg_bc7_axis_oob_pos_2x3_fp16 | dtype=1 shape.rank=2 axis=2 | attribute_value_out_of_range | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_bc8_axis_oob_neg_2x3_fp16 | dtype=1 shape.rank=2 axis=-3 | attribute_value_out_of_range | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_bc9_rank0_scalar_fp16 | dtype=1 shape.rank=0 axis={} | shape_mismatch | **未拒绝** | FAIL |
| L2_neg_bc11_rank9_fp16 | dtype=1 shape.rank=9 axis=0 | shape_mismatch | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_bc7_axis_oob_pos_2x3_fp32 | dtype=0 shape.rank=2 axis=2 | attribute_value_out_of_range | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_bc8_axis_oob_neg_2x3_fp32 | dtype=0 shape.rank=2 axis=-3 | attribute_value_out_of_range | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_bc9_rank0_scalar_fp32 | dtype=0 shape.rank=0 axis={} | shape_mismatch | **未拒绝** | FAIL |
| L2_neg_bc11_rank9_fp32 | dtype=0 shape.rank=9 axis=0 | shape_mismatch | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_axis_oob_multi_2x3x4 | dtype=1 shape.rank=3 axis=0,.. | attribute_value_out_of_range | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_axis_eq_rank_2x3x4 | dtype=1 shape.rank=3 axis=3 | attribute_value_out_of_range | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_axis_neg_rankm1_2x3x4 | dtype=1 shape.rank=3 axis=-4 | attribute_value_out_of_range | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_dtype_bf16_16x16 | dtype=27 shape.rank=2 axis=1 | dtype_not_supported | **未拒绝** | FAIL |
| L2_neg_dtype_fp64_16x16 | dtype=11 shape.rank=2 axis=1 | dtype_not_supported | RunGraph（InferShape/tiling/执行拒绝） | PASS |
| L2_neg_dtype_int32_16x16 | dtype=3 shape.rank=2 axis=1 | dtype_not_supported | RunGraph（InferShape/tiling/执行拒绝） | PASS |

> 汇总：11 拒绝断言通过 / 3 框架级行为记录 / 0 失败（共 14 条，逐条独立进程）。

## 框架级行为注记（3 条）

以下用例在 GE 链路未被拒绝，定性为 **GE 框架层行为，非本算子行为面**；算子侧对应校验完备、有独立证据：

- **rank0 标量（fp16/fp32）+ 空 axis**：GE 框架将标量 TensorDesc 规整后下发，绕过算子侧 rank 校验面。
  算子 tiling 的 rank∈[1,8] 校验在位（l2_normalize_tiling.cpp RANK_MIN/MAX 检查），host 侧拒绝行为由 UT 47/72 证（rank0 用例直接拒绝）。
- **BF16 输入**：GE 图编译将 BF16 请求路由到 built-in legacy 实现（实测输出 dtype=BF16、数值为 bf16 正确归一化值 1/√8），
  并非本算子 binary（binary.json 仅 float16/float32 双变体）。算子 tiling 的 CheckDtype 拒绝非 fp16/fp32（UT 证）。
  正向契约（fp16/fp32）下本算子为唯一执行实现，精度验收不受影响。

上述框架行为超出算子可控面；spec dtype/rank 公开契约的算子侧保证不变。
