# L2Normalize 设备行为探测结果（pending_device_probe 战役）

> 治理：仅记录设备行为，不生成 golden 断言（spec automatic_golden_generation: forbidden）。
> 运行：真机 GE IR + registry invoke（Ascend950PR，CANN 9.2.0，Sep  3 2026）。

| 探测项 | stimulus | 调用结果 | 输出分类（nan/+inf/-inf/finite/zero） | finite 范围 | 结论 |
|---|---|---|---|---|---|
| probe_empty_tensor_0x4 | x.shape=[0,4], axis=[1]（空 Tensor） | 成功 | 0/0/0/0/0 | - | 已记录（供 REQUIREMENTS 回写） |
| probe_input_nan_4x64 | x 全 NaN, eps=1e-4 | 成功 | 256/0/0/0/0 | - | 已记录（供 REQUIREMENTS 回写） |
| probe_input_nan_mixed_4x64 | x 混合 NaN(1/4)+有限值 | 成功 | 256/0/0/0/0 | - | 已记录（供 REQUIREMENTS 回写） |
| probe_input_pos_inf_4x64 | x 全 +Inf | 成功 | 256/0/0/0/0 | - | 已记录（供 REQUIREMENTS 回写） |
| probe_input_neg_inf_4x64 | x 全 -Inf | 成功 | 256/0/0/0/0 | - | 已记录（供 REQUIREMENTS 回写） |
| probe_eps_nan_4x64 | eps=NaN, x 有限 | 成功 | 256/0/0/0/0 | - | 已记录（供 REQUIREMENTS 回写） |
| probe_eps_pos_inf_4x64 | eps=+Inf, x 有限 | 成功 | 0/0/0/256/256 | [-0, -0] | 已记录（供 REQUIREMENTS 回写） |
| probe_eps_neg_inf_4x64 | eps=-Inf, x 有限 | 成功 | 0/0/0/256/23 | [-0.200967, 0.200967] | 已记录（供 REQUIREMENTS 回写） |
| probe_zero_denominator_4x64 | x 全零, eps=0（零分母） | 成功 | 256/0/0/0/0 | - | 已记录（供 REQUIREMENTS 回写） |

> 完成门禁（spec completion_gate）：上述实测结论写回 REQUIREMENTS 并复审 spec 后，方可增加设备结果断言。
