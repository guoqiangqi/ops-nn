# probe_geir_dyn Part 2 —— 动态 vs 静态推导一致性矩阵

执行方式：8 场景 x {const(静态 desc), dynamic(desc 全 -1 + ge.compile_dynamic_mode=1)}，
每场景每模式独立进程（GEInitialize 单次约束），Ascend950PR NPU 0 真机。

| # | 场景 | x.shape | axes | keepdim | 期望 y.shape | static | dynamic | dtype(static/dynamic) | shape(static/dynamic) | 精度 | 动静字节一致 |
|---|------|---------|------|---------|--------------|--------|---------|----------------------|----------------------|------|--------------|
| s0 | axes_empty_keep0_2d | [2,3] | [] | false | [] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [] / [] | matched=1/1 / matched=1/1 | ✅ bitwise |
| s1 | axes_empty_keep1_2d | [2,3] | [] | true | [1,1] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [1,1] / [1,1] | matched=1/1 / matched=1/1 | ✅ bitwise |
| s2 | axes_neg1_keep0_2d | [2,3] | [-1] | false | [2] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [2] / [2] | matched=2/2 / matched=2/2 | ✅ bitwise |
| s3 | axes_neg1_keep1_2d | [2,3] | [-1] | true | [2,1] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [2,1] / [2,1] | matched=2/2 / matched=2/2 | ✅ bitwise |
| s4 | axes_pos1_keep0_2d | [2,3] | [1] | false | [2] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [2] / [2] | matched=2/2 / matched=2/2 | ✅ bitwise |
| s5 | axes_pos1_keep1_2d | [2,3] | [1] | true | [2,1] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [2,1] / [2,1] | matched=2/2 / matched=2/2 | ✅ bitwise |
| s6 | axes0_keep1_3d | [2,3,4] | [0] | true | [1,3,4] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [1,3,4] / [1,3,4] | matched=12/12 / matched=12/12 | ✅ bitwise |
| s7 | axes_empty_keep0_3d | [2,3,4] | [] | false | [] | PASS | PASS | DT_FLOAT16 / DT_FLOAT16 | [] / [] | matched=1/1 / matched=1/1 | ✅ bitwise |

**矩阵结论**: ✅ 全部场景动态图推导与静态一致（InferShape/InferDataType 看护通过）

PASS 判定（每场景每模式 6 项）: GEInitialize / AddGraph / RunGraph / 输出数量 / dtype(DT_FLOAT16) / shape(期望)，
另加 FP16 atol=rtol=1e-3 精度比对；动静字节一致为加分看护项（确定性归约，同输入应逐位一致）。
