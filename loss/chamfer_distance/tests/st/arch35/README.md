# ChamferDistance A5 regression cases

`ttk_kernel_chamfer_distance_audit.csv` exercises legacy output writeback across a full query tile and its tail on Ascend 950PR. Two short BatchLane cases use non-finite FP32 coordinates and nonempty BFLOAT16 inputs with positive zero, negative zero, the least positive subnormal, and positive infinity. The Golden initializer uses the exact case names to materialize these inputs.

Use the local CPU Golden for the three audit cases. The `close` comparison accepts matching NaN positions for distance outputs and checks INT32 indices exactly.

```bash
python3 -m ttk kernel -i "${ST_DIR}/ttk_kernel_chamfer_distance_audit.csv" \
  --plugin "${GOLDEN}" --compare close --dump in,out --dump-format npy --run=1 --dl=0
```

`ST_DIR` is the absolute directory containing the CSV. `GOLDEN` is the absolute path to [golden.py](../../assets/golden.py). Run in an ops-test-kit environment configured for the target Ascend 950 device. CPU Golden requires PyTorch and NumPy, and the BFLOAT16 NumPy carrier requires `ml_dtypes`.

With the default `cross_check` comparison on regular finite inputs, TTK needs a configured and reachable Torch endpoint. The endpoint must have a compatible CUDA build of PyTorch3D providing `pytorch3d.ops.knn_points`. The Torch transport key identifies the endpoint protocol. It does not make this fused library a native PyTorch operator. Missing PyTorch3D makes the fused comparison unavailable. Workflows requiring an original public PyTorch or TensorFlow operator can use their CPU-only reference mode, with accelerator comparison reported as unavailable. Run the non-finite cases against the CPU Golden because the fused library's special-value and tie semantics are not the oracle for these cases.

## Shape and error classifications

The [GE prototype](../../../op_graph/chamfer_distance_proto.h), [A5 Tiling checks](../../../op_host/arch35/chamfer_distance_tiling_arch35.cpp), and [Host Tiling tests](../../ut/op_host/arch35/test_chamfer_distance_tiling.cpp) define the following coverage.

| Condition | Evidence to collect |
| --- | --- |
| Empty input | Use `B=0` and/or `N=0`. The coordinate-plane dimension is fixed at 2. |
| Input rank, first dimension, matching shapes and types | For Shape or Tiling callback tests, record the returned graph status and the diagnostic of that stage. For GE, record whether the framework rejects the input before the callback. |
| Output shape, format, dtype and port presence | Evaluate as output derivation or framework tests. These are not caller-supplied kernel input constraints. Mark input format conversions and rejection stages using the effective descriptors after framework processing. |
| INT32 index and byte capacity | Host Tiling checks the index endpoint and exercises large byte counts with shape metadata. Actual device runs at these boundaries also require the allocation and execution resources. |

For each regenerated case set, record the input range from the executed CSV row and generate the coverage topology from the final factor file. Record the command, CSV revision and case name with the result.
