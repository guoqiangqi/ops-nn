# LRNGrad (PyPTO-Pro kernel)

Backward gradient of LRN (Local Response Normalization), semantics aligned with TensorFlow `LRNGrad`
(SE requirement analysis §7.2):

```
D_j = bias + alpha * Σ_{k∈W(j)} x_k²        W(j) = [max(0,j-r), min(C-1,j+r)]
z_j = grads_j * D_j^(-beta) - 2*alpha*beta * x_j * Σ_{k∈W(j)} y_k*grads_k/D_k
```

- NCHW layout, window slides along C; D is recomputed from x (truth source), y participates only
  through the cross term (`y*grads/D`).
- `grads/x/y` and `z` share one shape and dtype; float16/float32 supported through the `datatype`
  specialization over a single kernel source.
- Kernel implemented in PyPTO Pro DSL (`op_kernel/lrn_grad.py`); host tiling shares the codegen
  generated tiling/tilingkey headers with the kernel.

## Build

```bash
source <ascend-toolkit>/set_env.sh    # a python env with pypto_pro importable is required
bash build.sh --pkg --ops=lrn_grad --soc=ascend950
./build_out/cann-ops-nn-custom_linux-x86_64.run --install-path=<prefix> --quiet
source <prefix>/vendors/custom_nn/bin/set_env.bash
```

## Layout

| Artifact | Path | Notes |
| --- | --- | --- |
| Kernel (PyPTO Pro DSL) | `op_kernel/lrn_grad.py` | `@pl.jit` entry + TilingData/TilingKey + 4-phase VF pipeline |
| OpDef | `op_host/lrn_grad_def.cpp` | I/O/attr spec, `opFile.value=lrn_grad`, ascend950 only |
| Host tiling | `op_host/lrn_grad_tiling.cpp` | includes codegen headers (`LrnGradTiling_tiling.h`), split/validation/tiling key |
| Infershape | `op_host/lrn_grad_infershape.cpp` | z copies grads shape (ELMTWISE semantics) |
| GEIR proto | `op_graph/lrn_grad_proto.h` + `lrn_grad_graph_infer.cpp` | `REG_OP(LRNGrad)`, matches the in-repo tf plugin (`common/src/framework/lrn_grad_tf_plugin.cc`) |
| Graph example | `examples/test_geir_lrn_grad.cpp` | grads/x/y→z single-op graph + host golden compare |
| UT | `tests/ut/op_host/` | 12 tiling cases + 4 infershape cases |
| Binary config | `op_host/config/ascend950/` (generated) | fp16/fp32 dtype combos × 7 RadiusCap tiling keys |

## Integration

The operator root `CMakeLists.txt` walks subdirectories; `op_host/CMakeLists.txt` calls, before
`add_modules_sources` (see the comments in that file):

```cmake
require_pypto_pro(lrn_grad)
enable_pypto_kernel(lrn_grad)   # configure-stage codegen over op_kernel/lrn_grad.py
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
                    OPTYPE lrn_grad ACLNNTYPE aclnn_exclude)
```

- PyPTO codegen supports ascend950 only (dav-3510). The build pre-configure pass runs without
  `--soc`; this operator skips codegen for compute units without a pypto arch mapping.
- `enable_pypto_kernel(lrn_grad)` must stay consistent with `op_kernel/lrn_grad.py` and the OpDef
  `ExtendCfgInfo("opFile.value", "lrn_grad")`.

## Tiling

- One task = `CHANNEL_BLOCK(16)` output channels × `VL(64)` spatial positions; tasks are
  (batch, channel block, spatial block), cores interleave via `pl.range(block_idx, total, block_num)`.
- Halo: x carries `2*radius` extra rows (D over W(j) needs x over W(W(j))), grads/y carry `radius`;
  the compile-time halo template is selected by TilingKey `RadiusCap ∈ {0,2,4,8,16,32,48}` with the
  runtime `depth_radius ≤ cap`.
- Host validation: rank-4 NCHW, three inputs same shape, `depth_radius∈[0,48]`, `bias/alpha/beta>0`
  (D ≥ bias > 0 keeps `ln/exp` stable and division safe); block dim = min(cores, total_tasks).
- Tiling key = index of the smallest covering RadiusCap bucket.

## Verification

1. **Numerical correctness (JIT path, Ascend950PR)**: 23/23 device tests in `lrn_grad_dev` —
   AlexNet norm1/norm2, GoogLeNet, TF default r=5, radius bucket edges, channel/spatial tails,
   multi-worker consistency, repeated calls, x=0/grads=0, inconsistent-y-as-given.
2. **Host UT**: `bash build.sh -u --ophost --ops=lrn_grad --soc=ascend950`, 16/16 passed.
3. **GEIR graph invocation (device)**: `bash build.sh --run_example lrn_grad graph --soc=ascend950`
   (install the package and source set_env.bash first). The compile/tiling/launch/output chain works
   end to end; fp16 numerics pass.

## Known issues (toolchain, not operator-side)

- **fp32 offline-compile data corruption**: the fp32 kernel produced by `asc_opc`/GE online compile
  moves corrupted data on GM→UB (measured DMA descriptor len=112 for a `[7,8]` fp32 tile whose valid
  region needs 224 bytes), leaving stale tile content; the same kernel source passes 23/23 on the
  JIT path and the host tiling decode was verified by dumping the fields.
- **fp16 output subnormal encoding**: the offline-compiled fp16 kernel mis-encodes a few output
  elements that fall into the fp16 subnormal range (measured 13/43264, ~2^10 scale error).
- **Kernel cache**: GE online-compile results are cached under `~/atc_data/kernel_cache/<soc>/`
  keyed without the kernel source content — delete the cache when iterating on the kernel.
- These are localized to the pypto_pro 0.2.1 (CANN 9.3.0) offline codegen/bisheng pipeline; the
  kernel itself is proven correct on the native JIT device path.
