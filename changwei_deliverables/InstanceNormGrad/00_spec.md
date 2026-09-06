# InstanceNormGrad — arch35 (Ascend950 / DAV_3510 / regbase) Port Spec

Read-only investigation. Source of truth: A2 canndev TBE-DSL impl + REG_OP; nearest arch35 sibling = `group_norm_grad` (instance norm == group norm with num_groups = C).

---

## 1. Prototype (exact — MUST match A2)

REG_OP location: `/workspace/zl_tmp/canndev/ops/built-in/op_proto/inc/nn_norm_ops.h:1712` (impl doc block `nn_norm_ops.cc` also registers it).

```
REG_OP(InstanceNormGrad)
    .INPUT(dy,       TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(x,        TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(variance, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(mean,     TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(gamma,    TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(pd_x,    TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(pd_gamma,TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(pd_beta, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OP_END_FACTORY_REG(InstanceNormGrad)
```

| Role | Name | Dtype set | Format | Shape semantics |
|---|---|---|---|---|
| in | `dy`       | fp16, fp32 | NDHWC (5D; doc also lists NCHW/NHWC/NCDHW) | upstream grad; same shape as `x` |
| in | `x`        | fp16, fp32 | NDHWC | forward input `[N,D,H,W,C]` |
| in | `variance` | fp16, fp32 | NDHWC (DHW=1) | per-instance variance; shape `[N,1,1,1,C]` (N,C match x; spatial=1) |
| in | `mean`     | fp16, fp32 | NDHWC (DHW=1) | per-instance mean; same shape as `variance` |
| in | `gamma`    | fp16, fp32 | NDHWC | scale, per-channel; C matches x, other dims 1 (impl reshapes 1-D `[C]`→`[1,1,1,1,C]`) |
| out | `pd_x`     | fp16, fp32 | NDHWC | grad wrt x; same shape as `x` |
| out | `pd_gamma` | fp16, fp32 | NDHWC | grad wrt gamma; same shape as `gamma` |
| out | `pd_beta`  | fp16, fp32 | NDHWC | grad wrt beta; same shape as `gamma` |

**Attributes: NONE.** No `epsilon` attr — epsilon is HARDCODED `1e-6` inside the kernel (see `_get_pd_var_front`, `default_instance_norm_grad_epsilon = 1e-6`). This is a key difference from GroupNormGrad (which has num_groups/data_format/*_is_require attrs). Do not add attrs.

---

## 2. Algorithm / math (for a torch/competitor GOLDEN)

Instance-norm backward. **Reduction axis** = spatial dims (D,H,W) per (N, C) instance. `m = D*H*W` (number of spatial elements per channel per batch). `gamma`/`beta` grads additionally reduce over N (kept over C only).

Let `eps = 1e-6`, `rstd = (variance + eps)^(-1/2)`, `x_hat = (x - mean) * rstd` (broadcast mean/variance over spatial). Define per-instance sums over the spatial reduce axis `R = {D,H,W}` (keepdims):

```
pd_xl    = dy * gamma                                             # broadcast gamma over N,D,H,W
pd_var   = sum_R( -0.5 * pd_xl * (x - mean) * (variance+eps)^(-1.5) )
pd_mean  = sum_R( -1.0 * pd_xl * rstd )
pd_x     = pd_xl * rstd + pd_var * (2.0/m) * (x - mean) + pd_mean * (1.0/m)
pd_gamma = sum_{N,R}( dy * (x - mean) * rstd )                    # reduce N + spatial, keep C
pd_beta  = sum_{N,R}( dy )                                        # reduce N + spatial, keep C
```

Equivalent normalized-form (what group_norm_grad computes; use as cross-check):
`dx = gamma*rstd * ( dy - mean_R(dy_hat) - x_hat * mean_R(dy_hat * x_hat) )` where `dy_hat = dy`, means taken over the m spatial elements; `dgamma = sum_{N,R}(dy * x_hat)`, `dbeta = sum_{N,R}(dy)`.

**Numerics:** fp16 inputs are cast to fp32 up front, all reductions/compute in fp32, cast back to fp16 on output (A2: `_get_pds` casts all five inputs to fp32 when dtype==fp16; `_get_pd_x/_get_pd_gamma/_get_pd_beta` cast_to fp16 at end). rstd via `1/sqrt` (Newton-Raphson refine acceptable on arch35 per norm-family lesson).

Golden (torch): compute in fp64/fp32 from dy,x,variance,mean,gamma with eps=1e-6 using formulas above; do NOT rederive from a fresh forward — variance/mean are given inputs.

---

## 3. A2 support scope (FOLLOW EXACTLY — no expand/shrink)

- **Dtypes:** fp16, fp32 ONLY. **No bf16** (unlike group_norm_grad, which added bf16 on arch35). `_check_params` check_list = `("float16","float32")`.
- **Format / rank:** functionally NDHWC 5D only. REG_OP doc lists NCHW/NHWC/NDHWC/NCDHW but the TBE impl's `_get_params` sets reduce/param axes ONLY for `format_x == "NDHWC"` (reduce_axis=[1,2,3], param_axis=[0,1,2,3]); other formats fall through to empty axes (non-functional). Treat scope as: reduce over spatial, per (N,C).
- **Shape constraints:** `shape(dy)==shape(x)`; `shape(variance)==shape(mean)` with N,C matching x and DHW=1; `gamma` per-channel (1-D `[C]` reshaped to `[1,1,1,1,C]`).
- **epsilon:** fixed 1e-6, not exposed.
- No deterministic-mode attr, no is_require flags (all 3 outputs always produced).

---

## 4. Closest arch35 reference op(s) in ops-nn

**PRIMARY skeleton — `/workspace/zl_tmp/ops-nn/norm/group_norm_grad/`** (semantically identical: same dx/dgamma/dbeta math, same per-(N,group) spatial reduction; instance norm = group norm with num_groups=C, CPerG=1). Extract:
- **def config style** — `op_host/group_norm_grad_def.cpp`: op-level base `OpAICoreConfig` shared across `ascend910b`/`ascend910_93`, then a **separate `regbaseCfg`** added via `AddConfig("ascend950", regbaseCfg)` with `.ExtendCfgInfo("opFile.value", "<op>_apt")`. NOTE: group_norm_grad's dtype set is identical across all socs → it does NOT redefine per-config I/O. For InstanceNormGrad the same applies (see §6) — shared I/O, just append ascend950 config. **But copy A2's InstanceNormGrad I/O (dy,x,variance,mean,gamma → pd_x,pd_gamma,pd_beta, no attrs), NOT group norm's (dy,mean,rstd,x,gamma + num_groups...).**
- **tiling struct** — `op_host/group_norm_grad_tiling_arch35.{h,cpp}`: `GroupNormGradRegBaseTiling : TilingBaseClass` (8-step GetShapeAttrsInfo/GetPlatformInfo/IsCapable/DoOpTiling/DoLibApiTiling/GetTilingKey/GetWorkspaceSize/PostTiling); modes MODE_0 g_full_load / MODE_1 c_full_load / MODE_2 recompute / MODE_3 small_NxG; binary-add reduce params; T-type (x/dy/dx) vs U-type (mean/rstd/gamma/dgamma/dbeta) split. Plus `group_norm_grad_empty_tiling_arch35.{h,cpp}`.
- **arch35 kernel** — `op_kernel/arch35/group_norm_grad_{base,common,g_full_load,c_full_load,recompute,small_ng_c_full_load,empty_load}.h` + entry `op_kernel/group_norm_grad_apt.cpp` (`TILING_KEY_IS` dispatch by dtype/det). Uses shared `norm_common/reduce_common_regbase.h` (`ReduceSum` regbase, MicroAPI VF). dbeta=reduceSum(dy), dgamma=reduceSum(dy*x_hat) at `arch35/group_norm_grad_common.h:233`.
- **host validation** — `OP_LOGE_FOR_INVALID_DTYPE/SHAPE/VALUE_*` structured reporting (see also `norm/add_layer_norm`).
- **op_host CMake** — `add_modules_sources(... OPTYPE group_norm_grad ... DEPENDENCIES batch_norm_grad_v3 norm_common)`.

**SECONDARY — CMake / dual-gen wiring template — `/workspace/zl_tmp/ops-nn/norm/deep_norm`** (per reference-op-map "arch35 接线黄金模板"). NOTE on convention: group_norm_grad & deep_norm_grad wire arch35 via the **`_apt` opFile** mechanism (def `opFile.value` + `op_kernel/arch35/` + `op_kernel/<op>_apt.cpp`), with **no `op_kernel/CMakeLists.txt`**. The newer `add_kernel_sources` op_kernel/CMakeLists convention exists in `norm/deep_norm`, `norm/group_norm_silu_quant`, `norm/rms_norm_grad_quant`, `norm/rms_norm_quant_v3` — pick ONE convention; recommend mirroring **group_norm_grad's `_apt` style** for lowest-friction copy since it is the exact math sibling, unless the branch standard mandates add_kernel_sources.

---

## 5. Target placement dir

`/workspace/zl_tmp/ops-nn/norm/instance_norm_grad/` — sibling of existing `norm/instance_norm`, `norm/instance_norm_v3`, and `norm/group_norm_grad`. Mirror group_norm_grad subtree: `op_host/` (def, infershape, tiling + tiling_arch35 + empty_tiling_arch35, op_api, config/{ascend910b,ascend910_93,ascend950}), `op_graph/instance_norm_grad_proto.h`, `op_kernel/` (+`arch35/`), `docs/`, `examples/`, `tests/`.

---

## 6. A5-vs-A2 prototype diff → soc isolation?

**NO prototype diff, so NO soc I/O isolation needed.** A2 InstanceNormGrad is fp16/fp32 for all I/O; we follow A2 exactly (do NOT add bf16). Therefore the arch35 prototype == A2 prototype. In `instance_norm_grad_def.cpp`: define one shared `Input()/Output().DataType({DT_FLOAT, DT_FLOAT16})` at op level and simply `AddConfig("ascend950", regbaseCfg)` (with `opFile.value` pointing at the arch35 entry) alongside the existing 910b/910_93 configs — NO per-config `regbaseConfig.Input()/Output().DataType()` redefinition (that pattern, e.g. `activation/clipped_swiglu`, is only for dtype-expanding ports; not this one).

Caveat that is NOT a prototype diff but must not be copied blindly from group_norm_grad: input **order & identity differ** — InstanceNormGrad takes `variance` (raw variance, kernel must compute `rstd=1/sqrt(variance+1e-6)` internally) at input index 2 in order `(dy, x, variance, mean, gamma)`; group_norm_grad takes precomputed `rstd` in order `(dy, mean, rstd, x, gamma)`. Wire the kernel/tiling to A2's order and add the internal eps+rsqrt step.

---

## 7. Family gotchas (from op-family-lessons.md · norm)

- `DataCopyPad.rightPadding` MUST be 32B (block) aligned, not VL-aligned — else device VEC_ERROR (deep_norm real hit).
- Shared reduce helper `reduce_common_regbase.h`: pass original `numCol` as `reduceNum` (built-in tail mask); `binaryAddBuf >= 2*VL_FP32`.
- Full-row load path needs an explicit UB-capacity check in tiling → reject large spatial (m) that overflows UB (this maps to group_norm_grad's g_full_load vs recompute mode split).
- Reductions/accumulation in fp32; rstd via Newton-Raphson refine.
- regbase VF: wrap in `__VEC_SCOPE__`; `CompareScalar<T,CMPMODE::GT>` needs the mode template arg (see ascendc-regbase-vf-gotchas). Not much branching here (no mask/select), mostly reduce+elementwise.
- 🔴 Do NOT touch A2 shared single-kernel — arch35 is an independent regbase config; A5 passing ≠ A2 passing.

---

## Form of A2 impl (dictates full rewrite)

`instance_norm_grad.py` is **TBE-DSL auto-schedule** (`tbe.broadcast/vmul/vsub/vsqrt/vdiv/reduce_sum/vadds/vmuls/cast_to` → `tbe.auto_schedule` → `tbe.build`). There is **no hand-written C/AscendC kernel to port** — arch35 is a **full ground-up AscendC regbase rewrite**, copying the algorithm from the DSL formulas and the kernel/tiling/def structure from `group_norm_grad`. Also present in A2 (for reference only, not needed on arch35 grad path): `tf_plugin/instance_norm_grad_plugin.cc` (empty parser, TENSORFLOW→InstanceNormGrad, ImplyType TVM) and a fusion/scope pass.
