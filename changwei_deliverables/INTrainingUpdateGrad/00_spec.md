# INTrainingUpdateGrad — arch35 (Ascend950 / DAV_3510 / regbase) Porting Spec

> IMPLEMENTATION-READY SPEC. Read-only investigation of A2 source + ops-nn arch35 references.
> Target op: **INTrainingUpdateGrad** (snake `in_training_update_grad`).
> NOT this task: the separate op **INTrainingUpdateGradGammaBeta** (`in_training_update_grad_gamma_beta.py`) — only its pipeline relationship is noted (§2, §7).

---

## 0. A2 impl FORM

**TBE-DSL (auto-schedule), NOT hand-written C.** Both impls use the DSL compute chain
(`tbe.vmuls/vadd/vadds/vsqrt/vdiv/vmul/broadcast` + `tuple_sum` + `tbe.auto_schedule` + `tbe.build`).
- Static: `/workspace/zl_tmp/canndev/ops/built-in/tbe/impl/in_training_update_grad.py`
- Dynamic: `/workspace/zl_tmp/canndev/ops/built-in/tbe/impl/dynamic/in_training_update_grad.py`
  (`@register_operator("INTrainingUpdateGrad")`, `OpPatternMode.TUPLE_REDUCE`, plus `op_select_format`).

Consequence: **there is no C kernel to line-port.** arch35 = full from-scratch AscendC/regbase rewrite;
the DSL only defines the reference math (§2). It is a GE/graph op (no aclnn — see §5).

---

## 1. Prototype (authoritative = REG_OP)

REG_OP location: `/workspace/zl_tmp/canndev/ops/built-in/op_proto/inc/reduce_ops.h:1264-1271`
(duplicated in ops-nn `common/inc/op_graph/op_nn_proto_extend.h:4699-4706`).
InferShape: `/workspace/zl_tmp/canndev/ops/built-in/op_proto/runtime/intraining_ops.cc:52-58,68`.

```
REG_OP(INTrainingUpdateGrad)
    .INPUT(dy,       TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(x,        TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(variance, TensorType({DT_FLOAT}))
    .INPUT(mean,     TensorType({DT_FLOAT}))
    .OUTPUT(res_gamma, TensorType({DT_FLOAT}))
    .OUTPUT(res_beta,  TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(INTrainingUpdateGrad)
```

**Inputs (4, all REQUIRED):**
| # | name | dtype | format | shape semantics |
|---|------|-------|--------|-----------------|
| 0 | dy | fp16 / fp32 | NC1HWC0 (5D) / NDC1HWC0 (6D) / NCHW (special) | gradient, full spatial |
| 1 | x  | fp16 / fp32 (same as dy) | same as dy | forward input, full spatial |
| 2 | variance | fp32 only | same layout, spatial dims = 1 | per-instance variance (per N,C) |
| 3 | mean | fp32 only | same layout, spatial dims = 1 | per-instance mean (per N,C) |

**Outputs (2, both REQUIRED):**
| # | name | dtype | format | shape semantics |
|---|------|-------|--------|-----------------|
| 0 | res_gamma | fp32 | same as variance | per-(N,C) sum, spatial = 1 |
| 1 | res_beta  | fp32 | same as variance | per-(N,C) sum, spatial = 1 |

**Attrs: NONE.** (epsilon is a compile-time constant `EPSLON = 1e-6`, not a REG_OP attr.
Note: the dynamic `op_select_format(...)` signature still lists a stale `epsilon` param and stale
output names `diff_scale/diff_offset` — ignore; REG_OP + compute are authoritative.)

**InferShape:** outputs copy the shape of input #2 `variance` (already spatial=1). i.e.
`res_gamma.shape = res_beta.shape = variance.shape = mean.shape`. Trivial passthrough (no axis math).

---

## 2. Algorithm / math (GOLDEN reference)

Per-instance instance-norm backward "reduce over spatial" step. eps = 1e-6.

```
x_norm = (x - mean) * rsqrt(variance + eps)          # broadcast mean/var over spatial
res_gamma = sum_over_spatial( dy * x_norm )          # keepdims (spatial -> 1)
res_beta  = sum_over_spatial( dy )                   # keepdims (spatial -> 1)
```

Exact DSL (dynamic impl lines 159-182):
`dy,x` cast fp16→fp32; `x_sub = x + (-mean)`(bcast); `rstd = 1 / sqrt(variance + 1e-6)`;
`x_norm = x_sub * rstd`(bcast); `scale_mul = dy * x_norm`;
`res_gamma, res_beta = tuple_sum([scale_mul, dy], reduce_axis, keepdims=True)`.

**Reduction axes (reduce the SPATIAL dims, keep (N, C1, C0) i.e. per-instance-per-channel):**
| format | rank | reduce_axis | kept |
|--------|------|-------------|------|
| NC1HWC0 | 5D (N,C1,H,W,C0) | **[2,3]** = H,W | N,C1,C0 |
| NCHW (special) | 4D (N,C,H,W) | **[2,3]** = H,W | N,C |
| NDC1HWC0 | 6D (N,D,C1,H,W,C0) | **[1,3,4]** = D,H,W | N,C1,C0 |

**Accumulation must be fp32** (DSL casts fp16 in→fp32 before reduce; outputs fp32). Follow norm-family
rule: fp32 intermediate accumulation, `rstd` via Newton-Raphson if needed (see §7).

**Torch GOLDEN (NOT numpy re-derivation):** direct tensor ops matching the 3 lines above; keep the
N axis (do NOT sum over N — that is the next op's job). This equals the un-summed instance-norm
`grad_weight`/`grad_bias` contribution per sample: `res_gamma` mirrors instance-norm backward
`Σ_spatial dy·x̂`, `res_beta` mirrors `Σ_spatial dy`.

**Pipeline relation (context only):** InstanceNorm training backward =
`INTrainingUpdateGrad` (reduce over spatial → res_gamma/res_beta per N,C) →
**`INTrainingUpdateGradGammaBeta`** (reduce over N: sets dim0→1 → pd_gamma/pd_beta per channel; SEPARATE op, not ours) →
`INTrainingReduceGrad` (produces pd_x). Our op is only stage 1.

---

## 3. A2 support scope (FOLLOW EXACTLY)

- **dtypes:** dy/x = fp16 **or** fp32 (both same); variance/mean = **fp32 only**; res_gamma/res_beta = **fp32 only**.
  `check_dtype`: dy/x ∈ {float16,float32}, variance/mean ∈ {float32}.
  **No bf16 in A2** → arch35 stays fp16/fp32 (per memory rule `arch35-port-support-scope-follow-a2`).
  (Note: the ops-nn `instance_norm` *forward* added bf16 — do NOT copy that dtype set; follow A2.)
- **formats:** NC1HWC0 and NDC1HWC0 are the general path; NCHW is offered by `op_select_format`
  **only** when `ori_format==NCHW && rank==4 && ori_shape[0]==1 && ori_shape[2]==1`.
  Shipped A2 binaries (`.../kernel/binary_config/{ascend910,910b,310p,910_93}/INTrainingUpdateGrad/`)
  contain exactly **2 configs, both NDC1HWC0**, dtype fp16 and fp32, shape `[-2]` (unknown-rank).
- **rank/shape:** 5D (NC1HWC0) or 6D (NDC1HWC0); variance/mean carry spatial=1. `check_shape` only.
- **attrs:** none. eps constant 1e-6.

---

## 4. Closest arch35 reference ops in ops-nn (copy skeleton)

All under `/workspace/zl_tmp/ops-nn/` (branch `feat/norm-grad-ops-arch35`).

### PRIMARY skeleton — `norm/instance_norm/` (SAME family, GE-only, same spatial reduction)
Best structural match: instance-norm family, **GE/graph-only (no aclnn)**, reduces spatial per (N,C),
handles NCHW/NC1HWC0-style layouts, already fully arch35-ported. Extract:
- **def** — `op_host/instance_norm_def.cpp`: op-level `Input/Output/Attr`, then
  `OpAICoreConfig aicore_config; ....ExtendCfgInfo("opFile.value", "<op>_apt"); AICore().AddConfig("ascend950", aicore_config);`
  (single ascend950 config — see §6). *Trim its bf16/5-layout matrix down to A2's fp16/fp32.*
- **op_host CMake** — `op_host/CMakeLists.txt`: `add_modules_sources(... OPTYPE <op> ACLNNTYPE aclnn_exclude DEPENDENCIES norm_common)`
  — `aclnn_exclude` = GE-only, exactly what we need.
- **tiling** — `op_host/instance_norm_tiling.h` + `instance_norm_tiling_*_arch35.cpp`: `TilingBaseClass`
  hierarchy (base + AR/ARA full-reduce + welford variants + reduce_empty), `IsCapable()/GetTilingKey()/DoOpTiling()`,
  priority constants, `InstanceNormCompileInfo`. Reduce to what a pure 2-output reduce needs.
- **kernel entry** — `op_kernel/instance_norm_apt.cpp`: `extern "C" __global__ __aicore__ void <op>(...)`,
  `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`, `REGISTER_TILING_DEFAULT`, `TILING_KEY_IS(...)` dispatch,
  includes `arch35/*.h`. Kernel headers under `op_kernel/arch35/`.
- **infershape** — `op_host/instance_norm_infershape.cpp` (but ours is simpler: copy `variance` shape to both outputs).
- **config** — `op_host/config/ascend950/instance_norm_binary.json`.
- **build wiring** — top `norm/instance_norm/CMakeLists.txt` (glob subdirs; kernel built via def `opFile.value`, no separate `op_kernel/CMakeLists.txt`).

### ALGORITHM reference (reduce-only, 2 small outputs) — `norm/sync_batch_norm_backward_reduce/`
Simpler shape than instance_norm's tiling zoo: a **single DAG kernel** producing reduce-only outputs
(`sum_dy_xmu = Σ dy·(x-mean)`, the un-normalized core of our res_gamma; plus a second output).
Extract if the full instance_norm tiling family is overkill:
- `op_kernel/arch35/sync_batch_norm_backward_reduce_dag.h` (single-kernel DAG reduce style),
- `op_kernel/arch35/*_tilingdata.h`, `op_host/arch35/*_tiling_arch35.{h,cpp}` (one tiling class),
- `op_host/*_def.cpp` (`opFile.value=..._apt`, single `AddConfig("ascend950")`).

### EXACT reduction math reference — `norm/group_norm_grad/`
Its arch35 kernel internally computes `dgamma=Σ dy·x̂`, `dbeta=Σ dy` — identical to res_gamma/res_beta.
Read `op_kernel/arch35/group_norm_grad_common.h` / `*_base.h` for the fp32-accumulate reduction expression.
(It also emits dx — heavier than needed; take only the reduce expression.)

---

## 5. Target placement dir (ops-nn)

```
/workspace/zl_tmp/ops-nn/norm/in_training_update_grad/
├── CMakeLists.txt                 (glob subdirs — copy instance_norm top)
├── op_host/
│   ├── CMakeLists.txt             (add_modules_sources ... ACLNNTYPE aclnn_exclude DEPENDENCIES norm_common)
│   ├── in_training_update_grad_def.cpp
│   ├── in_training_update_grad_infershape.cpp   (copy variance shape → res_gamma, res_beta)
│   ├── in_training_update_grad_tiling.{h,cpp} + *_arch35.cpp
│   └── config/ascend950/in_training_update_grad_binary.json
├── op_kernel/
│   ├── in_training_update_grad_apt.cpp          (TILING_KEY dispatch entry)
│   └── arch35/*.h                                (reduce kernel headers + tilingdata)
├── op_graph/in_training_update_grad_proto.h      (REG_OP copied from A2 built-in)
└── tests/ (ut/op_host + ut/op_kernel), examples/ (test_geir)
```
No `op_api/` and no aclnn doc — **GE/graph op only** (mirrors A2 `register_operator`; there is no aclnn
in canndev for this op, and instance_norm uses `aclnn_exclude`).

---

## 6. A5-vs-A2 prototype diff → SOC isolation?

- **Prototype is IDENTICAL to A2** (same 4 inputs / 2 outputs / no attrs; dtype set unchanged because we
  follow A2 = fp16/fp32, no bf16 extension). → def uses the **op-level prototype + a single
  `AddConfig("ascend950", aicore_config)`** (deep_norm / instance_norm pattern). **No per-config
  `regbaseConfig` I/O redefinition** (that is only for dtype-extended ops like clipped_swiglu).
- **SOC isolation: NOT NEEDED.** This is a brand-new arch35-only op dir in ops-nn (grep confirms
  INTrainingUpdateGrad does not yet exist in ops-nn kernels/host). The A2 TBE-DSL impl lives in a
  **separate repo** (canndev) — there is no shared single kernel to protect, so the red-line
  `arch35-must-not-touch-a2-functionality` does not bite here. Ship ascend950 config only; leave
  A2's 910/910b/310p/910_93 binaries untouched in canndev.

---

## 7. Family gotchas (from `op-family-lessons.md` §norm + memory)

- **fp32 intermediate accumulation**; compute `rstd = rsqrt(var+eps)` with Newton-Raphson (norm-family default).
- **`DataCopyPad.rightPadding` must be 32B(block)-aligned, not VL-aligned** — non-aligned spatial/D → device VEC_ERROR
  (deep_norm actually hit this; common-issues A1).
- **Shared reduce helper** (`reduce_common_regbase.h`): pass original `numCol` as `reduceNum` (it carries its own
  tail mask); `binaryAddBuf ≥ 2*VL_FP32` (common-issues A2). Instance_norm's AR/ARA full-reduce tiling shows the
  BinaryAdd tiling pattern to reuse.
- **Full-row load needs a UB-capacity check** → large spatial (D) overflows UB; tiling must reject / fall to a
  welford/streaming path (instance_norm already provides welford variants + `reduce_empty`).
- **regbase VF:** wrap vector ops in `__VEC_SCOPE__`; use typed `ReduceSum<float, Pattern::Reduce::AR>` for the
  per-row spatial reduction (`ascendc-regbase-vf-gotchas`).
- **Empty-reduce / zero-spatial** guard: keep the `reduce_empty` tiling+kernel branch (outputs must still be
  written) — instance_norm's `InstanceNormReduceEmpty` is the template.
- **Verify latest artifact** before any real-machine conclusion (`always-verify-latest-artifact`); GE-only op →
  validate via `test_geir` path (`ascendc-3pathway-realmachine-verification`), no aclnn leg.

---

## Summary (<400 words)

**Prototype (one-liner):** `INTrainingUpdateGrad(dy[fp16/fp32], x[fp16/fp32], variance[fp32], mean[fp32]) -> res_gamma[fp32], res_beta[fp32]`; no attrs (eps=1e-6 const); NC1HWC0(5D)/NDC1HWC0(6D) (+NCHW special-case); variance/mean/outputs carry spatial=1. REG_OP at `canndev/.../op_proto/inc/reduce_ops.h:1264`.

**Output formulas + reduction axes:** `x_norm=(x-mean)*rsqrt(variance+1e-6)`; `res_gamma=Σ_spatial(dy*x_norm)`, `res_beta=Σ_spatial(dy)`, keepdims. Reduce the SPATIAL dims, keep per-(N,C): NC1HWC0/NCHW → axes **[2,3]** (H,W); NDC1HWC0 → axes **[1,3,4]** (D,H,W). fp32 accumulation. This is instance-norm-backward's per-sample `Σ dy·x̂` / `Σ dy`; the next (separate) op INTrainingUpdateGradGammaBeta sums over N.

**dtype/shape scope (follow A2):** dy/x fp16 or fp32 (equal); variance/mean fp32; outputs fp32; NO bf16. Formats NC1HWC0 / NDC1HWC0 (NCHW only when N=1,H=1); rank 5 or 6; shipped A2 binaries = NDC1HWC0 fp16+fp32.

**Chosen reference (skeleton):** PRIMARY `norm/instance_norm/` (same family, GE-only `aclnn_exclude`, same spatial reduction, full arch35 def+tiling.h class tree+`*_apt.cpp` TILING_KEY entry+`arch35/*.h`+config). ALGORITHM/reduce-only shape: `norm/sync_batch_norm_backward_reduce/` (single DAG kernel, 2 reduce outputs). EXACT reduction expr: `norm/group_norm_grad/op_kernel/arch35/`.

**Placement:** `/workspace/zl_tmp/ops-nn/norm/in_training_update_grad/` (op_host + op_kernel/arch35 + op_graph proto + tests; **no op_api** — GE/graph op only).

**SOC isolation:** **NO.** Prototype identical to A2 (no dtype extension) → def = op-level prototype + single `AddConfig("ascend950")`, no per-config regbase I/O redefinition. Fresh arch35-only dir; A2 DSL impl is in a different repo (canndev), so nothing shared to protect.

**A2 impl form:** **TBE-DSL** (auto-schedule), not hand C → arch35 is a from-scratch AscendC/regbase rewrite using the DSL only as the math reference.
