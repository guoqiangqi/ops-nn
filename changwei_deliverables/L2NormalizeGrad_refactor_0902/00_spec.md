# L2NormalizeGrad — arch35 (Ascend950 / DAV_3510 / regbase) Port Spec

Implementation-ready spec. Read-only investigation; no repo modified. Snake name: `l2_normalize_grad`.

## 0. A2 impl FORM
**TBE-DSL (auto-schedule)**, NOT hand-written C. Source:
`/workspace/zl_tmp/canndev/ops/built-in/tbe/impl/l2_normalize_grad.py` — uses `te.lang.cce` (`tbe.vmul/sum/vsqrt/vmaxs/broadcast/vsub/vdiv`) + `auto_schedule` + `build`. So arch35 is a **from-scratch AscendC kernel** (only the math/scope carries over, not code).

## 1. Prototype

REG_OP (authority): `/workspace/zl_tmp/canndev/ops/built-in/op_proto/inc/nn_batch_norm_ops.h:75-82`
InferShape: `/workspace/zl_tmp/canndev/ops/built-in/op_proto/nn_batch_norm_ops.cc:417-430` (dx = shape/dtype of x).
Also mirrored in ops-nn extend header `common/inc/op_graph/op_nn_proto_extend.h:2481`.

```
REG_OP(L2NormalizeGrad)
    .INPUT(x,  TensorType({DT_FLOAT, DT_FLOAT16}))   // forward input
    .INPUT(y,  TensorType({DT_FLOAT, DT_FLOAT16}))   // forward output (= normalized x), same shape as x
    .INPUT(dy, TensorType({DT_FLOAT, DT_FLOAT16}))   // upstream grad, same shape as x
    .OUTPUT(dx, TensorType({DT_FLOAT, DT_FLOAT16}))  // output grad, same shape/dtype as x
    .ATTR(dim, ListInt, {})       // axes to normalize/reduce over
    .ATTR(eps, Float, 0.0001f)    // denominator floor
    .OP_END_FACTORY_REG(L2NormalizeGrad)
```

- **Inputs** `x, y, dy`: all ND (1D–8D), identical shape & dtype (host must reject shape mismatch — A2 raises `raise_err_inputs_shape_not_equal`). Format ND (A2 also mentions NC1HWC0/5HD legacy, see §3).
- **Output** `dx`: same shape/dtype as x.
- **Attrs**:
  - `dim` — `ListInt` in proto; A2 impl also accepts a single `int` (default `1`). Semantically the normalization/reduction axis set.
  - `eps` — `Float`. Proto default `1e-4`. (Note discrepancy: A2 python signature default is `1e-12`; docstring says `1e-12` fp32 / `1e-4` fp16. Treat proto `1e-4` as the contract; eps is passed in at call time anyway.)

## 2. Algorithm / math

Forward L2Normalize: `n = max(sqrt(sum(x^2, axis)), eps)`, `y = x / n`.

Backward (A2 `l2_normalize_grad_compute`, lines 68–103), reducing over `axis = dim` with keepdims + broadcast:

```
n         = max( sqrt( sum(x*x, axis, keepdims=True) ), eps )        # scalar-per-group, broadcast
s         = sum( y * dy, axis, keepdims=True )                        # scalar-per-group, broadcast
dx        = ( dy - y * s ) / n
```

i.e. **`dx = (dy - y * sum(y*dy, axis)) / max(||x||_2, eps)`**.

Derivation check (region `||x|| > eps`, n = ||x||): `∂y_i/∂x_j = (δ_ij − y_i y_j)/n` ⇒ `dx_j = (dy_j − y_j·Σ_i dy_i y_i)/n`. Confirms the formula. In the clamped region (`||x|| < eps`, n=eps constant) the true autograd is `dx = dy/eps` (no correction term); A2's closed form keeps the `y*s` term there and thus deviates. This only matters for near-zero rows — see golden note.

**Reduction axis handling**: reduce over the `dim` axis set with keepdims, broadcast the per-group scalars (`n`, `s`) back to full shape, then elementwise. Two reductions per group: `sum(x^2)` and `sum(y*dy)`. fp16 path in A2 casts x/y/dy to fp32, does all reduce+compute in fp32, casts result back to fp16 (do the same on arch35: **fp32 accumulation**).

**GOLDEN (do NOT re-derive in numpy)**: torch has no `L2NormalizeGrad`; use **autograd through `F.normalize`**:
```python
import torch, torch.nn.functional as F
x  = torch.randn(shape, dtype=torch.float32, requires_grad=True)   # normal-scale ⇒ ||x||>eps
dy = torch.randn(shape, dtype=torch.float32)
y  = F.normalize(x, p=2, dim=dim, eps=eps)   # denom = norm.clamp_min(eps) == max(norm,eps)
y.backward(dy)
dx = x.grad                                   # golden
```
`F.normalize` matches A2's forward exactly (clamp_min(eps) == vmaxs). **Keep inputs at normal scale so `||x||>eps` along the reduced axis** — there A2 closed-form == torch autograd exactly; avoid all-near-zero rows (the clamped region where the two definitions diverge). Cast the fp32 golden to the tested dtype (fp16) before compare. Tolerances (op-family rule): fp32 dbl-1e-4, fp16 dbl-1e-3.

## 3. A2 support scope (FOLLOW EXACTLY)

- **dtypes**: `float16`, `float32` only. **No bf16** (A2 `check_dtype(("float16","float32"))`). x/y/dy/dx all same dtype.
- **rank / shape**: proto says 1D–8D ND; x==y==dy shape (enforced). dx same shape.
- **axis (`dim`)**: A2 docstring: "only support `dim=1` (for NC/NCHW) and `dim=[1,4]` (for NC1HWC0) in this version." So the realized scope is the channel axis. `dim=[1,4]` is the NC1HWC0 (5HD) split of the C axis — **legacy 5HD**; on arch35 this is almost certainly droppable (ND-only). Recommend: scope arch35 to ND with `dim` = a single reduced axis (matching A2 `dim=1`), and confirm the 5HD/`[1,4]` requirement with the A2 owner before dropping. Realization = reshape to `rows × cols` where `cols` is the (contiguous, last) reduced axis for the common `dim=last` / 2D `[N,C]` case → identical structure to rms_norm_grad dx. Middle-axis `dim=1` on 4D NCHW is a strided reduction — only implement if A2 scope truly requires it.
- **format**: ND (+ legacy NC1HWC0 as above).

## 4. Closest arch35 reference op (skeleton to copy)

**Primary compute skeleton — `norm/rms_norm_grad` (already arch35 / regbase):**
`/workspace/zl_tmp/ops-nn/norm/rms_norm_grad/`
- Kernel: `op_kernel/arch35/rms_norm_grad_regbase_dx_full_load.h` and `..._dx_split_d.h` — the **dx path is the exact reduce→broadcast→elementwise shape** we need (row load → fp32 reduce over cols → broadcast scalar → elementwise → store). Extract the RegTensor/`__VEC_SCOPE__`/`ReduceSum<float,...>`/broadcast idiom. **Strip the gamma/dgamma machinery** (`_dgamma*`, `_dgamma_big_m`, dgamma reduction, `dgamma` output) — L2NormalizeGrad has no weight and single output; it is strictly simpler. Only difference vs rms: **two** per-row reductions (`sum(x^2)` for the norm and `sum(y*dy)`), and 3 same-shape inputs instead of dy/x/rstd/gamma.
- Host tiling: `op_host/rms_norm_grad_regbase_tiling.cpp` + `rms_norm_grad_tiling.h` — regbase rows/cols/blockFactor/ubFactor split; `full_load` vs `split_d` (large-D) selection. tiling struct fields to reuse: `row, col, avg_factor(→unused), block_factor, ub_factor, core_calc_num/tail, usedCoreNum*`. Drop dgamma-specific fields.

**arch35 wiring / CMake / entry golden template — `norm/deep_norm`:**
`/workspace/zl_tmp/ops-nn/norm/deep_norm/op_kernel/CMakeLists.txt` — the dual `add_kernel_sources(...)` pattern: one block for old socs (910b/910_93/310p/kirin, `AUTO_SYNC false`), one block `KERNEL_SRC arch35/<op>.cpp COMPUTE_UNITS ascend950 AUTO_SYNC false`. Entry `op_kernel/arch35/deep_norm.cpp` = `extern "C"` + `TILING_KEY_IS` dispatch into the regbase headers. Copy this wiring verbatim (per memory: use `add_kernel_sources`, keep `AUTO_SYNC`/`DISABLE_IN_OPP` unchanged, don't touch A2 shared build behavior).

**Semantic sibling (L2/p-norm axis reduction), secondary — `norm/renorm`:**
`/workspace/zl_tmp/ops-nn/norm/renorm/` (arch35, DAG-based `op_kernel/arch35/renorm_dag.h`, `op_host/arch35/renorm_tiling_arch35.*`). Closest in *what is computed* (L2 norm over an axis with clamp), but uses the DAG API and is `_apt`-flavored (`ExtendCfgInfo("opFile.value","renorm_apt")`, ascend950-only). Use only for the axis-reduction/norm-clamp reference; prefer rms_norm_grad's explicit kernel style for a clean new port.

**def / config style — `norm/rms_norm_grad/op_host/rms_norm_grad_def.cpp`** shows the multi-config pattern (base `AddConfig("ascend910b"/"ascend910_93")` + a per-soc `OpAICoreConfig` with re-declared I/O DataType). Since our proto is unchanged and dtypes stay fp16/fp32, use the simpler "same-prototype" form (see §6).

Host input validation: follow `norm/add_layer_norm` — `OP_LOGE_FOR_INVALID_DTYPE/SHAPE/VALUE_*` (not bare `OP_LOGE`); enforce x==y==dy shape and dtype∈{fp16,fp32}.

## 5. Target placement dir

`/workspace/zl_tmp/ops-nn/norm/l2_normalize_grad/`  (branch `feat/norm-grad-ops-arch35`)
Standard layout: `op_host/l2_normalize_grad_def.cpp`, `op_host/l2_normalize_grad_tiling.{cpp,h}`, `op_host/l2_normalize_grad_infershape.cpp`, `op_graph/l2_normalize_grad_proto.h`, `op_kernel/CMakeLists.txt`, `op_kernel/arch35/l2_normalize_grad.cpp` (+ regbase headers), `tests/…`.
No forward `L2Normalize` op currently exists in ops-nn (only `lp_norm_v2`, `euclidean_norm`, `renorm`) — nothing to reuse from a base op.

## 6. A5-vs-A2 prototype diffs / soc isolation

**No prototype diff.** Same 3 inputs (x,y,dy), same 1 output (dx), same attrs (`dim` ListInt, `eps` Float), same dtype set {fp16, fp32} (A2 has no bf16 and we must NOT add it — follow A2). Formats ND.

⇒ **SOC isolation NOT needed** at the proto/def/op_api level. Matches reference-op-map rule "A5 原型与 A2 完全一致 → op-level prototype + `AddConfig("ascend950", aicoreConfig)` shared." Just add the ascend950 AICore config alongside the legacy socs; no re-declared I/O, no `IsRegbase()`/`DAV_3510` branching in op_api/tiling for dtype. (The kernel itself is naturally isolated via the `op_kernel/arch35/` dir + `add_kernel_sources ... ascend950` block — that is not "soc isolation" of the prototype, it's the normal dual-codegen wiring.) 🔴 Do not touch the shared single kernel / A2 build behavior.

## 7. Family gotchas (norm family — op-family-lessons.md)

- **`DataCopyPad.rightPadding` must be 32B (block) aligned**, NOT VL-aligned — non-aligned reduced-dim (`cols`) width → device `VEC_ERROR` (deep_norm actually hit this). Critical here since `cols` = the arbitrary reduced axis.
- **fp32 accumulation for the reductions** (`sum(x^2)`, `sum(y*dy)`); if reusing a shared reduce helper (`reduce_common_regbase.h`): pass original `numCol` as `reduceNum` (tail mask built-in), `binaryAddBuf ≥ 2*VL_FP32`.
- **Full-row load needs a UB-capacity guard** in tiling — large `cols` overflows UB; tiling must reject / fall back to a split-D path (rms_norm_grad already has `full_load` vs `split_d`).
- **Adjudication rule** (for generalization pass): REAL bug = golden finite AND >1% of elements fail joint `|g−o| > atol + rtol*|g|`; pure ">10% relative" near zero (golden ~1e-6) is a false alarm — expect this on rows where `||x||` was near eps.
- Regbase kernel gotchas (from memory `ascendc-regbase-vf-gotchas`): VF blocks must be wrapped in `__VEC_SCOPE__`; `CompareScalar<T,CMPMODE::GT>` needs the mode template arg. (Here the only compare-ish op is the `max(norm, eps)` clamp — use `Maxs`/scalar-max, watch the template.)

---
### Summary (< 400 words)
- **Prototype**: `L2NormalizeGrad(x, y, dy) -> dx`, all ND fp16/fp32, identical shape; attrs `dim: ListInt` (reduce axis, A2 default 1), `eps: Float` (proto default 1e-4). REG_OP at `canndev/.../inc/nn_batch_norm_ops.h:75`.
- **dx formula**: `dx = (dy − y·sum(y*dy, dim)) / max(sqrt(sum(x², dim)), eps)`. Reduce over `dim` with keepdims + broadcast back; two per-group reductions (`sum(x²)`, `sum(y·dy)`); fp32 accumulation, cast fp16 in/out. A2 closed form == torch autograd only where `||x||>eps`.
- **Scope (follow A2)**: fp16 + fp32 only (NO bf16); x==y==dy shape enforced; ND.
  **`dim` scope settled 2026-09-02** (this file's earlier "confirm with A2 owner" is closed — see 01 §6.2/§6.4):
  align with A2's **GE pathway** semantics — absent/empty `dim` means **no reduction** (not `dim=1`);
  single axis and **contiguous multi-axis** (including all-axes) are supported after fold-negative/dedup/sort;
  **non-adjacent axis sets** (e.g. 5HD `[1,4]`, `[0,2]`) are explicitly rejected; array length <= 20.
- **Reference op**: primary skeleton `/workspace/zl_tmp/ops-nn/norm/rms_norm_grad/` — take `op_kernel/arch35/rms_norm_grad_regbase_dx_full_load.h` + `_dx_split_d.h` (reduce→broadcast→elementwise dx path) and `op_host/rms_norm_grad_regbase_tiling.cpp`, **stripping all gamma/dgamma**; arch35 CMake/entry wiring from `/workspace/zl_tmp/ops-nn/norm/deep_norm/op_kernel/CMakeLists.txt` (+ `arch35/deep_norm.cpp`); semantic sibling `norm/renorm` (L2 axis reduce, DAG-based, secondary).
- **Placement**: `/workspace/zl_tmp/ops-nn/norm/l2_normalize_grad/` on `feat/norm-grad-ops-arch35`.
- **SOC isolation**: **No** — A5 prototype identical to A2; just add `AddConfig("ascend950", …)` with the same fp16/fp32 I/O; kernel isolated only via `op_kernel/arch35/` + `add_kernel_sources ... ascend950`. Do not add bf16, do not touch A2's shared kernel/build.
- **Golden**: torch autograd of `F.normalize(x, p=2, dim, eps)` then `y.backward(dy)`, read `x.grad`; use normal-scale inputs so `||x||>eps`; cast fp32 golden to test dtype; tolerances fp32 dbl-1e-4 / fp16 dbl-1e-3.
- **A2 form**: TBE-DSL auto-schedule (not hand C) — arch35 kernel written from scratch.
