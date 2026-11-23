# Conv3DBackpropInputV2

English | [简体中文](./README.md)

## Applicable Products

| Product                                                     | Support |
| :------------------------------------------------------- | :------: |
| <term>Ascend 950PR&950DT products</term>                   |    √     |
| <term>Atlas A3 products</term>|    √     |
| <term>Atlas A2 products</term> |    √     |
| <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
| <term>Atlas inference products</term>    |     ×    |
| <term>Atlas training products</term>    |     ×    |

## Function

- Operator function: computes the gradient $\frac{\partial L}{\partial x}$ of the loss function $L$ with respect to the input tensor $x$ of the forward 3D convolution.

- Formula:

  $$
    \frac{\partial L}{\partial x_{n, c_{in}, d, i, j}} = \sum_{c_{out}=1}^{C_{out}} \sum_{r=1}^{k_D} \sum_{p=1}^{k_H} \sum_{q=1}^{k_W} \frac{\partial L}{\partial y_{n, c_{out}, d-r, i-p, j-q}}\cdot w_{c_{out}, c_{in}, r, p, q}
  $$

- Core-K split: when the activation conditions are met, the operator splits the reduction axis K (`Cout_g × kD × kH × kW`, split along Cout) into `kSplit` slices, lets multiple AI Cores compute the partial sums of these slices, and reduces them in a fixed order. This relieves the low compute utilization caused by having fewer output blocks than physical cores ("under-subscription"). The decision is made **automatically by host-side tiling, with automatic fallback**; **no attribute, input, or output is added and no switch is provided**. When the conditions are not met, the operator takes exactly the same path as the baseline. See [Core-K-Split Feature Description](#core-k-split-feature-description).

## Function Prototype

```cpp
// Header: aclnnop/aclnn_convolution_backward.h
aclnnStatus aclnnConvolutionBackwardGetWorkspaceSize(
    const aclTensor     *gradOutput,
    const aclTensor     *input,
    const aclTensor     *weight,
    const aclIntArray   *biasSizes,
    const aclIntArray   *stride,
    const aclIntArray   *padding,
    const aclIntArray   *dilation,
    bool                 transposed,
    const aclIntArray   *outputPadding,
    int                  groups,
    const aclBoolArray  *outputMask,
    int8_t               cubeMathType,
    aclTensor           *gradInput,
    aclTensor           *gradWeight,
    aclTensor           *gradBias,
    uint64_t            *workspaceSize,
    aclOpExecutor      **executor)

aclnnStatus aclnnConvolutionBackward(
    void                *workspace,
    uint64_t             workspaceSize,
    aclOpExecutor       *executor,
    const aclrtStream    stream)
```

This operator uses a two-phase interface: first call `aclnnConvolutionBackwardGetWorkspaceSize` to obtain the workspace size and the executor, then call `aclnnConvolutionBackward` to run the computation. When `outputMask` requests only `gradInput` and `transposed=false`, this interface routes to Conv3DBackpropInputV2. **The feature does not change this prototype** (no additional parameters, attributes, or outputs). See [Input/Output Contract](#inputoutput-contract).

## Parameters

| <div style="width:120px">Parameter name</div>  | <div style="width:120px">Input/Output/Attribute</div>  | <div style="width:380px">Description</div> | <div style="width:350px">Data type</div>  | <div style="width:220px">Data format</div> |
| ------------------| ------------------ | ------------------------------------------------------------------------------------ | ----------------- | --------------------- |
| input_size | Input | <ul><li>One-dimensional tensor that gives the 5D shape of the feature map whose gradient is to be computed.</li><li>The order of the integers in the tensor is determined by the feature map format, and the integers indicate the length of each dimension of the feature map.</li></ul> | INT32, INT64 | - |
| filter | Input   | <ul><li>5D convolution kernel tensor $w_{c_{out}, c_{in}, r, p, q}$.</li><li>$c_{out}$ corresponds to the N dimension of 'filter'.</li><li>$k_H$, $k_W$, and $k_D$ correspond to the H dimension, W dimension, and D dimension of 'filter'.</li></ul> | FLOAT16, BFLOAT16, FLOAT32 | NCDHW, NDHWC, DHWCN |
| out_backprop | Input | <ul><li>5D output gradient tensor, equivalent to $\frac{\partial L}{\partial y_{n, c_{out}, d-r, i-p, j-q}}$ in the formula.</li><li>The data format is the same as that of 'y'.</li></ul> | FLOAT16, FLOAT32, BFLOAT16 | NDHWC, NCDHW |
| y  | Output | <ul><li>5D tensor in the same format as 'out_backprop', that is, $\frac{\partial L}{\partial x_{n, c_{in}, d, i, j}}$ in the formula.</li></ul> | FLOAT16, BFLOAT16, FLOAT32 | NDHWC, NCDHW |
| strides | Mandatory attribute | <ul><li>A tuple or list of 5 integers that specifies the stride of the sliding window along each dimension of the feature map.</li><li>The axis order is consistent with the feature map format.</li></ul> | - | - |
| pads | Mandatory attribute | <ul><li>A tuple or list of 6 integers that specifies the padding amounts of the feature map in each direction.</li><li>Padding is performed only along the depth (D), height (H), and width (W) dimensions.</li><li>By setting appropriate padding values for each direction, you can implement the "SAME" and "VALID" padding modes.</li></ul> | - | - |
| dilations  | Optional attribute | <ul><li>A tuple or list of 5 integers that indicates the dilation (hole) factor of each dimension of the feature map.</li><li>The default value is [1,1,1,1,1].</li><li>The axis order is consistent with the feature map format.</li></ul> | - | - |
| groups  | Optional attribute | <ul><li>An integer in the range [1,65535], with the default value 1.</li><li>Indicates the number of grouped connections from $c_{in}$ to $c_{out}$.</li><li>$c_{in}$ and $c_{out}$ must be divisible by 'groups'.</li><li>For the supported combinations of different 'groups' values and dtypes, see the table below.</li></ul> | INT | - |
| data_format  | Optional attribute | <ul><li>A string whose value must be one of ["NDHWC","NCDHW"], with the default value "NDHWC". The correspondence is batch (N), depth (D), height (H), width (W), and channels (C).</li><li>Specifies the data layout format of 'out_backprop' and 'y'.</li></ul> | STRING | - |
| enable_hf32 | Optional attribute | <ul><li>A Boolean value. Default value: false. Controls whether to enable the HF32 computation mode.</li><li>Takes effect only when the input data type is FLOAT32.</li></ul> | BOOL | - |

- Feature map: the [input feature map 'x'](../conv3d_v2/README_en.md) in the forward convolution.
- Combinations of different groups values and dtypes

    | groups |        dtype           | out_backprop format | filter format |     y format   |
    |--------|------------------------|---------------------|---------------|----------------|
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NCDHW    |     NCDHW      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NDHWC    |     NCDHW      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      DHWCN    |     NCDHW      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NDHWC    |     NDHWC      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NCDHW    |     NDHWC      |
    | =1     |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      DHWCN    |     NDHWC      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NCDHW    |     NCDHW      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      NDHWC    |     NCDHW      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NCDHW         |      DHWCN    |     NCDHW      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NDHWC    |     NDHWC      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      NCDHW    |     NDHWC      |
    | \>1    |FLOAT16/BFLOAT16/FLOAT32|       NDHWC         |      DHWCN    |     NDHWC      |

## Constraints

* input_size
    - The following axis sequences can be input:
        - [batch, in_depth, in_height, in_width, in_channels]
        - [batch, in_channels, in_depth, in_height, in_width]
* out_backprop
    - The values of the N, C, D, H, and W dimensions must be in the range [1,2147483647].
* filter
    - The values of the N (out_channels), C (in_channels), and D dimensions must be in the range [1,2147483647].
    - The values of the H and W dimensions must be in the range [1,511].
* strides
    - The N and C dimensions must be 1.
    - Ascend 950PR&950DT products: the values of the D, H, and W dimensions must be in the range [1,2147483647].
    - Atlas A2 products and Atlas A3 products: the values of the H and W dimensions must be in the range [1,63], and the value of the D dimension must be in the range [1,255].
* pads
    - The padding order is [front, back, top, bottom, left, right].
    - Ascend 950PR&950DT products: the values of the D, H, and W dimensions must be in the range [0,2147483647].
    - Atlas A2 products and Atlas A3 products: the values of the D, H, and W dimensions must be in the range [0,255].
* dilations
    - The N and C dimensions must be 1.
    - Ascend 950PR&950DT products: the values of the D, H, and W dimensions must be in the range [1,2147483647].
    - Atlas A2 products and Atlas A3 products: the values of the H, W, and D dimensions must be in the range [1,255].
* Due to hardware resource limitations, the operator fails to execute in some parameter value combination scenarios. Analyze the log information and troubleshoot the problem. If the problem cannot be solved, click [Link](https://www.hiascend.com/support) to obtain technical support.
* Core-K split is an internal optimization of the operator. It introduces no new input constraints and does not change the valid combinations of parameters, data types, or data formats. Whether it takes effect is decided automatically by host-side tiling based on the chip model, tiling template, shape size, and resource budget. When the conditions are not met, the operator automatically falls back to the baseline path, so no caller-side adaptation is required.

## Core-K-Split Feature Description

### Purpose

The parallelism of dx is determined by the number of output blocks, `totalCnt`. When `totalCnt` is much smaller than the number of physical cores (36 AI Cores and 72 AI Vector units per card on DAV_3510), many cores stay idle ("under-subscription").

Core-K split divides the **reduction axis K along Cout** (not along `kH`/`kW`, which would break the im2col tap layout in L1). Each slice is computed by a different AI Core into an fp32 partial sum in the workspace, and the AIVs of the participating cores (two per core) then reduce the slices in a "**row-segment parallel + slice-ascending serial**" manner, cast the result, and write the `y` rows they own.

Invariants:

- The existing output-block partitioning (M / N / Batch / Din) is unchanged, and `baseM`/`baseN` are not reduced.
- The shape, dtype, format, and numeric meaning of `y` are unchanged.
- No attribute, input, or output is added, and there is no switch (host decides automatically).

### Activation Conditions (automatic, no user-facing switch)

Whether to split K is decided by host tiling at the end of `DoLibApiTiling()` through a sequence of gates. **All gates are ANDed**; if any gate fails, the operator falls back to "no split" (`enableCoreKSplit=0`) and takes the baseline path. The main gates are:

| Gate | Condition | Notes |
|------|-----------|-------|
| Chip | `npuArch == DAV_3510` and `shortSocVersion == ASCEND950` | Ascend 350, 960dt, and 960pr are explicitly excluded; products other than Ascend 950 never split |
| Template | Tiling key **101** only (`inner_product`: `isBasicBlockTiling=true`, `kernelSplitMode=0`) | Paths 96/97/98/99/100 do not participate |
| KB | No hit in the preset tiling snapshot (KB) | A KB hit always disables the split (conservative branch; KB entries carry no split-K configuration) |
| Feature exclusivity | Not `fullLoad`, not C04, not `kernel_split`, not Fuse SoC, not `localW`/`balancedM`; group mode is `ORIGIN`; `singleCoreDin == 1`; for `groups > 1`, both `cin % cinG == 0` and `cout % group == 0` | Mutually exclusive with existing parallel/load strategies or shape forms (vecTrans may coexist only when introduced by the splitK shortcut) |
| dtype / quantization | `y` is not INT8, FP8E4M3, or HIFLOAT8; `quantMode0 == 0` and `quantMode1 == 0` | The last step of a slice is a pure Cast that bypasses fixpipe quantization and vector scaling, so quantized paths never split |
| Class | **Class U (under-subscribed, whole round)**: `totalCnt ≤ coreNum/2`; **Class T (tail round)**: `r = totalCnt % coreNum ≠ 0`, `coreNum/r ≥ 2`, `R = totalCnt/coreNum < 7` | See "Class description" below |
| Slice validity | `Cout_g/c0 ≥ 2`, `kSplit ≥ 2`, `totalCnt × kSplit ≤ coreNum` | `c0 = 32B / sizeof(dtype)` (16 for 2-byte dtypes, 8 for 4-byte dtypes). The last condition prevents the reduction phase from being split into multiple waves that wait on each other |
| Accumulation length | `sliceK = sliceCout × kH × kW ≤ 32768` **and** `mode == U` | A slice carries the whole K axis itself, which replaces the accumulation-length cap of the in-core `kSegment`. Class T is therefore unreachable |
| Arithmetic intensity | `AI = macs / (aBytes + bBytes) ≥ 282 MAC/B` | `KSPLIT_AI_MIN`; `aBytes` (dy) includes the `kD×kH×kW` tap amplification (27× for 3×3×3). Splitting K does not replicate A/B and does not change HBM traffic, so bandwidth-bound shapes gain nothing |
| Cost model | `estGain ≥ 0.13` | Estimated from "compute + reduction transfer/instruction overhead + one barrier"; requires a reduction of at least 13% (10% target plus 3% margin) |
| Workspace | `wspK ≤ 64MB` **and** `sys + Wv + Ws' + wspK ≤ 256MB` | Two gates; exceeding either falls back to no split and **never shrinks `baseM`/`baseN`** |
| UB budget | The three reduction buffers total `chunkM × singleCoreCin × (8 + sizeof(DstType))` and must fit in the platform UB | Otherwise fall back to no split (host checks conservatively against the platform-reported UB using the same formula as the kernel) |

**Class description**:

- **Class U (under-subscribed, whole round)**: every output block is split along K, raising parallelism from `totalCnt` to `totalCnt × kSplit`; `blockIdx = b × kSplit + kIdx`.
- **Class T (tail round)**: the main rounds still compute the full K and are bit-identical to the baseline (tail blocks are no longer given to the first `r` cores as an extra round); the tail blocks are instead split along K across all cores. Because the accumulation-length gate requires `mode == U`, **Class T is currently unreachable** (in both the product build and the validation build).

> Note: on current hardware and current production shapes, `AI` is always below 282 MAC/B (measured candidates `AI ∈ [10.4, 128]`), so **no shape enters the split path in the product build**, which means no observable behavior change. See [Performance (O-7 Closure)](#performance-o-7-closure).

### Input/Output Contract

| Item | Conclusion |
|------|------------|
| Attributes / inputs / outputs | **Unchanged**. No new attribute, tensor, or mask |
| aclnn prototype | **Unchanged**; still the two-phase `aclnnConvolutionBackward` (see [Function Prototype](#function-prototype)) |
| dtype / format combinations | **Unchanged**; see the groups × dtype × format table under [Parameters](#parameters) |
| `y` semantics | **Unchanged**: shape, dtype, format, and numeric meaning (`∂L/∂x`) are the same as without the split |
| Workspace | When the split is active, a "K-slice partial-sum region" is appended after the existing partitions of the usr workspace, so the `workspaceSize` returned by `aclnnConvolutionBackwardGetWorkspaceSize` may grow accordingly; **when inactive, it is exactly the baseline value** |
| Caller adaptation | **None required**: allocate memory according to the returned `workspaceSize` |

### Precision Criteria

Splitting K changes the position and order of the reduction, so a split shape cannot be bit-identical to the non-split baseline. Numeric correctness is judged by the following two coexisting criteria; **failing either one fails the case**:

| Criterion | Definition | Notes |
|-----------|------------|-------|
| **P1 (authoritative, mandatory)** | Element-wise `abs(actual − golden) ≤ atol + rtol × abs(golden)`, with `matched_ratio ≥ 0.99` | `rtol` / `atol` (including ptol) are per-case actual values; when undeclared, the in-repo precision standard applies |
| **P2 (additional, stricter)** | `max_abs ≤ max(atol, 32 × ULP_dtype(max(abs(golden))))` | Magnitude-normalized: `ULP_dtype(v) = 2^(floor(log2(abs(v))) − m)`, with `m = 10(FP16) / 7(BF16) / 23(FP32)`; the `atol` term comes from the same source as P1 |

- **Without the split** (including all production shapes under the current product build): output is **byte-for-byte identical** to the baseline, so precision equals the baseline.
- Device-side precision evidence in this round covers FP16 / BF16 (including split cases in the validation build). FP32 is affected by the baseline `enableSplitK=1` defect and by the test harness fixing `cubeMathType` to hf32; its device-side evidence will be supplemented after the baseline defect is fixed and is outside the scope of this conclusion.

### Determinism Guarantee

The split path guarantees that **the same input with the same shape produces byte-for-byte identical output across runs** (verified with three consecutive launches in the same context and with repeated executions across processes). Mechanism-level guarantees:

| Layer | Guarantee | Basis |
|-------|-----------|-------|
| Partial sums | Each "(output block, K slice)" has exactly **one writer** (the AIC of that block); multiple accumulation steps inside a slice follow the program order of one core and never race across cores | The slice address is uniquely determined by `(block, kIdx)` |
| Reduction | The accumulation order of every output element is always `sliceIdx = 0,1,…,kSplit−1` (**slice-ascending serial**), a pure function of `kSplit`, **independent of lane, core, or arrival time**; no partner, no write-back | Single-round row-segment reduction |
| Barrier | Exactly **one** global readiness barrier in the reduction phase; no inter-round synchronization and no write-back afterwards | `coreKSplitRounds ≡ 1` (contract record only; the kernel does not consume it) |
| Final step | Every element of `y` has exactly **one writer** — the lane that owns its row segment — using a normal (non-atomic) store | Row segments are partitioned by `laneIdx` |
| Excluded patterns | There is **no** cross-core atomic accumulation; the only atomic add happens inside one core on **its own** slice (program order) | — |
| Non-split | Byte-for-byte identical to the baseline (bit-exact) | All new branches are bypassed when `enableCoreKSplit=0` |

### Workspace and Resources

- Layout: the usr workspace is laid out as `[vecTrans region Wv][splitK region Ws'][K-slice partial-sum region wspK]`. `wspK` follows the existing partitions, is 512B-aligned, and does not overlap them.
- Size: `sliceM = CeilAlign(singleCoreM, 8)`, `sliceBytes = CeilAlign(sliceM × singleCoreCin × 4, 512)`, and `wspK = number_of_slices × sliceBytes` (`totalCnt × kSplit` for Class U, `r × kSplit` for Class T).
- Two budget gates: `wspK ≤ 64MB` (constrains only the **new** region of this feature) and `sys + Wv + Ws' + wspK ≤ 256MB` (total usr workspace declaration limit of this operator). Exceeding either falls back to no split, and **`baseM`/`baseN` are never shrunk**.
- For Class U, the in-core `splitK` is forcibly disabled (`enableSplitK=0`, `kSegment=0`), so the old splitK region is not needed; `Wv`/`Ws'` are existing baseline partitions and are declared at their original sizes.
- UB: the reduction phase budgets three buffers at `8 + sizeof(DstType)` bytes per element (10B for FP16/BF16, 12B for FP32) — accumulator, current-slice staging, and post-cast staging. If they do not fit, the operator falls back.

### Internal Tiling-Data Additions (not externally visible)

The implementation relies on the tiling data as an internal host-to-kernel ABI; it is **not part of the external schema**. The proto and the dtype/format combinations registered for the binary are unchanged. Eight fields are appended after the baseline fields:

| Field | Type | Meaning |
|-------|------|---------|
| `enableCoreKSplit` | uint8 | 0 = no split (default) / 1 = split |
| `coreKSplitMode` | uint8 | 0 = off / 1 = U (whole round) / 2 = T (tail round) |
| `coreKSplitNum` | uint8 | Number of cooperating cores, `kSplit` (default 1) |
| `coreKSplitRounds` | uint8 | Barrier count of the reduction phase, always 1 (0 = no split; log-only, not consumed by the kernel) |
| `coreKSplitUsedCore` | uint32 | `blockDim` when active |
| `coreKSplitTailBlocks` | uint32 | Number of output blocks taking part in the reduction (`totalCnt` for U, `r` for T) |
| `coreKSplitSliceCout` | uint32 | Cout length of each slice (`c0`-aligned) |
| `coreKSplitWspOffset` | uint32 | Byte offset of the K-slice region within the usr workspace |

Byte layout (after rebasing onto the latest upstream master): upstream moved the polyphase dimension fields (`mDim/nDim/dDim/groupDim/singleCoreGroup/kValueSegment`) to the tail of the structure, so the baseline field payload ends at `[0, 280)`. The feature's `enableCoreKSplit` then lands at `offset 280`, the eight new fields occupy `[280, 300)`, and the trailing `reservedK[4]` fills `[300, 304)`, for a total structure size of **304B** (`304 % 8 == 0`).

### Performance (O-7 Closure)

The feature is closed under the "not applicable" clause of requirement O-7: **no current production shape passes the arithmetic-intensity gate (`AI ≥ 282 MAC/B`)**, so the "≥10% reduction for the target class" is not judged. Delivery is closed as "**mechanism landed + no regression (≤3%) + determinism met**".

| Item | Conclusion |
|------|------------|
| Product-build behavior | Every production shape is rejected by `ai-gate` (`enableCoreKSplit=0`), so the path equals the baseline |
| Regression vs. recorded baseline | All representative candidate shapes deviate by ≤3% (measured +0.01% / −0.18% / +2.91%, where +2.91% is against a same-snapshot constructed baseline; one more has no baseline and only records an A/B of 1.001×) |
| Split / non-split A/B | 0.996× – 1.001× (**recorded only, not an acceptance metric**) — these shapes are bandwidth-bound, and splitting K does not replicate A/B or change HBM traffic, so there is no gain |
| Reachability | A reachable shape requires a fundamental increase in arithmetic intensity (`AI ∝ Cin`) or a significant improvement in effective bandwidth/reuse; `KSPLIT_AI_MIN` and the cost model should then be re-evaluated |

> Note: the validation build (host-only setting of `KSPLIT_AI_MIN` to 0 with an unchanged kernel) is used **only for functional / precision / determinism evidence**. Its A/B numbers **must not be used for performance acceptance**.

### Known Limitations

| # | Limitation | Description and impact |
|---|------------|-----------------------|
| 1 | **Native defect of the baseline `enableSplitK=1` path** | Large-Cout shapes (for example the `Cout=4096`, `kSegment≈3632` family) may already exhibit an aicore exception (507015) or severe performance collapse on master, independently of this feature; a separate issue has been filed. This feature **neither fixes nor masks** the defect: it only forces `enableSplitK=0` when the split is active so as to avoid it, and behaves exactly like the baseline otherwise |
| 2 | **No reachable non-bandwidth-bound shape on current hardware** | The `AI` gate of 282 rejects every production candidate (`AI ≤ 128`), so the split is inactive in the product build and the performance gain is unreachable. This is a deliberate trade-off (avoiding a changed numeric path with no gain), not an implementation defect |
| 3 | **Class T (tail round) is unreachable on device** | The accumulation-length gate requires `mode == U`, so Class T is rejected in both the product and validation builds; the `t ≥ r` idle-lane boundary is covered only by host UT, with no device-side path |
| 4 | **FP32 device-side precision evidence pending** | Owing to the baseline defect and the test harness fixing hf32, no device-side FP32 split precision evidence was obtained in this round; it will be supplemented after the baseline defect is fixed |

### Troubleshooting (`[CoreKSplit]` Logs)

Split decisions and results are emitted through `OP_LOGD` with the common prefix `[CoreKSplit]`; use `grep CoreKSplit` to collect them all (DEBUG log level is required). When the split is enabled, one summary line is printed:

```
[CoreKSplit] enable=1 mode=<0|1|2> kSplit=<n> totalCnt=<n> r=<n> usedCore=<n> sliceCout=<n> wspBytes=<n> rounds=1 estGain=<x.xxxx> chunkM=<n> xfer=<n>
```

When it is not enabled, `enable=0` is printed together with the corresponding rejection reason. Common rejection logs and suggested actions:

| Log fragment | Meaning | Suggestion |
|--------------|---------|------------|
| `ai-gate reject: AI=<x> < 282.0 (a=… b=… bytes=… macs=…)` | Insufficient arithmetic intensity (most common) | Expected: this shape is bandwidth-bound, so the split has no gain. If the shape should be compute-bound, check `Cin`, `kD·kH·kW`, and the dtype byte width and report back |
| `reject=d7-gate1 wspK=<n>` | The new split region exceeds 64MB | Expected fallback; if really needed, evaluate reducing the per-block size (this changes the numeric path and is not enabled by default) |
| `enable=0 (gate2 rollback) total=<n>` | Total usr workspace declaration exceeds 256MB | Expected fallback; check whether large existing partitions such as `vecTrans`/`splitK` are also enabled |
| `reject=d1-kb-hit` | A preset tiling snapshot (KB) was hit | Expected (KB entries carry no split-K configuration) |
| `reject=d2-arch` / `reject=d2-soc` / `reject=d2-no-compileinfo` | Not DAV_3510 / not Ascend 950 / compile info unavailable | Check that the target chip matches the software package; non-950 products never split, which is expected |
| `reject=y-int8` / `reject=y-fp8/fp8e4m3` / `reject=quant enabled` | The output dtype or quantization configuration is out of scope | Expected; quantized paths do not support the split |
| `reject=d4-totalcnt0` | Zero output blocks (empty shape or invalid parameters) | Check `input_size`, `strides`, `pads`, `dilations`, and the `filter` shape |
| `reject=d4-ksplitreq=<n>` / `reject=d5-ksplit<2` | Tail round not splittable / fewer than 2 actual slices | Expected fallback (insufficient block count or Cout size) |
| `reject=d6-estgain=<x>` | The cost model estimates a reduction below 13% | Expected fallback (not enough compute to amortize reduction and barrier overhead) |
| `d5b reject: totalCnt=<n> × kSplit=<n> > coreNum=<n>` | Number of cooperating cores exceeds physical cores (defensive gate against multi-wave barrier deadlock) | Expected fallback; report it if it occurs frequently |
| `d5p reject: sliceK=<n> > 32768` | The per-slice accumulation length exceeds the cap | Expected fallback (this form is not supported on the split path) |
| `ub-budget reject: need=<n> > platformUb=<n>` | Reduction buffers exceed the platform UB | Expected fallback; check `Cin`/dtype and the platform-reported UB |
| `splitK disabled by coreK(v1.5): enableSplitK=0 useUbAccum=0 kSegment=0` | The split is active and in-core splitK is forcibly disabled | Informational; it indicates the split path has been entered |

Additional notes:

- Some exclusivity gates (`vecTrans` (non-splitK shortcut), `fullLoad`, C04, `kernel_split`, Fuse SoC, `localW`, small-kernel, `singleCoreDin != 1`, group divisibility, and `mode != U` for Class T) **print no rejection log** and return "no split" directly. During troubleshooting, if there is neither an `enable=1` line nor a matching reject line, re-evaluate these conditions gate by gate.
- If an aicore exception / error code 507015 occurs and the baseline tiling of that shape has `enableSplitK=1` (`kSegment > 0`), handle it per item 1 of [Known Limitations](#known-limitations): it is a baseline defect unrelated to the split.

## Return Values and Error Codes

Both phases return an `aclnnStatus` code:

| Return value | Meaning |
|--------------|---------|
| `ACLNN_SUCCESS` (0) | Success |
| `ACLNN_ERR_PARAM_NULLPTR` (161001) | Parameter validation error: an illegal nullptr is present |
| `ACLNN_ERR_PARAM_INVALID` (161002) | Parameter validation error, for example invalid shape / dtype / format / attribute values or values outside [Constraints](#constraints) |
| `ACLNN_ERR_RUNTIME_ERROR` (361001) | An internal NPU Runtime API call failed |
| `ACLNN_ERR_INNER_XXX` (561xxx) | Internal API exception |

For the full list of status codes and troubleshooting guidance, see [aclnn Return Codes](../../docs/zh/context/aclnn_return_code.md). The split is an internal strategy and **adds no error code**; its fallback does not produce an error.

## Invocation Description

| Invocation method  | Sample code  | Description                 |
| -----------  | ------------------- | ---------- |
| aclnn interface   | [test_aclnn_conv3d_backprop_input_v2](examples/test_aclnn_conv3d_backprop_input_v2.cpp)  | Invokes the Conv3DBackpropInputV2 operator through the [aclnnConvolutionBackward](../convolution_backward/docs/aclnnConvolutionBackward_en.md) interface |

## Example

The following is a minimal call skeleton (device/stream initialization and tensor data filling are omitted; the stream is assumed to be ready). For a complete compilable sample, see [test_aclnn_conv3d_backprop_input_v2](examples/test_aclnn_conv3d_backprop_input_v2.cpp):

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_convolution_backward.h"

// Create gradOutput / input / weight / gradInput aclTensors and biasSizes / strides / pads / dilations
// aclIntArrays as described in "Parameters".
// outputMask = {true, false, false} requests only gradInput (the y output of this operator).
bool outputMask[3] = {true, false, false};
aclBoolArray *outMask = aclCreateBoolArray(outputMask, 3);

uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;
aclnnStatus ret = aclnnConvolutionBackwardGetWorkspaceSize(
    gradOutput, input, weight,
    biasSizes, strides, pads, dilations,
    /*transposed=*/false, outputPadding, /*groups=*/1,
    outMask, /*cubeMathType=*/1,
    gradInput, /*gradWeight=*/nullptr, /*gradBias=*/nullptr,
    &workspaceSize, &executor);

// Allocate device memory using the returned workspaceSize
// (it may grow when the split is active; no special handling is needed).
void *workspaceAddr = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}

ret = aclnnConvolutionBackward(workspaceAddr, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
```

No extra settings are required for Core-K split: whether to split is decided inside the operator based on the chip model, tiling template, shape, and resource budget, and the behavior matches the baseline when the split is inactive.
