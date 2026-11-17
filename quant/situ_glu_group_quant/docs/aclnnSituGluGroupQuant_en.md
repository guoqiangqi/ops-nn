# aclnnSituGluGroupQuant

## Product Support

<!-- npu="950" id1 -->

- <term>Ascend 950PR&950DT series products</term>: Supported

<!-- end id1 -->

<!-- npu="A3" id2 -->

- <term>Atlas A3 series products</term>: Not supported

<!-- end id2 -->

<!-- npu="910b" id3 -->

- <term>Atlas A2 series products</term>: Not supported

<!-- end id3 -->

<!-- npu="310b" id4 -->

- <term>Atlas 200I/500 A2 inference products</term>: Not supported

<!-- end id4 -->

<!-- npu="310p" id5 -->

- <term>Atlas inference series products</term>: Not supported

<!-- end id5 -->

<!-- npu="910" id6 -->

- <term>Atlas training series products</term>: Not supported

<!-- end id6 -->

## Function Description

- Interface function: for MoE grouped scenarios, fuses the sparse SiTU gated activation with MXFP8 (e4m3fn, blocksize=32) tail-axis dynamic quantization. The last dimension of the input tensor x concatenates the gate/up halves (2\*EPR); the activation result stays on-chip and is never written back to GM, and is then quantized per the MX algorithm into y(FLOAT8_E4M3FN) + y_scale(FLOAT8_E8M0).
- Formulas:

  Let $h = x.shape[-1] // 2$. Split x according to the input parameter activateLeft:

  - When activateLeft is true: $gate = x[:, :h], \quad up = x[:, h:]$
  - When activateLeft is false: $gate = x[:, h:], \quad up = x[:, :h]$

  SiTU activation (computed in the fp32 domain with a single exit rounding):

  $$
  g = \beta \cdot \tanh\left(\frac{gate}{\beta}\right) \cdot \frac{1}{1+e^{-gate}}, \qquad
  u = linearBeta \cdot \tanh\left(\frac{up}{linearBeta}\right) \quad (linearBeta > 0)
  $$

  When linearBeta <= 0 the up-branch tanh soft-clamp is disabled and u = up (passthrough).

  $$
  act = g \times u
  $$

  When the optional input weight is present, the per-row scaling applies: $act = fp32(act) \times w[row]$.

  MXFP8 quantization: along axis (currently only -1), every 32 elements form one group; the FLOAT8_E8M0 scale factor s is derived from the exponent field of the group's maximum absolute value Amax (OCP MX semantics); each element of the group is divided by s, rounded according to roundMode, and saturated into the FLOAT8_E4M3FN range to produce y. A group whose Amax is NaN is zeroed as a whole (y=+0, y_scale=0); Inf keeps its sign.

- Grouping semantics: the i-th element of the optional input groupIndex is the number of token rows assigned to expert i (count mode); the kernel accumulates the elements to obtain validRows = min(sum(groupIndex), totalRows), processes only the first validRows rows, and leaves the remaining padding rows unwritten; when groupIndex is not passed, whole-tensor mode applies (all rows are processed).

## Function Prototype

Each operator uses a [two-phase interface](../../../docs/en/context/two_phase_api.md): call the "aclnnSituGluGroupQuantGetWorkspaceSize" interface first to obtain the required workspace size and the executor that contains the operator computation flow, then call the "aclnnSituGluGroupQuant" interface to execute the computation.

```cpp
aclnnStatus aclnnSituGluGroupQuantGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *groupIndex,
    double beta,
    double linearBeta,
    bool activateLeft,
    int64_t axis,
    int64_t quantMode,
    int64_t dstType,
    double dstTypeMax,
    const char *roundMode,
    int64_t groupListType,
    const aclTensor *yOut,
    const aclTensor *yScaleOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
```

```cpp
aclnnStatus aclnnSituGluGroupQuant(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
```

## aclnnSituGluGroupQuantGetWorkspaceSize

- **Parameter Description**

  <table style="undefined;table-layout: fixed; width: 1550px"><colgroup>
  <col style="width: 160px">
  <col style="width: 90px">
  <col style="width: 260px">
  <col style="width: 330px">
  <col style="width: 140px">
  <col style="width: 80px">
  <col style="width: 100px">
  <col style="width: 120px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Usage</th>
      <th>Data Type</th>
      <th>Format</th>
      <th>Dim(shape)</th>
      <th>Non-contiguous Tensor</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>x（aclTensor*）</td>
      <td>Input</td>
      <td>Data to be activated and quantized; the last dimension concatenates the gate/up halves.</td>
      <td><ul><li>The last dimension must be a positive even number.</li><li>EPR = lastDim/2 must be a multiple of 32 within [128, 3072] (enforced by tiling validation).</li><li>A zero-size leading dim degenerates to 0-row computation and is not rejected.</li></ul></td>
      <td>FLOAT16, BFLOAT16</td>
      <td>ND</td>
      <td>1-25</td>
      <td>√ (auto-contiguous)</td>
    </tr>
    <tr>
      <td>weight（aclTensor*）</td>
      <td>Input</td>
      <td>Optional input. Per-token (row) scale factor indexed by the global row number; when present, the activation result is scaled per row in the fp32 domain before quantization.</td>
      <td><ul><li>Pass nullptr to skip scaling.</li><li>The element count must equal the flattened total row count of x (enforced by tiling validation).</li></ul></td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>groupIndex（aclTensor*）</td>
      <td>Input</td>
      <td>Optional input. Number of token rows assigned to each expert (count mode).</td>
      <td><ul><li>Pass nullptr for whole-tensor mode (all rows processed).</li><li>When present, grouped semantics apply: validRows = min(sum, totalRows); padding rows are not written out.</li><li>groupListType must be 1.</li></ul></td>
      <td>INT64</td>
      <td>ND</td>
      <td>1</td>
      <td>×</td>
    </tr>
    <tr>
      <td>beta（double）</td>
      <td>Input</td>
      <td>SiTU activation parameter of the gate branch.</td>
      <td>Must be greater than 0; default 1.0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>linearBeta（double）</td>
      <td>Input</td>
      <td>Soft-clamp threshold of the up branch.</td>
      <td>&lt;=0 disables the soft-clamp (up passthrough); >0 enables it (up clamped to ±linearBeta). Default 0.0 (disabled).</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activateLeft（bool）</td>
      <td>Input</td>
      <td>gate/up direction selection.</td>
      <td>true: gate takes the first half of x; false (default): gate takes the second half.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>axis（int64_t）</td>
      <td>Input</td>
      <td>Quantization axis.</td>
      <td>Currently only -1 (the tail axis) is supported; default -1.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>quantMode（int64_t）</td>
      <td>Input</td>
      <td>Quantization mode.</td>
      <td>Currently only 0 (MX quantization) is supported; default 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstType（int64_t）</td>
      <td>Input</td>
      <td>Target quantized data type.</td>
      <td>Currently only 36 (FLOAT8_E4M3FN) is supported; default 36.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>dstTypeMax（double）</td>
      <td>Input</td>
      <td>Numeric upper bound of the target data type.</td>
      <td>Must be >= 0; currently not used in computation; default 0.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>roundMode（char*）</td>
      <td>Input</td>
      <td>Rounding mode.</td>
      <td>Currently only "rint" is supported; default "rint".</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>groupListType（int64_t）</td>
      <td>Input</td>
      <td>Semantic mode of groupIndex.</td>
      <td>Currently must be explicitly set to 1 (count mode); 0 (cumsum reserved mode) is rejected.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut（aclTensor*）</td>
      <td>Output</td>
      <td>Quantized result.</td>
      <td>shape = x.shape[:-1] + [EPR].</td>
      <td>FLOAT8_E4M3FN</td>
      <td>ND</td>
      <td>1-25</td>
      <td>×</td>
    </tr>
    <tr>
      <td>yScaleOut（aclTensor*）</td>
      <td>Output</td>
      <td>MX quantization scale factor.</td>
      <td>shape = x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2].</td>
      <td>FLOAT8_E8M0</td>
      <td>ND</td>
      <td>2-25</td>
      <td>×</td>
    </tr>
    <tr>
      <td>workspaceSize（uint64_t*）</td>
      <td>Output</td>
      <td>Returns the workspace size.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor（aclOpExecutor**）</td>
      <td>Output</td>
      <td>Returns the op executor that contains the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody></table>

- **Return Value**

  aclnnStatus: returns the status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## aclnnSituGluGroupQuant

- **Parameter Description**

  <table style="undefined;table-layout: fixed; width: 1100px"><colgroup>
  <col style="width: 200px">
  <col style="width: 130px">
  <col style="width: 770px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Device-side workspace memory address.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Device-side workspace size, obtained by the first-phase interface aclnnSituGluGroupQuantGetWorkspaceSize.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>op executor that contains the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream for the execution task.</td>
    </tr>
  </tbody></table>

- **Return Value**

  aclnnStatus: returns the status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- x.shape[-1] must be a positive even number; EPR = x.shape[-1] / 2 must be a multiple of 32 within [128, 3072] (out-of-range inputs correspond to known defects of the original operator: EPR &lt; 128 silently loses y_scale, EPR % 32 != 0 leaves tail-group garbage; both are rejected by tiling validation).
- beta > 0. linearBeta <= 0 disables the soft-clamp (up passthrough), > 0 enables it; any value is legal.
- axis currently supports only -1; quantMode only 0; dstType only 36 (FLOAT8_E4M3FN); roundMode only "rint"; groupListType must be explicitly set to 1. Invalid values are all rejected by validation.
- When weight is present, its element count must equal the flattened total row count of x; otherwise it is rejected.
- x supports rank >= 1 (framework cap 25 dims); empty tensors are not rejected (a zero-size leading dim degenerates to 0-row computation).
- Determinism: aclnnSituGluGroupQuant is deterministic by default.

## Example

The following is sample code (for the complete project, see [test_aclnn_situ_glu_group_quant](../examples/arch35/test_aclnn_situ_glu_group_quant.cpp)). It is for reference only; for compilation and execution details, see [Compiling and Running Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include "acl/acl.h"
#include "aclnnop/aclnn_situ_glu_group_quant.h"

// 1. Build inputs: x [M, 2*EPR] (gate/up concatenated), optional groupIndex (expert row counts, INT64)
// 2. Two-phase invocation:
uint64_t workspaceSize = 0;
aclOpExecutor *executor = nullptr;

// Pass nullptr for unused optional inputs:
//   weight (no scaling) / groupIndex (whole-tensor mode)
aclnnStatus ret = aclnnSituGluGroupQuantGetWorkspaceSize(
    x, nullptr, groupIndex, /*beta*/1.0, /*linearBeta*/1.0,
    /*activateLeft*/false, /*axis*/-1, /*quantMode*/0, /*dstType*/36,
    /*dstTypeMax*/0.0, /*roundMode*/"rint", /*groupListType*/1,
    y, yScale, &workspaceSize, &executor);
// After checking ret == ACL_SUCCESS, allocate the workspace and invoke the second phase
void *workspace = nullptr;
if (workspaceSize > 0) {
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
}
ret = aclnnSituGluGroupQuant(workspace, workspaceSize, executor, stream);
```
