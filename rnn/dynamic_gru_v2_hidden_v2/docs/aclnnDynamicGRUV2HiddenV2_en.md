# aclnnDynamicGRUV2HiddenV2

<!-- md-trans-meta sourceCommit=unknown translatedAt=2026-11-26T08:30:00Z -->

## Applicable Products

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT products</term>: Not supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 products</term>: Supported
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2 products</term>: Supported
<!-- end id3 -->
<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->
<!-- npu="310p" id5 -->
- <term>Atlas inference products</term>: Not supported
<!-- end id5 -->
<!-- npu="910" id6 -->
- <term>Atlas training products</term>: Not supported
<!-- end id6 -->

## Function

- Description: Computes the hidden half of DynamicGRUV2. The caller has already pre-computed the input-side gates
  `x_weight_input = x·W_ih + b_ih`; this operator recurses over the time dimension and only computes the hidden
  contribution `W_hn·h_{t-1} + b_hn`, the three gates and the new hidden state. The whole pipeline supports FLOAT32.
- Formula: When `gate_order="zrh"`, the last dimension of `x_weight_input` is split into `[z, r, n]`; when
  `gate_order="rzh"`, it is split into `[r, z, n]`:

  $$
  zg = \sigma(xw_z + W_{hn,z} h + b_z)
  $$

  $$
  rg = \sigma(xw_r + W_{hn,r} h + b_r)
  $$

  $$
  hn = W_{hn,n} h + b_n
  $$

  $$
  ng = \tanh(xw_n + rg \cdot hn)
  $$

  $$
  h_t = ng + zg \cdot (h - ng)
  $$

  Where:
  - $\sigma$ is the sigmoid activation function.
  - $h$ is the previous hidden state (taken from `init_h` on the first step; defaults to zero).
  - The `hidden_new` output is $hn$.

## Function Prototype

Each operator uses a [two-phase API](../../../docs/en/context/two_phase_api.md). You must first call
"aclnnDynamicGRUV2HiddenV2GetWorkspaceSize" to obtain the workspace size required for the computation and the
executor containing the computation flow, and then call "aclnnDynamicGRUV2HiddenV2" to perform the computation.

```cpp
aclnnStatus aclnnDynamicGRUV2HiddenV2GetWorkspaceSize(
  const aclTensor *xWeightInput,
  const aclTensor *weightHidden,
  const aclTensor *biasHiddenOptional,
  const aclTensor *seqLengthOptional,
  const aclTensor *initHOptional,
  const char      *direction,
  int64_t          cellDepth,
  double           keepProb,
  double           cellClip,
  int64_t          numProj,
  bool             timeMajor,
  const char      *activation,
  const char      *gateOrder,
  bool             resetAfter,
  bool             isTraining,
  aclTensor       *yOut,
  aclTensor       *outputHOut,
  aclTensor       *updateOut,
  aclTensor       *resetOut,
  aclTensor       *newOut,
  aclTensor       *hiddenNewOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```cpp
aclnnStatus aclnnDynamicGRUV2HiddenV2(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

## aclnnDynamicGRUV2HiddenV2GetWorkspaceSize

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1576px"><colgroup>
  <col style="width: 170px">
  <col style="width: 170px">
  <col style="width: 200px">
  <col style="width: 200px">
  <col style="width: 150px">
  <col style="width: 170px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
      <th>Data Type</th>
      <th>Format</th>
      <th>Shape</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>xWeightInput</td>
      <td>Input</td>
      <td>Input-side gate pre-activations.</td>
      <td>FLOAT32</td>
      <td>ND</td>
      <td>(T, B, 3H)</td>
    </tr>
    <tr>
      <td>weightHidden</td>
      <td>Input</td>
      <td>Hidden weight in K×N layout.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(H, 3H)</td>
    </tr>
    <tr>
      <td>biasHiddenOptional</td>
      <td>Input</td>
      <td>Hidden bias. A null pointer means no bias (equivalent to all zeros).</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(3H,)</td>
    </tr>
    <tr>
      <td>seqLengthOptional</td>
      <td>Input</td>
      <td>Variable sequence lengths. A null pointer means fixed-length sequences.</td>
      <td>INT32, FLOAT16</td>
      <td>ND</td>
      <td>(B,)</td>
    </tr>
    <tr>
      <td>initHOptional</td>
      <td>Input</td>
      <td>Initial hidden state. A null pointer means a zero initial state.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(1, B, H) or (B, H)</td>
    </tr>
    <tr>
      <td>direction</td>
      <td>Attribute</td>
      <td>"UNIDIRECTIONAL" or "REDIRECTIONAL".</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cellDepth</td>
      <td>Attribute</td>
      <td>Must be 1.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>keepProb</td>
      <td>Attribute</td>
      <td>Must be 1.0.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>cellClip</td>
      <td>Attribute</td>
      <td>Must be -1.0.</td>
      <td>DOUBLE</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>numProj</td>
      <td>Attribute</td>
      <td>Must be 0.</td>
      <td>INT64</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>timeMajor</td>
      <td>Attribute</td>
      <td>Must be true.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>activation</td>
      <td>Attribute</td>
      <td>Only "tanh" is supported.</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>gateOrder</td>
      <td>Attribute</td>
      <td>"zrh" or "rzh".</td>
      <td>STRING</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>resetAfter</td>
      <td>Attribute</td>
      <td>Must be true.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>isTraining</td>
      <td>Attribute</td>
      <td>Training mode. When false, the four gate outputs are not written.</td>
      <td>BOOL</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>yOut</td>
      <td>Output</td>
      <td>Hidden state of every time step.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>outputHOut</td>
      <td>Output</td>
      <td>Same as yOut.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>updateOut</td>
      <td>Output</td>
      <td>Update gate zg. Not written when isTraining=false.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>resetOut</td>
      <td>Output</td>
      <td>Reset gate rg. Not written when isTraining=false.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>newOut</td>
      <td>Output</td>
      <td>Candidate ng. Not written when isTraining=false.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>hiddenNewOut</td>
      <td>Output</td>
      <td>Hidden new gate hn. Not written when isTraining=false.</td>
      <td>FLOAT32, FLOAT16</td>
      <td>ND</td>
      <td>(T, B, H)</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Output</td>
      <td>Returns the workspace size to be allocated on the Device side.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Output</td>
      <td>Returns the op executor containing the operator computation flow.</td>
      <td>-</td>
      <td>-</td>
      <td>-</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

  The first phase validates the input parameters and reports errors in the following scenarios:

  <table style="undefined;table-layout: fixed; width: 1226px"><colgroup>
  <col style="width: 350px">
  <col style="width: 110px">
  <col style="width: 766px">
  </colgroup>
  <thead>
    <tr>
      <th>Return Code</th>
      <th>Error Code</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>ACLNN_ERR_PARAM_NULLPTR</td>
      <td>161001</td>
      <td>A required parameter is a null pointer.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_PARAM_INVALID</td>
      <td>161002</td>
      <td>The data type, rank, shape or attribute value of a parameter is out of the supported range.</td>
    </tr>
    <tr>
      <td>ACLNN_ERR_INNER_NULLPTR</td>
      <td>561103</td>
      <td>The internal executor failed to be created, or the lower-layer launcher returned a non-success status.</td>
    </tr>
  </tbody>
  </table>

## aclnnDynamicGRUV2HiddenV2

- **Parameters**

  <table style="undefined;table-layout: fixed; width: 1000px"><colgroup>
  <col style="width: 220px">
  <col style="width: 110px">
  <col style="width: 670px">
  </colgroup>
  <thead>
    <tr>
      <th>Parameter</th>
      <th>Input/Output</th>
      <th>Description</th>
    </tr></thead>
  <tbody>
    <tr>
      <td>workspace</td>
      <td>Input</td>
      <td>Address of the workspace memory allocated on the Device side.</td>
    </tr>
    <tr>
      <td>workspaceSize</td>
      <td>Input</td>
      <td>Workspace size allocated on the Device side. It must be consistent with the value returned by the first phase.</td>
    </tr>
    <tr>
      <td>executor</td>
      <td>Input</td>
      <td>Op executor containing the operator computation flow.</td>
    </tr>
    <tr>
      <td>stream</td>
      <td>Input</td>
      <td>Stream on which the task is executed.</td>
    </tr>
  </tbody>
  </table>

- **Return Value**

  aclnnStatus: return status code. For details, see [aclnn Return Codes](../../../docs/en/context/aclnn_return_code.md).

## Constraints

- `xWeightInput` is always FLOAT32. When `weightHidden` is FLOAT32, bias/init_h/outputs are also FLOAT32; when it is
  FLOAT16, they are FLOAT16 as well (FLOAT16 is computed in FP32 intermediate precision and rounded back).
- `seqLengthOptional` accepts either an INT32 length table or a FLOAT16 element-wise mask whose shape matches the
  outputs, independent of the compute dtype. The op def declares 4 instance combinations: FLOAT32/FLOAT16 compute ×
  INT32 table/FLOAT16 mask.
- `direction=BIDIRECTIONAL` is not supported; split it into two calls with `UNIDIRECTIONAL` and `REDIRECTIONAL`.
- `cellDepth=1`, `keepProb=1.0`, `cellClip=-1.0`, `numProj=0`, `timeMajor=true`, `activation="tanh"`, `resetAfter=true`.
- `T`, `B` and `H` must be positive.

## Example

The following sample code is for reference only. For details about compilation and execution, see
[Compile and Run Samples](../../../docs/en/context/compile_and_run_sample.md).

```cpp
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "aclnnop/aclnn_dynamic_gru_v2_hidden_v2.h"

int main()
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtCreateStream(&stream);

    // Parameters are for illustration only: T=4, B=2, H=8
    int64_t T = 4, B = 2, H = 8;
    // ... build aclTensor objects (omitted; see examples/test_aclnn_dynamic_gru_v2_hidden_v2.cpp) ...

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnDynamicGRUV2HiddenV2GetWorkspaceSize(xw, w, bias, seq, initH, "UNIDIRECTIONAL", 1, 1.0, -1.0, 0, true,
                                              "tanh", "zrh", true, true, y, oh, upd, rst, nw, hn, &workspaceSize,
                                              &executor);
    void* workspace = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    aclnnDynamicGRUV2HiddenV2(workspace, workspaceSize, executor, stream);
    aclrtSynchronizeStream(stream);

    aclrtFree(workspace);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return 0;
}
```
