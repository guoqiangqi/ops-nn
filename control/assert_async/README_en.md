# AssertAsync

<!-- md-trans-meta sourceCommit=1c655dcd79f7aa4a4a10d66c09810576779a0c65 translatedAt=2026-11-03T12:54:39.448Z -->

## Product Support

| Product                                                      | Supported or Not |
| :----------------------------------------------------------- | :--------------: |
| <term>Ascend 950PR&950DT products</term>                     |        √         |
| <term>Atlas A3 products</term>                               |        ×         |
| <term>Atlas A2 products</term>                               |        ×         |
| <term>Atlas 200I/500 A2 inference products</term>            |        ×         |
| <term>Atlas inference products</term>                        |        ×         |
| <term>Atlas training products</term>                         |        ×         |

## Function Description

- Operator function: Asserts that the value of the input tensor `input_condition` (requires `numel == 1`) is non-zero. If the value is 0 (including bool `False`),
  the device prints the message specified by the attribute `assert_msg` and the operator execution fails; if the value is non-zero, the assertion passes directly. This operator has **no output tensor**,
  and its semantics align with PyTorch's `torch._assert_async` (including the `.msg` overload semantics).

- Decision criteria (bit-exact, no numerical computation):
  - Floating-point types (FLOAT16, FLOAT, DOUBLE, BFLOAT16) are determined by sign-bit masking: FLOAT uses `& 0x7FFFFFFF`, FLOAT16/BFLOAT16 use `& 0x7FFF`,
    and DOUBLE uses `& 0x7FFFFFFFFFFFFFFF`. Both `+0.0` and `-0.0` fail the assertion; `NaN`, `+inf`, and `-inf` pass.
  - Complex types (COMPLEX64, COMPLEX128): the assertion fails when the real and imaginary parts are both exactly 0 (including `-0.0` components); `NaN`/`±inf` components pass.
  - Integer and Boolean types are determined by all-zero bytes: `0` (including bool `False`) fails the assertion, and non-zero values (including `True`) pass.

- Failure path: In the kernel, the message is printed via `AscendC::printf`, and then `AscendC::Trap()` is called to interrupt the AI Core, causing the operator execution to fail;
  the failure status is propagated to the upper layer via stream synchronization (for example, `aclrtSynchronizeStream`). When the assertion passes, no message is printed and no output is produced.

## Parameters

| Parameter | Attr | Description | Data Type | Data Format |
|--------|--------------|------|---------|---------|
| input_condition | Input | Condition tensor to be asserted, which requires `numel == 1` (rank-0 or any shape that shrinks to a single element). A value of 0 (including bool `False`) fails the assertion. | BOOL, INT8, INT16, INT32, INT64, UINT8, FLOAT16, FLOAT, DOUBLE, BFLOAT16, COMPLEX64, COMPLEX128 | ND |
| assert_msg | Optional attribute | Message string printed when the assertion fails, defaulting to `""`. The available length is 254 bytes (the length must be less than 255; the buffer is 256 bytes, including the trailing `'\0'`); when the limit is exceeded, ACLNN_ERR_PARAM_INVALID (161002) is returned. | String | - |

> This operator has no output tensor.

## Supported Data Types

| Data Type | Description |
|----------|------|
| BOOL | `False` fails the assertion; `True` passes. |
| INT8, INT16, INT32, INT64 | A value of 0 fails the assertion. |
| UINT8 | A value of 0 fails the assertion. |
| FLOAT16, FLOAT, DOUBLE, BFLOAT16 | An exact 0.0 (including `-0.0`) fails the assertion; `NaN` and `±inf` pass. |
| COMPLEX64, COMPLEX128 | The assertion fails when the real and imaginary parts are both exactly 0 (including `-0.0` components); `NaN`/`±inf` components pass. |

## Constraints

- The input `input_condition` must be a single element (`numel == 1`); non-single-element inputs (including empty tensors) are rejected by `aclnnAssertAsyncGetWorkspaceSize` with `ACLNN_ERR_PARAM_INVALID`(161002).
- The dtype of the input `input_condition` must be within the supported set listed above; other types (such as STRING, INT4, and UINT16) are rejected by `aclnnAssertAsyncGetWorkspaceSize` with `ACLNN_ERR_PARAM_INVALID`(161002).
- The available length limit of the attribute `assert_msg` is 254 bytes (the length must be less than 255; the buffer `ASSERT_ASYNC_MAX_MSG_LEN = 256` bytes, including the trailing `'\0'`); messages longer than 255 bytes are rejected at the aclnn layer with ACLNN_ERR_PARAM_INVALID (161002) and are not truncated.
- This operator has no output tensor and involves no floating-point computation; the decision is bit-exact by behavior, so the floating-point tolerance (atol/rtol) precision standard for output tensors does not apply.
- Assertion failure occurs inside the device-side kernel; the operator failure must be observed through stream synchronization.
- This operator supports only the direct aclnn API invocation path and does not support dynamic graph (dynamic shape) scenarios.
- Only <term>Ascend 950PR&950DT products</term> (arch35 / `dav_c310`) are supported.

## Return Values (Error Codes)

- Return values of `aclnnAssertAsyncGetWorkspaceSize` (`aclnnStatus`):

| Return Value | Error Code | Description |
|--------|--------|------|
| ACLNN_SUCCESS | 0 | Success. |
| ACLNN_ERR_PARAM_INVALID | 161002 | `input_condition` is a null pointer, `numel != 1`, or the dtype is not within the supported range. |
| ACLNN_ERR_INNER_CREATE_EXECUTOR | 561101 | Failed to create the `aclOpExecutor` internally. |
| ACLNN_ERR_INNER_NULLPTR | 561103 | The internal contiguous conversion (`l0op::Contiguous`) returned null. |

- Return value of `aclnnAssertAsync`: `aclnnStatus`; `ACLNN_SUCCESS` on success; on assertion failure, the failure is returned via stream synchronization.
  For details about return codes, see [aclnn Return Codes](../../docs/en/context/aclnn_return_code.md).

## Invocation

| Invocation Mode | Invocation Example | Description |
|--------------|------------------------------------------------------------------------|----------------------------------------------------------------|
| aclnn invocation | [test_aclnn_assert_async](./examples/arch35/test_aclnn_assert_async.cpp) | Invokes the AssertAsync operator through the [aclnnAssertAsync](./docs/aclnnAssertAsync_en.md) API. |

## Supported Chips

- <term>Ascend 950PR&950DT products</term> (`dav_c310`, NpuArch = 3510 / arch35).
