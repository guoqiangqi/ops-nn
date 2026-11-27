# aclnn Return Codes

When calling the aclnn APIs, common return codes are shown in **Table 1**.

For abnormal status codes, you can call `aclGetRecentErrMsg` (refer to the [Runtime API Reference](https://hiascend.com/document/redirect/CannCommunityRuntimeApi)) to retrieve error details. Troubleshoot according to the error prompt or contact technical support.

**Table 1** Return Status Codes

表格

| Status Code Name | Status Code Value | Status Code Description |
| --- | --- | --- |
| ACLNN_SUCCESS | 0 | Success. |
| ACLNN_ERR_PARAM_NULLPTR | 161001 | Parameter validation error: an illegal nullptr exists in the parameters. |
| ACLNN_ERR_PARAM_INVALID | 161002 | Parameter validation error. For example, the two input data types do not satisfy the input type derivation relationship. |
| ACLNN_ERR_RUNTIME_ERROR | 361001 | Exception occurred when the API internally invokes NPU Runtime interfaces. |
| ACLNN_ERR_INNER_XXX | 561xxx | Internal exception occurred inside the API. |

Descriptions for `ACLNN_ERR_INNER_XXX` codes are listed in **Table 2**.

**Table 2** Exception Status Codes

表格

| Status Code Name | Status Code Value | Status Code Description |
| --- | --- | --- |
| ACLNN_ERR_INNER | 561000 | Internal exception: an internal error occurred in the API. |
| ACLNN_ERR_INNER_INFERSHAPE_ERROR | 561001 | Internal exception: error during output shape inference inside the API. |
| ACLNN_ERR_INNER_TILING_ERROR | 561002 | Internal exception: error during NPU kernel tiling inside the API. |
| ACLNN_ERR_INNER_FIND_KERNEL_ERROR | 561003 | Internal exception: failed to find the NPU kernel inside the API (possible cause: operator binary package not installed). |
| ACLNN_ERR_INNER_CREATE_EXECUTOR | 561101 | Internal exception: failed to create aclOpExecutor inside the API (possible cause: OS exception). |
| ACLNN_ERR_INNER_NOT_TRANS_EXECUTOR | 561102 | Internal exception: `uniqueExecutor ReleaseTo` was not invoked inside the API. |
| ACLNN_ERR_INNER_NULLPTR | 561103 | Internal exception: unexpected nullptr encountered inside the aclnn API. |
| ACLNN_ERR_INNER_WRONG_ATTR_INFO_SIZE | 561104 | Internal exception: abnormal number of operator attributes inside the aclnn API. |
| ACLNN_ERR_INNER_KEY_CONFILICT (Deprecated) | 561105 | **Deprecated. Use the latest ACLNN_ERR_INNER_KEY_CONFLICT instead.** |
| ACLNN_ERR_INNER_KEY_CONFLICT | 561105 | Internal exception: hash key conflict during kernel matching inside the aclnn API. |
| ACLNN_ERR_INNER_INVALID_IMPL_MODE | 561106 | Internal exception: invalid implementation mode parameter for the operator inside the aclnn API. |
| ACLNN_ERR_INNER_OPP_PATH_NOT_FOUND | 561107 | Internal exception: the required environment variable `ASCEND_OPP_PATH` was not detected inside the aclnn API. |
| ACLNN_ERR_INNER_LOAD_JSON_FAILED | 561108 | Internal exception: failed to load the operator information JSON file from the operator kernel library inside the aclnn API. |
| ACLNN_ERR_INNER_JSON_VALUE_NOT_FOUND | 561109 | Internal exception: failed to read a specified field from the operator information JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_JSON_FORMAT_INVALID | 561110 | Internal exception: invalid format value defined in the operator information JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_JSON_DTYPE_INVALID | 561111 | Internal exception: invalid dtype value defined in the operator information JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_OPP_KERNEL_PKG_NOT_FOUND | 561112 | Internal exception: the operator binary kernel library was not loaded inside the aclnn API. |
| ACLNN_ERR_INNER_OP_FILE_INVALID | 561113 | Internal exception: error occurred while parsing fields from the operator JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_ATTR_NUM_OUT_OF_BOUND | 561114 | Internal exception: the actual number of operator attributes exceeds the count defined in the operator information JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_ATTR_LEN_NOT_ENOUGH | 561115 | Internal exception: the actual number of operator attributes is less than the count defined in the operator information JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_INPUT_NUM_IN_JSON_TOO_LARGE | 561116 | Internal exception: the number of operator inputs defined in JSON exceeds the limit of 32 inside the aclnn API. |
| ACLNN_ERR_INNER_INPUT_JSON_IS_NULL | 561117 | Internal exception: missing description in the operator information JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_STATIC_WORKSPACE_INVALID | 561118 | Internal exception: error parsing workspace information in the static binary JSON file inside the aclnn API. |
| ACLNN_ERR_INNER_STATIC_BLOCK_DIM_INVALID | 561119 | Internal exception: error parsing core usage information in the static binary JSON file inside the aclnn API. |