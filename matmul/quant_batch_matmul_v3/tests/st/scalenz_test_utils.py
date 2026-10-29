"""Parameter-rejection classification for the ScaleNZ system tests."""

import re


ACLNN_ERR_PARAM_INVALID = 161002
TORCH_WEIGHT_NZ_GUARD = (
    "ScaleNZ requires x2 in WeightNZ format; ND x2 is not supported."
)


class AclnnInputRejected(RuntimeError):
    """GetWorkspaceSize rejected an input, before allocation/capture/execution."""

    def __init__(self, api_name, status):
        self.api_name = api_name
        self.status = status
        super().__init__(f"{api_name}GetWorkspaceSize rejected input: {status}")


def is_input_rejection(error, allow_weight_guard=False):
    """Accept known parameter checks; execution and precision errors must fail."""
    if isinstance(error, AclnnInputRejected):
        return error.status == ACLNN_ERR_PARAM_INVALID
    if not isinstance(error, RuntimeError):
        return False
    message = str(error)
    if allow_weight_guard and TORCH_WEIGHT_NZ_GUARD in message:
        return True
    # Torch wraps both query and execution failures in RuntimeError. Require
    # the invalid-parameter code and a diagnostic naming the workspace query.
    for api_name in ("aclnnQuantMatmulWeightNz", "aclnnQuantMatmulV5"):
        if f"{api_name}GetWorkspaceSize" in message and re.search(
            rf"call {api_name} failed, error code is {ACLNN_ERR_PARAM_INVALID}\b",
            message,
        ):
            return True
    return False
