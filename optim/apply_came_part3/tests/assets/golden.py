# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK and competitor references for ApplyCamePart3.

The reference calculation is expressed with PyTorch tensor operators. NumPy is
used only at the TTK input/output boundary.
"""

import numpy as np


__golden__ = {
    "kernel": {"apply_came_part3": "apply_came_part3_golden"},
    "aclnn": {"aclnnApplyCamePart3": "apply_came_part3_golden"},
}
__spec__ = {
    "apply_came_part3": "ApplyCamePart3TestSpec",
    "aclnnApplyCamePart3": "ApplyCamePart3AclnnTestSpec",
}


def _numeric_array(value):
    """Decode the void representation used by TTK for bfloat16 arrays."""
    import torch

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.to(torch.float32)
        return tensor.numpy()
    value = np.asarray(value)
    if value.dtype.kind == "V" and value.dtype.itemsize == 2:
        import ml_dtypes

        return value.view(ml_dtypes.bfloat16).astype(np.float32)
    return value


def _to_torch(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous()
    return torch.from_numpy(np.ascontiguousarray(_numeric_array(value)))


def _reference_tensor(value):
    """Keep promoted FP64 inputs while flooring half inputs to FP32."""
    import torch

    tensor = _to_torch(value)
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.to(torch.float32)
    return tensor


def _cast_moment_output(value, source):
    """Convert a torch FP32 moment result back to the TTK input dtype."""
    import torch

    if isinstance(source, torch.Tensor):
        return value.detach().cpu().to(source.dtype)
    array = value.detach().cpu().numpy()
    source = np.asarray(source)
    if source.dtype.kind == "V" and source.dtype.itemsize == 2:
        import ml_dtypes

        return array.astype(ml_dtypes.bfloat16).view(source.dtype)
    return array.astype(source.dtype, copy=False)


def apply_came_part3_golden(
    u,
    m,
    eps,
    beta1,
    clip_threshold,
    sum_square_u,
    global_shape=None,
    *aclnn_tail,
    use_first_moment=False,
    **kwargs,
):
    """Return ``[m, sum_u_r, sum_u_c, sum_u_rc]`` for TTK inputs.

    The scalar clipping branch deliberately mirrors the A2 kernel: ``scale``
    replaces 1 only when ``scale > 1``. In particular, ``0/0`` leaves the
    clipping divisor at 1, while a positive value divided by zero produces an
    infinite divisor and therefore an inverse clipping factor of 0.
    """
    if aclnn_tail:
        if len(aclnn_tail) == 5:
            # Auto-generated ACLNN metadata exposes four output placeholders
            # after the positional attribute to the custom golden callback.
            use_first_moment = aclnn_tail[0]
        elif len(aclnn_tail) == 1:
            use_first_moment = aclnn_tail[0]
        else:
            raise TypeError(
                f"unexpected ACLNN callback tail of length {len(aclnn_tail)}"
            )
    del kwargs
    import torch

    is_torch_input = isinstance(u, torch.Tensor)
    u_array = _numeric_array(u)
    m_array = _numeric_array(m)
    if u_array.ndim != 2 or m_array.ndim != 2 or u_array.shape != m_array.shape:
        raise ValueError("u and m must have the same non-empty rank-2 shape")
    if u_array.size == 0:
        raise ValueError("empty tensors are not supported")

    u_compute = _reference_tensor(u)
    m_compute = _reference_tensor(m)
    compute_dtype = torch.promote_types(u_compute.dtype, m_compute.dtype)
    u_compute = u_compute.to(compute_dtype)
    m_compute = m_compute.to(compute_dtype)
    if global_shape is None:
        global_n = torch.tensor(u_array.shape[0], dtype=compute_dtype)
        global_m = torch.tensor(u_array.shape[1], dtype=compute_dtype)
    else:
        shape_array = np.asarray(global_shape).reshape(-1)
        if shape_array.size != 2:
            raise ValueError("global_shape must contain exactly two elements")
        global_n = torch.tensor(shape_array[0], dtype=compute_dtype)
        global_m = torch.tensor(shape_array[1], dtype=compute_dtype)

    square = _reference_tensor(sum_square_u).reshape(-1)[0].to(compute_dtype)
    clip = _reference_tensor(clip_threshold).reshape(-1)[0].to(compute_dtype)
    scale = square / (global_n * global_m) / clip
    divisor = torch.where(scale > 1.0, scale, torch.ones_like(scale))
    u_hat = u_compute / divisor
    beta = _reference_tensor(beta1).reshape(-1)[0].to(compute_dtype)
    updated_m = m_compute * beta + u_hat * (1.0 - beta)
    difference = u_hat - updated_m
    stat = difference * difference + _reference_tensor(eps).reshape(-1)[0].to(
        compute_dtype
    )

    if bool(np.asarray(use_first_moment).reshape(-1)[0]):
        m_out = _cast_moment_output(updated_m, m)
    else:
        m_out = (
            m.detach().cpu().clone()
            if isinstance(m, torch.Tensor)
            else np.array(m_array, copy=True)
        )
    sum_u_r = stat.sum(dim=1)
    sum_u_c = stat.sum(dim=0)
    sum_u_rc = stat.sum().reshape(1)
    if not is_torch_input:
        sum_u_r = sum_u_r.numpy()
        sum_u_c = sum_u_c.numpy()
        sum_u_rc = sum_u_rc.numpy()
    return [m_out, sum_u_r, sum_u_c, sum_u_rc]


class ApplyCamePart3TorchBenchmark:
    """PyTorch competitor used eagerly for precision and compiled for timing."""

    def __init__(self, use_first_moment=False, compile_graph=False, **kwargs):
        del kwargs
        self.use_first_moment = bool(use_first_moment)
        # Precision runs stay eager so that reciprocal/multiply, the two moment
        # multiplies plus add, and square-plus-epsilon keep the same explicit
        # FP32 rounding boundaries as the NPU kernel. Performance callers may
        # opt into torch.compile explicitly.
        self._compute_impl = self._compute
        if compile_graph:
            import torch

            self._compute_impl = torch.compile(self._compute, fullgraph=True)

    def _compute(
        self, u, m, eps, beta1, clip_threshold, sum_square_u, global_shape=None
    ):
        import torch

        u_fp32 = u.to(torch.float32)
        m_fp32 = m.to(torch.float32)
        if global_shape is None:
            global_n = torch.tensor(u.shape[0], dtype=torch.float32, device=u.device)
            global_m = torch.tensor(u.shape[1], dtype=torch.float32, device=u.device)
        else:
            global_n = global_shape.reshape(-1)[0].to(torch.float32)
            global_m = global_shape.reshape(-1)[1].to(torch.float32)

        scale = sum_square_u.reshape(-1)[0] / (global_n * global_m)
        scale = scale / clip_threshold.reshape(-1)[0]
        divisor = torch.where(scale > 1.0, scale, torch.ones_like(scale))
        # Keep the competitor's FP32 operation sequence aligned with the NPU
        # kernel: compute one reciprocal scalar, then multiply every element.
        # Direct ``u_fp32 / divisor`` has a different rounding point and can
        # make the A100 leg spuriously more accurate in cross_check.
        inverse_clip = torch.reciprocal(divisor)
        u_hat = u_fp32 * inverse_clip
        beta = beta1.reshape(-1)[0]
        one_minus_beta = 1.0 - beta
        moment_term = m_fp32 * beta
        update_term = u_hat * one_minus_beta
        updated_m = moment_term + update_term
        difference = u_hat - updated_m
        # Keep the eager competitor aligned with the operator expression rather
        # than coupling the reference to a backend-specific fused instruction.
        stat = difference * difference
        stat = stat + eps.reshape(-1)[0]
        m_out = updated_m.to(m.dtype) if self.use_first_moment else m.clone()
        return [m_out, stat.sum(dim=1), stat.sum(dim=0), stat.sum().reshape(1)]

    def __call__(
        self, u, m, eps, beta1, clip_threshold, sum_square_u, global_shape=None
    ):
        return self._compute_impl(
            u, m, eps, beta1, clip_threshold, sum_square_u, global_shape
        )


class ApplyCamePart3TestSpec:
    golden = apply_came_part3_golden
    third_party = {"torch": ApplyCamePart3TorchBenchmark}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


class ApplyCamePart3AclnnTestSpec(ApplyCamePart3TestSpec):
    """Specification alias matching the generated ACLNN entry name."""

    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
