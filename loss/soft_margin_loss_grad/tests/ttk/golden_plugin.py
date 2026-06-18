"""TTK aclnn golden for aclnnSoftMarginLossBackward.
aclnn input order (C header): gradOutput, self, target; attr reduction (0/1/2); out.
TTK custom golden called positionally: gf(gradOutput, self, target, reduction, **kwargs).
golden = torch.ops.aten.soft_margin_loss_backward(grad_out, self, target, reduction).
grad has shape == self.shape. bf16 numpy unsupported, so route via torch fp32.
"""
import numpy as np
import torch

__golden__ = {"aclnn": {"aclnnSoftMarginLossBackward": "smlb_golden"}}

_NP2T = {np.dtype("float32"): torch.float32, np.dtype("float16"): torch.float16}


def _to_f32(a):
    if isinstance(a, torch.Tensor):
        return a.detach().to(torch.float32)
    return torch.from_numpy(np.asarray(a).astype(np.float32))


def smlb_golden(grad_output, self_t, target, reduction=1, out=None, **kwargs):
    grad = _to_f32(grad_output)
    s = _to_f32(self_t)
    t = _to_f32(target)
    red = int(reduction) if reduction is not None else 1

    # gradOutput is scalar for mean/sum; broadcast all three to common shape.
    bshape = torch.broadcast_shapes(grad.shape, s.shape, t.shape)
    grad = grad.broadcast_to(bshape).contiguous()
    s = s.broadcast_to(bshape).contiguous()
    t = t.broadcast_to(bshape).contiguous()

    out = torch.ops.aten.soft_margin_loss_backward(grad, s, t, red)
    if isinstance(self_t, torch.Tensor):
        return out.to(self_t.dtype)
    return out.to(_NP2T.get(np.asarray(self_t).dtype, torch.float32))
