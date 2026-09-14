"""
GemmSyrk golden spec for TTK aclnn path (ops-test-kit, aclnnGemmSyrk C API direct invoke).

aclnnGemmSyrk(a, cRef, alphaOptional, betaOptional):
    C = alpha * (A @ A^T) + beta * C, in-place on cRef (a and cRef share one device buffer).

TTK aclnn calling convention (AclnnParamPlan.build_args):
    - customize_inputs / golden receive tensors and scalars POSITIONALLY in C header
      order: (a, cRef, alpha, beta); use *args to capture and avoid the attributes
      kwargs collision.
    - Tensors arrive as torch.Tensor (fp16/bf16 are torch-native dtypes).
    - customize_inputs modifies tensors in place and returns nothing.
    - golden returns a list of output tensors.

The input c must be symmetric per the syrk contract (the JI region of the
result is written as the transposed mirror of the IJ region), so the input is
symmetrized in-place before the launch. The golden is computed in float32
(matching the kernel's fp32 accumulator) and cast back to the input dtype.
"""
import torch

__spec__ = {"aclnnGemmSyrk": "AclnnGemmSyrkTestSpec"}


def _to_torch(x):
    if isinstance(x, torch.Tensor):
        return x
    return torch.from_numpy(x)


class AclnnGemmSyrkTestSpec:
    @staticmethod
    def customize_inputs(*args, **kwargs):
        # Positional args in C header order: (a, cRef, alpha, beta).
        a, c = args[0], args[1]
        c_t = _to_torch(c)
        c_sym = ((c_t.float() + c_t.float().transpose(-1, -2)) / 2).to(c_t.dtype)
        if isinstance(c, torch.Tensor):
            c.copy_(c_sym)
        else:
            c[...] = c_sym.numpy()

    @staticmethod
    def golden(*args, **kwargs):
        a, c = _to_torch(args[0]), _to_torch(args[1])
        alpha = float(args[2]) if len(args) > 2 and args[2] is not None else float(kwargs.get("alpha", 1.0))
        beta = float(args[3]) if len(args) > 3 and args[3] is not None else float(kwargs.get("beta", 1.0))
        a_t = a.float()
        c_t = c.float()
        out = alpha * torch.matmul(a_t, a_t.transpose(-1, -2)) + beta * c_t
        return [out.to(a.dtype)]
