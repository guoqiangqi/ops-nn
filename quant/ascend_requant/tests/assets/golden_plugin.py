# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""AscendRequant TTK golden plugin (unified aclnn + kernel adapter).

Merged from the former tests/blackbox/ttk/golden_plugin.py (aclnn mode) and
tests/whitebox/ttk/golden_plugin.py (kernel mode). The shared external golden
lives next to this file at ./golden.py (copied from
docs/ascend_requant/develop/golden.py).

Two wrap functions are exposed via __golden__:
  * aclnn mode  -> key "aclnn"  -> "aclnnAscendRequant" : _wrap_aclnn
      GetWorkspaceSize full positional sequence (x, reqScale, reluFlag, out,
      ws, executor) is received; output position 3 is stripped before feeding
      the external golden; result is converted to torch.Tensor.
  * kernel mode -> key "kernel" -> "ascend_requant"     : _wrap_kernel
      Only real input tensors are received positionally (no output slot to
      strip); result stays as numpy.ndarray.

Both modes normalize attributes (numpy array -> python scalar/list) so the
external golden can be written agnostically.
"""

import importlib.util as _ilu
import inspect as _inspect
import os as _os
import numpy as _np

# Load the external golden.py from this directory (tests/assets/golden.py).
_GOLDEN_PATH = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "golden.py")
_spec = _ilu.spec_from_file_location("_op_golden", _GOLDEN_PATH)
_g = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_g)
_golden_fn = getattr(_g, "golden")
_sig = _inspect.signature(_golden_fn)
_accepts_kwargs = any(p.kind == p.VAR_KEYWORD for p in _sig.parameters.values())

# Output position in aclnnAscendRequantGetWorkspaceSize full positional
# sequence (x=0, reqScale=1, reluFlag=2, out=3, ws=4, executor=5).
_OUTPUT_IDX = frozenset((3,))


def _to_np(x):
    try:
        import torch

        if isinstance(x, torch.Tensor):
            x = x.detach().cpu()
            if x.dtype == torch.bfloat16:
                # numpy has no native bf16; bridge via int16 + ml_dtypes.bfloat16
                # to keep bit-exact fidelity without going through fp32.
                import ml_dtypes

                return x.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
            return x.numpy()
    except ImportError:
        pass
    return x


def _to_torch(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x
    x = _np.asarray(x)
    if x.dtype.name == "bfloat16":
        # Reverse: ml_dtypes.bfloat16 -> view int16 -> torch -> view torch.bfloat16
        return torch.from_numpy(x.view(_np.int16)).view(torch.bfloat16)
    return torch.from_numpy(x)


def _norm_attr(v):
    # TTK may pass attributes as numpy arrays; normalize to python scalars/lists
    # so external golden can use `if attr:` / `int(attr[0])` safely.
    if isinstance(v, _np.ndarray):
        return v.item() if v.ndim == 0 else v.tolist()
    return v


def _wrap_aclnn(*positions, **kwargs):
    # aclnn mode: positions is the full GetWorkspaceSize positional sequence
    # (inputs + scalar attrs + output slot). Strip output slot, convert inputs
    # to numpy, feed external golden, convert result back to torch.Tensor.
    inputs = [p for i, p in enumerate(positions) if i not in _OUTPUT_IDX]
    np_ins = [_to_np(t) for t in inputs]
    call_kwargs = (
        kwargs
        if _accepts_kwargs
        else {k: v for k, v in kwargs.items() if k in _sig.parameters}
    )
    call_kwargs = {k: _norm_attr(v) for k, v in call_kwargs.items()}
    out = _golden_fn(*np_ins, **call_kwargs)
    if isinstance(out, (tuple, list)):
        return tuple(_to_torch(o) for o in out)
    return _to_torch(out)


def _wrap_kernel(*inputs, **kwargs):
    # kernel mode: inputs contains only real input tensors (no output slot).
    # Attributes arrive as kwargs; result stays as numpy.ndarray.
    call_kwargs = (
        kwargs
        if _accepts_kwargs
        else {k: v for k, v in kwargs.items() if k in _sig.parameters}
    )
    call_kwargs = {k: _norm_attr(v) for k, v in call_kwargs.items()}
    return _golden_fn(*inputs, **call_kwargs)


__golden__ = {
    "aclnn": {"aclnnAscendRequant": "_wrap_aclnn"},
    "kernel": {"ascend_requant": "_wrap_kernel"},
}
