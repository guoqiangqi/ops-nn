#!/usr/bin/env python3
import sys, os
_golden_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'golden')
sys.path.insert(0, _golden_dir)
from golden import upsample_linear1d_golden, aclnn_upsample_linear1d_golden
from ttk.user_defined_modules.op.golden_funcs.registry import register_golden

@register_golden(["upsample_linear1d"])
def _kernel_golden(*args, **kwargs):
    return upsample_linear1d_golden(*args, **kwargs)

@register_golden(["aclnnUpsampleLinear1d"])
def _aclnn_golden(*args, **kwargs):
    return aclnn_upsample_linear1d_golden(*args, **kwargs)