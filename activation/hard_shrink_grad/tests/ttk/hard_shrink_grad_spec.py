import numpy as np


__spec__ = {"hard_shrink_grad": "HardShrinkGradTestSpec"}


class HardShrinkGradTestSpec:
    def golden(grad_output, self_tensor, *, lambd=0.5, **kwargs):
        threshold = max(float(lambd), 0.0)
        mask = np.abs(self_tensor.astype(np.float32)) <= np.float32(threshold)
        return [np.where(mask, np.zeros_like(grad_output), grad_output)]

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
