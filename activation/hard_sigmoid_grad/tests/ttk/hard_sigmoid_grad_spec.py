import numpy as np

__spec__ = {"hard_sigmoid_grad": "HardSigmoidGradTestSpec"}


class HardSigmoidGradTestSpec:
    @staticmethod
    def customize_inputs(grad_output, self_tensor, **kwargs):
        if "special" in kwargs.get("testcase_name", ""):
            values = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, 3.0, -3.0, 2.999999], dtype=np.float32)
            return (np.resize(values, grad_output.shape).astype(grad_output.dtype),
                    np.resize(values, self_tensor.shape).astype(self_tensor.dtype))
        return grad_output, self_tensor

    @staticmethod
    def golden(grad_output, self_tensor, **kwargs):
        grad = grad_output.astype(np.float32)
        self_value = self_tensor.astype(np.float32)
        mask = np.logical_and(self_value > np.float32(-3.0), self_value < np.float32(3.0))
        return [np.where(mask, grad * np.float32(1.0 / 6.0), np.float32(0.0)).astype(grad_output.dtype)]

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
