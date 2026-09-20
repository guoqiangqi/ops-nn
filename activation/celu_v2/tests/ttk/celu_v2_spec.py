import numpy as np


__spec__ = {"celu_v2": "CeluV2TestSpec"}


class CeluV2TestSpec:
    @staticmethod
    def customize_inputs(x, **kwargs):
        name = kwargs.get("testcase_name", "")
        if "special" in name:
            values = np.array(
                [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 1e-8, -1e-8], dtype=np.float32
            )
            return (np.resize(values, x.shape).astype(x.dtype),)
        if "inner_guard" in name:
            alpha = np.float32(kwargs.get("alpha", 1.0))
            values = np.array([-1e-8 * alpha, 0.0, 1e-8 * alpha], dtype=np.float32)
            return (np.resize(values, x.shape).astype(x.dtype),)
        return (x,)

    @staticmethod
    def golden(x, alpha=1.0, **kwargs):
        x_fp32 = x.astype(np.float32)
        alpha_fp32 = np.float32(alpha)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            result = np.maximum(np.float32(0.0), x_fp32) + np.minimum(
                np.float32(0.0), alpha_fp32 * np.expm1(x_fp32 / alpha_fp32)
            )
        return [result.astype(x.dtype)]

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
