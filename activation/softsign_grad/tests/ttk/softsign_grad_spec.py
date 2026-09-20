import numpy as np


__spec__ = {"softsign_grad": "SoftsignGradTestSpec"}


class SoftsignGradTestSpec:
    @staticmethod
    def customize_inputs(gradients, features, **kwargs):
        name = kwargs.get("testcase_name", "")
        if "special" in name:
            gradients_values = np.array([np.nan, 1.0, -2.0, 0.0, 17.0, -0.25, 60000.0, 1.0], dtype=np.float32)
            features_values = np.array([0.0, np.nan, np.inf, -np.inf, -0.0, 60000.0, -60000.0, 0.25],
                                       dtype=np.float32)
            gradients = np.resize(gradients_values, gradients.shape).astype(gradients.dtype)
            features = np.resize(features_values, features.shape).astype(features.dtype)
        elif "zero_features" in name:
            features = np.zeros(features.shape, dtype=features.dtype)
        elif "large_features" in name:
            features = np.full(features.shape, 60000.0, dtype=features.dtype)
        return gradients, features

    @staticmethod
    def golden(gradients, features, **kwargs):
        gradients_fp32 = gradients.astype(np.float32)
        features_fp32 = features.astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            denominator = (np.float32(1.0) + np.abs(features_fp32)) ** np.float32(2.0)
            result = gradients_fp32 / denominator
        return [result.astype(gradients.dtype)]

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
