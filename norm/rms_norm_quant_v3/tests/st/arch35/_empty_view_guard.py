# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK plugin for ttk_aclnn_rms_norm_quant_v3_empty_view_st.csv.

Select this file with --plugin to check both NaN values and unchanged view padding.
The leading underscore excludes this specialized comparator from directory scans.
"""

import importlib.util
from pathlib import Path

import numpy as np


_path = Path(__file__).resolve().parents[2] / "assets" / "golden.py"
_spec = importlib.util.spec_from_file_location("rms_norm_quant_v3_reference", _path)
_reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reference)

__spec__ = {"aclnnRmsNormQuantV3": "EmptyViewSpec"}


class EmptyViewSpec:
    golden = staticmethod(_reference.aclnn_rms_norm_quant_v3_golden)

    def compare(*outputs, compare_context=None, **kwargs):
        assert compare_context is not None, (
            "TTK must provide the original output storage for the padding check"
        )
        _reference._check_empty_rstd_storage(*outputs, compare_context=compare_context)
        actual_y, actual_rstd, expected_y, expected_rstd = map(np.asarray, outputs)
        assert expected_rstd.size > 0 and np.isnan(expected_rstd).all()
        return [
            {
                "pass": actual_y.size == expected_y.size == 0,
                "precision": "empty_quant_output",
            },
            {
                "pass": actual_rstd.size == expected_rstd.size
                and np.isnan(actual_rstd).all(),
                "precision": "all_nan_and_padding_unchanged",
                "metrics": {
                    "nan_count": int(np.isnan(actual_rstd).sum()),
                    "elements": int(actual_rstd.size),
                },
            },
        ]
