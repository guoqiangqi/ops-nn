#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import re
import tempfile
from pathlib import Path
import tensorflow as tf


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def gen_data_and_golden(shape_str, scalar=1, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype
    }
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    outputs = {}
    for index, shape in enumerate(shape_list):
        tmp_input = (np.random.rand(*shape) * 2 - 1) * 100
        tmp_golden = np.linalg.norm(tmp_input.astype(np.float32), ord=int(scalar), axis=-1)
        outputs[f"{d_type}_input_t_foreach_norm_{index}.bin"] = tmp_input.astype(np_type)
        outputs[f"{d_type}_golden_t_foreach_norm_{index}.bin"] = tmp_golden.astype(np_type)

    with tempfile.TemporaryDirectory(dir=".") as temp_dir:
        for filename, data in outputs.items():
            data.tofile(Path(temp_dir) / filename)
        for filename in outputs:
            Path(temp_dir, filename).replace(filename)

    for pattern in ("*_input_t_foreach_norm_*.bin", "*_golden_t_foreach_norm_*.bin"):
        for stale_file in Path(".").glob(pattern):
            if stale_file.name not in outputs:
                stale_file.unlink()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
