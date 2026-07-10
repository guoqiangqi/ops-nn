#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import glob
import numpy as np
from ml_dtypes import bfloat16



if __name__ == "__main__":
    # 清理bin文件
    for f in glob.glob("*.bin"):
        os.remove(f)
    
    # 从 JSON 第一个 case 获取参数
    d_type = "float16"
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": bfloat16,
        "float64": np.float64,
        "int8": np.int8,
        "int16": np.int16,
        "int32": np.int32,
        "int64": np.int64,
        "uint8": np.uint8,
        "uint16": np.uint16,
        "uint32": np.uint32,
        "uint64": np.uint64,
        "bool": np.bool_,
        "fp8_e4m3fn": np.uint8,
        "fp8_e5m2": np.uint8,
    }
    np_type = d_type_dict[d_type]
    
    # 生成输入数据
    input_sum_dy = np.ones((5)).astype(d_type_dict["float16"])
    input_sum_dy_dx_pad = np.ones((5)).astype(d_type_dict["float16"])
    input_mean = np.ones((5)).astype(d_type_dict["float16"])
    input_invert_std = np.ones((5)).astype(d_type_dict["float16"])

    
    # 计算 golden 数据
    golden = impl(input_sum_dy, input_sum_dy_dx_pad, input_mean, input_invert_std)
    
    # 保存数据到文件
    input_sum_dy.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_sync_batch_norm_backward_reduce_sum_dy.bin")
    input_sum_dy_dx_pad.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_sync_batch_norm_backward_reduce_sum_dy_dx_pad.bin")
    input_mean.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_sync_batch_norm_backward_reduce_mean.bin")
    input_invert_std.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_sync_batch_norm_backward_reduce_invert_std.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            _out_dtypes = ["float16", "float16"]
            for _gi, _g in enumerate(golden):
                _dt = _out_dtypes[_gi] if _gi < len(_out_dtypes) else _out_dtypes[-1]
                _g.astype(d_type_dict[_dt]).tofile(f"{_dt}_golden_sync_batch_norm_backward_reduce_{_gi}.bin")
        else:
            golden.astype(d_type_dict["float16"]).tofile("float16_golden_sync_batch_norm_backward_reduce_0.bin")
    
    print(f"生成完成: dtype={d_type}")
