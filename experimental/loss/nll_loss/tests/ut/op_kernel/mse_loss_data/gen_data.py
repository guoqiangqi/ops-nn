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
    input_predict = np.ones((3, 5)).astype(d_type_dict["float16"])
    input_label = np.ones((3, 5)).astype(d_type_dict["float16"])
    attr_reduction = "mean"
    
    # 计算 golden 数据
    golden = impl(input_predict, input_label, attr_reduction)
    
    # 保存数据到文件
    input_predict.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_mse_loss_predict.bin")
    input_label.astype(d_type_dict["float16"]).tofile(f"{d_type}_input_mse_loss_label.bin")
    if golden is not None:
        if isinstance(golden, (list, tuple)):
            with open("float16_golden_mse_loss.bin", "wb") as _f:
                for _g in golden:
                    _g.astype(d_type_dict["float16"]).tofile(_f)
        else:
            golden.astype(d_type_dict["float16"]).tofile("float16_golden_mse_loss.bin")
    
    print(f"生成完成: dtype={d_type}")
