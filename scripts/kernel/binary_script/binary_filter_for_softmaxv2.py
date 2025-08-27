#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
binary_filter_for_softmaxv2.py
"""
import os
import sys
import json
import stat
import copy
import hashlib


def binary_filter_for_softmaxv2(softmaxv2_binary_json, soc):
    """
    binary_filter_for_softmaxv2
    """
    if not os.path.exists(softmaxv2_binary_json):
        print("[ERROR]the fuzz json file is not existed: ", softmaxv2_binary_json)
        sys.exit(1)
    with open(softmaxv2_binary_json, "r") as file_op:
        ops_info_json = json.load(file_op)

    new_ops_info_json = dict()
    new_ops_info_json.update({"op_type": "SoftmaxV2"})
    new_ops_info_json.update({"op_list": list()})

    new_kernel_list = new_ops_info_json.get("op_list")
    old_kernel_list = ops_info_json.get("op_list")

    bin_filename_list = []
    for _kernel in copy.deepcopy(old_kernel_list):
        input_format = _kernel["inputs"][0]["format"]
        output_format = _kernel["outputs"][0]["format"]
        input_dtype = _kernel["inputs"][0]["dtype"]
        output_dtype = _kernel["outputs"][0]["dtype"]
        input_shape = _kernel["inputs"][0]["shape"]
        output_shape = _kernel["outputs"][0]["shape"]
        axes = _kernel["attrs"][0]["value"]
        half_to_float = _kernel["attrs"][1]["value"]

        # not support bf16 and special format
        if (soc in ["Ascend910", "Ascend310P"] and input_dtype == "bfloat16") or input_format != "ND" or \
            output_format != "ND":
            continue

        if half_to_float and input_dtype == "float16":
            _kernel["outputs"][0]["dtype"] = "float32"
            _kernel["bin_filename"] = "_".join([
                input_dtype,
                str(input_shape), input_format,
                str(input_shape), input_format, "float32",
                str(output_shape), output_format,
                str(output_shape), output_format,
                str(axes), "True"
            ])

            if _kernel["bin_filename"] in bin_filename_list:
                continue

            bin_filename_list.append(_kernel["bin_filename"])
            new_kernel_list.append(_kernel)
        else:
            _kernel["bin_filename"] = "_".join([
                input_dtype,
                str(input_shape), input_format,
                str(input_shape), input_format, output_dtype,
                str(output_shape), output_format,
                str(output_shape), output_format,
                str(axes)
            ])

            if _kernel["bin_filename"] in bin_filename_list:
                continue

            _kernel["attrs"][1]["value"] = False
            bin_filename_list.append(_kernel["bin_filename"])
            new_kernel_list.append(_kernel)

    flags = os.O_WRONLY | os.O_CREAT
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(softmaxv2_binary_json, flags, modes), 'w') as json_file:
        json_file.truncate()
        new_ops_info_json.get("op_list").sort(key=lambda x: x.get("bin_filename"))
        for i, kernel in enumerate(new_ops_info_json.get("op_list")):
            _bin_filename = kernel.get("bin_filename")
            hash_md5 = hashlib.md5()
            hash_md5.update(_bin_filename.encode())
            hash_bin_filename = hash_md5.hexdigest()
            op_bin_filename = "SoftmaxV2" + "_" + str(hash_bin_filename)
            new_ops_info_json.get("op_list")[i]["bin_filename"] = op_bin_filename
        json.dump(new_ops_info_json, json_file, indent=2)
