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
binary_filter_for_transdata.py
"""
import os
import sys
import json
import stat
import copy


def check_result(transdata_all_kernel_file):
    """
    Func: Reload json to check illegal
    :param transdata_all_kernel_file: result json
    :return:
    """
    with open(transdata_all_kernel_file, "r") as file_op:
        check_json = json.load(file_op)

    check_kernel_list = check_json.get("op_list")

    normalization = {}
    for _kernel in check_kernel_list:
        input_format = _kernel["inputs"][0]["format"]
        output_format = _kernel["outputs"][0]["format"]
        input_dtype = _kernel["inputs"][0]["dtype"]
        output_dtype = _kernel["outputs"][0]["dtype"]
        input_shape = _kernel["inputs"][0]["shape"]
        output_shape = _kernel["outputs"][0]["shape"]
        filename = _kernel.get("bin_filename")
        value = [input_shape, output_shape, filename]
        if (input_format, output_format, input_dtype) in normalization.keys():
            normalization.get((input_format, output_format, input_dtype)).append(value)
        else:
            normalization.setdefault((input_format, output_format, input_dtype), [value, ])


def get_5hd_c0_value(data_type_string):
    """
    get_5hd_c0_value
    """
    dtype_dict = {
        'bfloat16': [16, ],
        'float16': [16, ],
        'int16': [16, ],
        'uint16': [16, ],
        'float': [16, 8],
        'float32': [16, 8],
        'int32': [16, 8],
        'uint32': [16, 8],
        'int8': [32, ],
        'uint8': [32, ],
        'bool': [32, ],
    }
    return dtype_dict.get(data_type_string, 0)


def get_groups_c0_value(data_type_string):
    """
    get groups
    """
    dtype_dict = {
        'bfloat16': [16, ],
        'float16': [16, ],
        'int16': [16, ],
        'uint16': [16, ],
        'float': [8, 16],
        'float32': [8, 16],
        'int32': [8, 16],
        'uint32': [8, 16],
        'int8': [32, ],
        'uint8': [32, ],
        'bool': [32, ],
    }
    return dtype_dict.get(data_type_string, 0)


def binary_filter_for_transdata(transdata_all_kernel_file, soc, is_supportd_unkonwnrank=True):
    """
    binary_filter_for_transdata
    """
    if not os.path.exists(transdata_all_kernel_file):
        print("[ERROR]the fuzz json file is not existed: ", transdata_all_kernel_file)
        sys.exit(1)
    with open(transdata_all_kernel_file, "r") as file_op:
        ops_info_json = json.load(file_op)

    filter_list_fz_c08 = [
        ("NCHW", "FRACTAL_Z"),
        ("NCHW", "FRACTAL_Z_C04"),
        ("HWCN", "FRACTAL_Z"),
    ]

    filter_list_groups = [
        ("FRACTAL_Z", "FRACTAL_Z"),
        ("FRACTAL_Z_3D", "FRACTAL_Z_3D"),
    ]

    filter_list_6hd = [("NDHWC", "NDC1HWC0"),
                       ("NDC1HWC0", "NDHWC"),
                       ("NCDHW", "NDC1HWC0"),
                       ("NDC1HWC0", "NCDHW"),
                       ("NCDHW", "FRACTAL_Z_3D"),
                       ("DHWCN", "FRACTAL_Z_3D")]

    filter_list_5hd = [
        ("NHWC", "NC1HWC0"),
        ("NCHW", "NC1HWC0"),
    ]

    filter_list_fz = [
        ("NHWC", "FRACTAL_Z"),
    ]

    filter_list_nz = [
        ("ND", "FRACTAL_NZ"),
    ]

    for item in ops_info_json.get("op_list"):
        input_format = item["inputs"][0]["format"]
        output_format = item["outputs"][0]["format"]
        if (input_format, output_format) not in filter_list_groups:
            item.get("attrs")[-1]['value'] = 1 # groups

    new_ops_info_json = dict()
    new_ops_info_json.update({"op_type": "TransData"})
    new_ops_info_json.update({"op_list": list()})

    new_kernel_list = new_ops_info_json.get("op_list")
    old_kernel_list = ops_info_json.get("op_list")

    for _kerenl in copy.deepcopy(old_kernel_list):
        input_format = _kerenl["inputs"][0]["format"]
        output_format = _kerenl["outputs"][0]["format"]
        input_dtype = _kerenl["inputs"][0]["dtype"]
        output_dtype = _kerenl["outputs"][0]["dtype"]
        input_shape = _kerenl["inputs"][0]["shape"]
        output_shape = _kerenl["outputs"][0]["shape"]

        # not support bf16
        if soc in ["Ascend910", "Ascend310P"] and input_dtype == "bfloat16":
            continue
        
        if (input_format, output_format) in filter_list_6hd or (output_format, input_format) in filter_list_6hd:
            new_kernel_list.append(_kerenl)
            continue

        if (input_format, output_format) in filter_list_5hd or (output_format, input_format) in filter_list_5hd:
            if not is_supportd_unkonwnrank:
                if input_format == "NC1HWC0":
                    input_shape = [-1, -1, -1, -1, get_5hd_c0_value(input_dtype)]
                    output_shape = [-1, -1, -1, -1]
                else:
                    input_shape = [-1, -1, -1, -1]
                    output_shape = [-1, -1, -1, -1, get_5hd_c0_value(output_dtype)]
                _kerenl["inputs"][0]["shape"] = input_shape
                _kerenl["outputs"][0]["shape"] = output_shape
                _kerenl["inputs"][0]["range"] = [[0, None]] * len(input_shape)
                _kerenl["outputs"][0]["range"] = [[0, None]] * len(output_shape)
            new_kernel_list.append(_kerenl)
            continue

        if (input_format, output_format) in filter_list_fz or (output_format, input_format) in filter_list_fz:
            if not is_supportd_unkonwnrank:
                if input_format == "FRACTAL_Z":
                    input_shape = [-1, -1, get_5hd_c0_value(input_dtype), get_5hd_c0_value(input_dtype)]
                else:
                    input_shape = [-1, -1, -1, -1]

                if output_format == "FRACTAL_Z":
                    output_shape = [-1, -1, get_5hd_c0_value(input_dtype), get_5hd_c0_value(output_dtype)]
                else:
                    output_shape = [-1, -1, -1, -1]

                _kerenl["inputs"][0]["shape"] = input_shape
                _kerenl["outputs"][0]["shape"] = output_shape
                _kerenl["inputs"][0]["range"] = [[0, None]] * len(input_shape)
                _kerenl["outputs"][0]["range"] = [[0, None]] * len(output_shape)
            new_kernel_list.append(_kerenl)
            continue

        if (input_format, output_format) in filter_list_nz or (output_format, input_format) in filter_list_nz:
            # modify the format dtype to default, NZ ignore NCHW/NHWC
            if "format_match_mode" in _kerenl["inputs"][0].keys():
                _kerenl["inputs"][0].pop('format_match_mode')
            if "format_match_mode" in _kerenl["outputs"][0].keys():
                _kerenl["outputs"][0].pop('format_match_mode')
            new_kernel_list.append(_kerenl)
            continue

        if (input_format, output_format) in filter_list_fz_c08 or (output_format, input_format) in filter_list_fz_c08:
            """
            HWCN <-> Fz   Fz <-> NCHW not support -2
            Fz: c1hw, n1, n0, c0
            """
            c0_list = get_5hd_c0_value(input_dtype)
            for c0 in c0_list:
                if input_format == "FRACTAL_Z" or input_format == "FRACTAL_Z_C04":
                    input_shape = [-1, -1, -1, c0]
                    output_shape = [-1, -1, -1, -1]
                else:
                    input_shape = [-1, -1, -1, -1]
                    output_shape = [-1, -1, -1, c0]
                _new_kernel = copy.deepcopy(_kerenl)
                _new_kernel["bin_filename"] = _new_kernel["bin_filename"] + "c" + str(c0)
                _new_kernel["inputs"][0]["shape"] = input_shape
                _new_kernel["outputs"][0]["shape"] = output_shape
                _new_kernel["inputs"][0]["range"] = [[1, None] if x == -1 else [x, x] for x in input_shape]
                _new_kernel["outputs"][0]["range"] = [[1, None] if x == -1 else [x, x] for x in output_shape]
                new_kernel_list.append(_new_kernel)
            continue

        if (input_format, output_format) in filter_list_groups:
            c0_list = get_groups_c0_value(input_dtype)
            for c0 in c0_list:
                input_shape = [-1, -1, -1, c0]
                output_shape = [-1, -1, -1, c0]
                _new_kernel = copy.deepcopy(_kerenl)
                _new_kernel["bin_filename"] = _new_kernel["bin_filename"] + "c" + str(c0)
                _new_kernel["inputs"][0]["shape"] = input_shape
                _new_kernel["outputs"][0]["shape"] = output_shape
                _new_kernel["inputs"][0]["range"] = [[1, None] if x == -1 else [x, x] for x in input_shape]
                _new_kernel["outputs"][0]["range"] = [[1, None] if x == -1 else [x, x] for x in output_shape]
                new_kernel_list.append(_new_kernel)
            continue

    flags = os.O_WRONLY | os.O_CREAT
    modes = stat.S_IWUSR | stat.S_IRUSR
    with os.fdopen(os.open(transdata_all_kernel_file, flags, modes), 'w') as fp:
        fp.truncate()
        json.dump(new_ops_info_json, fp, indent=2)
