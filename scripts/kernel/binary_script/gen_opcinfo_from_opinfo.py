#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
gen_opcinfo_from_opinfo.py
"""

import sys
import os
import json
import csv


# 'pylint: disable=invalid-name
def convert_to_snake(op_name):
    """
    convert the op name to snake dtype
    the rule if from func GetModeleName in opcompiler/te_fusion/source/fusion_api.cc
    """
    new_name = ""
    sub_head = False
    name_list = list(op_name)
    for _idx, _char in enumerate(name_list):
        if _char.islower():
            sub_head = False
        if _char.isdigit():
            sub_head = True
        if _char.isupper() and _idx != 0:
            if not sub_head:
                new_name += "_"
                sub_head = True
            else:
                _idx_next = _idx + 1
                if _idx_next < len(name_list):
                    if name_list[_idx_next].islower():
                        new_name += "_"
        new_name += _char

    return new_name.lower()


def get_res_from_file(json_file):
    """
    get_res_from_file get the module name and module func from json_file
    """
    if not os.path.exists(json_file):
        print("[ERROR]the json_file is not existed: ", json_file)
        sys.exit(1)
    with open(json_file, "r") as file_op:
        ops_info_json = json.load(file_op)

    output_res = dict()

    for op_type in ops_info_json.keys():
        op_type_info = ops_info_json.get(op_type)
        is_supported_dynamic = op_type_info.get("dynamicShapeSupport")
        if is_supported_dynamic is None:
            is_supported_dynamic = False
        else:
            is_supported_dynamic = is_supported_dynamic.get("flag") == "true"
        if not is_supported_dynamic:
            continue
        op_file = op_type_info.get("opFile")
        op_interface = op_type_info.get("opInterface")
        if op_file is None:
            op_file = convert_to_snake(op_type)
        else:
            op_file = op_file.get("value")
        if op_interface is None:
            op_interface = convert_to_snake(op_type)
        else:
            op_interface = op_interface.get("value")
        op_file = "dynamic/" + op_file + ".py"

        output_res[op_type] = [op_file, op_interface]
    return output_res


def merge_opcinfo_sources(file_paths, external_json_files):
    """Validate class-local metadata before applying repository priority."""
    grouped = {False: {}, True: {}}
    parsed = []
    conflicts = []
    for file_path in file_paths:
        values = get_res_from_file(file_path)
        is_external = os.path.realpath(file_path) in external_json_files
        group = grouped[is_external]
        for op_type, value in values.items():
            previous = group.get(op_type)
            if previous is None:
                group[op_type] = (file_path, value)
            elif previous[1] != value:
                conflicts.append(
                    f"Conflicting opcinfo for {op_type}: "
                    f"{previous[0]} {previous[1]} != {file_path} {value}"
                )
        parsed.append((file_path, is_external, values))

    res = {}
    origins = {}
    for file_path, is_external, values in parsed:
        for op_type, value in values.items():
            if op_type not in res:
                res[op_type] = value
                origins[op_type] = (file_path, is_external)
                continue
            previous_file, previous_external = origins[op_type]
            if res[op_type] != value and previous_external != is_external:
                print(
                    f"[WARNING] Installed-package opcinfo differs for {op_type}: "
                    f"{previous_file} != {file_path}; using repository metadata. "
                    "Use ASCEND_OPP_PATH for a matching CANN package when needed.",
                    file=sys.stderr,
                )
            if previous_external and not is_external:
                res[op_type] = value
                origins[op_type] = (file_path, False)
    return res, conflicts


if __name__ == "__main__":
    args = sys.argv

    in_file_path_list = list()
    external_json_files = set()
    for index, arg in enumerate(args):
        if arg == "--external-json":
            if index + 1 >= len(args) or not args[index + 1].endswith(".json"):
                raise ValueError(
                    "--external-json requires an installed-package JSON path"
                )
            external_json_files.add(os.path.realpath(args[index + 1]))
    out_csv_file = None

    for arg in args:
        if arg == "--external-json":
            continue
        if arg.endswith("json"):
            in_file_path_list.append(arg)
        elif arg.endswith("csv"):
            out_csv_file = arg

    res, conflicts = merge_opcinfo_sources(in_file_path_list, external_json_files)
    wr_header = ["op_type", "file_name", "file_func"]
    wr_data = [
        dict(zip(wr_header, (op_type, value[0], value[1])))
        for op_type, value in res.items()
    ]

    # wr result to output file
    if out_csv_file is not None:
        fd = os.open(out_csv_file, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o755)
        with os.fdopen(fd, "w+") as f:
            writer = csv.DictWriter(f, wr_header)
            writer.writeheader()
            writer.writerows(wr_data)

    if conflicts:
        raise ValueError("; ".join(conflicts))
