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
binary_op.py
"""
import hashlib
import itertools
import json
import os
import stat
import sys
import ast
import csv
import configparser
from importlib import import_module
from binary_filter_for_transdata import binary_filter_for_transdata
from binary_filter_for_softmaxv2 import binary_filter_for_softmaxv2
from tbe.common.platform.platform_info import set_current_compile_soc_info


def get_bit_len(data_type_string):
    """
    get_bit_len
    """
    dtype_dict = {
        'float16': 16,
        'bfloat16': 16,
        'int16': 16,
        'uint16': 16,
        'float': 32,
        'float32': 32,
        'int32': 32,
        'uint32': 32,
        'complex32': 32,
        'int64': 64,
        'uint64': 64,
        'complex64': 64,
        'int8': 8,
        'uint8': 8,
        'bool': 8,
    }
    return dtype_dict.get(data_type_string, 0)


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


# 'pylint: disable=too-many-locals,too-many-arguments,too-many-statements
def fuzz_dtype(data_type_bit):
    dtype_dict = {
        8: 'int8',
        16: 'float16',
        32: 'float',
        64: 'int64'
    }
    return dtype_dict.get(data_type_bit)


def convert_attr_dtype(attr_type):
    """
    convert_attr_dtype, convert the attr dtype in ops json to opc input dtype
    """
    _dict = {
        "str": 'string',
        "listInt": 'list_int',
        "listListInt": 'list_list_int',
        "listFloat": 'list_float',
        "listBool": 'list_bool'
    }

    return _dict.get(attr_type, attr_type.lower())


def get_op_select_format(soc, select_format, tensor_num, attrs, is_dynamic_num_list):
    """
    get_op_select_format, do op_select_format to get ops info
    """
    soc = "Ascend310P3" if soc.lower() == "ascend310p" else soc
    soc = "Ascend310B1" if soc.lower() == "ascend310b" else soc
    soc = "Ascend910B2" if soc.lower() == "ascend910b" else soc
    soc = "Ascend910_9391" if soc.lower() == "ascend910_93" else soc
    soc = "Ascend910_9599" if soc.lower() == "ascend910_95" else soc
    set_current_compile_soc_info(soc)
    sys.path.append(PATH.IMPL_PATH)

    try:
        dynamic_module = "impl.dynamic." + select_format
        op_select_format = getattr(import_module(dynamic_module), 'op_select_format')
    except AttributeError:
        static_module = "impl." + select_format
        op_select_format = getattr(import_module(static_module), 'op_select_format')

    input_list = []
    binary_tensor = {"shape": [-2], "format": "ND", "ori_shape":[-2], "ori_format":"ND", "dtype": "float32"}
    for i in range(tensor_num):
        if is_dynamic_num_list[i]:
            input_list.append([binary_tensor])
        else:
            input_list.append(binary_tensor)

    if attrs is not None:
        input_list = input_list + [None] * len(attrs)

    dynamic_json = op_select_format(*input_list)
    dynamic_json = json.loads(dynamic_json)

    support_dtype, support_format = [], []
    for k in dynamic_json:
        tensor = dynamic_json.get(k)
        support_dtype.append(tensor.get("dtype"))
        tensor_format = tensor.get("unknownshape_format")
        tensor_format = tensor.get("format") if tensor_format is None else tensor_format
        support_format.append(tensor_format)

    return [support_dtype, support_format]


def get_op_supported_case(op_type, op_json, soc, select_format):
    """
    get_op_supported_case
    """
    if op_type == "SpaceToDepth":
        from space_to_depth_handle import space_to_depth_out
        return space_to_depth_out(op_type, op_json, soc, select_format)

    is_format_agnostic = op_json.get("op") is not None and op_json.get("op").get("pattern") == "formatAgnostic"
    is_format_broadcast = op_json.get("op") is not None and op_json.get("op").get("pattern") == "broadcast"
    is_format_reduce = op_json.get("op") is not None and op_json.get("op").get("pattern") == "reduce"
    is_op_select = op_json.get("dynamicFormat") is not None and op_json.get("dynamicFormat").get("flag") == "true"

    input_num = 0
    output_num = 0
    is_dynamic_num_list = []
    for op_key in op_json.keys():
        if op_key.startswith("input"):
            input_idx = "input" + str(input_num)
            is_dynamic_input = op_json.get(input_idx).get("paramType") == "dynamic"
            is_dynamic_num_list.append(is_dynamic_input)
            input_num += 1
        elif op_key.startswith("output"):
            output_idx = "output" + str(output_num)
            is_dynamic_output = op_json.get(output_idx).get("paramType") == "dynamic"
            is_dynamic_num_list.append(is_dynamic_output)
            output_num += 1
    tensor_num = input_num + output_num

    # get attrs
    attrs = []
    if "attr" in op_json.keys():
        attr_list = op_json.get("attr").get("list").split(",")
        for i, attr_name in enumerate(attr_list):
            attr_key = "attr_" + attr_name
            attr_info = op_json.get(attr_key)
            if attr_info is None:
                print("[ERROR]{} attr is not in ops json".format(op_type))
                return None
            attr_type = attr_info.get("type")
            attr_dict = dict()
            attr_dict["name"] = attr_name
            attr_dict["dtype"] = convert_attr_dtype(attr_type)
            attrs.append(attr_dict)

    op_fixed_case = None
    if is_op_select:
        op_fixed_case = get_op_select_format(soc, select_format, tensor_num, attrs, is_dynamic_num_list)

    # process tensor info
    def get_tensor_info(_op_key, op_fixed_case_idx):
        key_values = op_json.get(_op_key)
        # get the input dtype
        tensor_type = key_values.get("paramType")
        if tensor_type is None:
            tensor_type = "required"
        tensor_name = key_values.get("name")
        tensor_idx = int(_op_key.split("put")[1])
        if op_fixed_case is None:
            tensor_support_dtype = key_values.get("dtype").split(",")
            tensor_support_unknownshape_format = key_values.get("unknownshape_format")
            if tensor_support_unknownshape_format is None:
                if is_format_agnostic or is_format_broadcast or is_format_reduce:
                    tensor_support_unknownshape_format = ["ND"] * len(tensor_support_dtype)
                else:
                    tensor_support_format = key_values.get("format").split(",")
                    tensor_support_unknownshape_format = tensor_support_format
                    if tensor_support_unknownshape_format is None:
                        print("[ERROR]{} is not supported unknownshape_format".format(op_type))
                        return None
            else:
                tensor_support_unknownshape_format = tensor_support_unknownshape_format.split(",")
        else:
            tensor_support_dtype = op_fixed_case[0][tensor_idx + op_fixed_case_idx].split(",")
            tensor_support_unknownshape_format = op_fixed_case[1][tensor_idx + op_fixed_case_idx].split(",")

        desc_dict = dict()
        desc_dict["name"] = tensor_name
        desc_dict["index"] = tensor_idx
        desc_dict["dtype"] = [_dtype.replace(" ", "") for _dtype in tensor_support_dtype]
        desc_dict["format"] = [_format.replace(" ", "") for _format in tensor_support_unknownshape_format]
        desc_dict["paramType"] = tensor_type

        return desc_dict

    inputs = []
    outputs = []
    for i in range(input_num):
        op_key = "input" + str(i)
        inputs_tensor = get_tensor_info(op_key, 0)
        if inputs_tensor is None:
            return None
        inputs.append(inputs_tensor)

    for i in range(output_num):
        op_key = "output" + str(i)
        outputs_tensor = get_tensor_info(op_key, input_num)
        if outputs_tensor is None:
            return None
        outputs.append(outputs_tensor)

    return inputs, outputs, attrs


def set_tensor(tensor_list, dynamic_list_tensor):
    res_list = []
    if tensor_list:
        total_case_num = len(tensor_list[0].get("dtype", list()))
        for i in range(total_case_num):
            case_list = []
            for _, tensor in enumerate(tensor_list):
                if not tensor:
                    case_list.append([None])
                    continue

                tmp_tensor = tensor.copy()
                dynamic_list_tensor_idx = 0
                if tensor.get("dtype")[i] == "float":
                    tmp_tensor["dtype"] = "float32"
                else:
                    tmp_tensor["dtype"] = tensor.get("dtype")[i]

                tmp_tensor["format"] = tensor.get("format")[i]
                tmp_tensor["shape"] = tensor.get("shape")[i]

                param_type = tensor.get("paramType")
                if param_type == "dynamic":
                    max_num = dynamic_list_tensor[dynamic_list_tensor_idx] + 1
                    dynamic_num_tensor = [[tmp_tensor] * num for num in range(1, max_num)]
                    dynamic_list_tensor_idx = dynamic_list_tensor_idx + 1
                    case_list.append(dynamic_num_tensor)
                elif param_type == "optional":
                    case_list.append([tmp_tensor, None])
                else:
                    case_list.append([tmp_tensor])

            case_list = list(itertools.product(*case_list))
            for case in case_list:
                res_list.append(list(case))

        res_list = [json.dumps(i) for i in res_list]
        res_list = list(set(res_list))
        res_list = [json.loads(i) for i in res_list]

    return res_list


def set_attr(attr_list):
    res_list = []
    for _, attr_info in enumerate(attr_list):
        one_attr_list = []
        attr_value = attr_info.get("value")
        if attr_value is None:
            new_dict = attr_info.copy()
            new_dict["value"] = None
            one_attr_list.append(new_dict)
        elif attr_value == [[]] or attr_value == []:
            new_dict = attr_info.copy()
            one_attr_list.append(new_dict)
        else:
            for value in attr_value:
                new_dict = attr_info.copy()
                new_dict["value"] = value
                one_attr_list.append(new_dict)
        one_attr_list = [json.dumps(i) for i in one_attr_list]
        one_attr_list = list(set(one_attr_list))
        one_attr_list = [json.loads(i) for i in one_attr_list]
        res_list.append(one_attr_list)
    if res_list:
        res_list = list(itertools.product(*res_list))
    return res_list


def gen_filename_of_tensor(tensor):
    """gen_filename_of_tensor
    """
    if tensor is None:
        return "TensorNone"

    name_dype = tensor.get("dtype")
    name_shape = str(tensor.get("shape"))
    name_format = tensor.get("format")
    name_ori_shape = str(tensor.get("ori_shape", name_shape))
    name_ori_format = tensor.get("ori_format", name_format)
    name_list = [name_dype, name_shape, name_format, name_ori_shape, name_ori_format]
    name_str = "_".join(name_list)

    return name_str


class PATH:
    """
    path
    """
    OPP_PATH = os.environ.get("ASCEND_OPP_PATH", "/usr/local/Ascend/latest/opp")
    IMPL_PATH = OPP_PATH + "/built-in/op_impl/ai_core/tbe/"  # TODO: 修改路径
    BINARY_CONFIG_PATH = "../binary_config/"


class FormatConstant:
    """
    FormatConstant
    """
    FORMAT_5HD = "NC1HWC0"
    FORMAT_6HD = "NDC1HWC0"
    FORMAT_FZ = "FRACTAL_Z"
    FORMAT_FZ_3D = "FRACTAL_Z_3D"
    FORMAT_NZ = "FRACTAL_NZ"
    FORMAT_C1HWN = "C1HWNCoC0"
    SPECIAL_FORMAT = (FORMAT_5HD, FORMAT_6HD, FORMAT_FZ, FORMAT_FZ_3D, FORMAT_NZ, FORMAT_C1HWN)
    FORMAT_ND = "ND"
    FORMAT_NCHW = "NCHW"
    FORMAT_NHWC = "NHWC"


class SHAPE:
    """
    SHAPE
    """
    S5HD = [-1, -1, -1, -1, 16]


class BinaryBase:
    """
    BinaryBase
    """
    FORMAT_MODE_DEFAULT = "FormatDefault"
    FORMAT_MODE_AGNOSTIC = "FormatAgnostic"
    FORMAT_MODE_FIXED = "FormatFixed"
    SPECIAL_FORMAT = FormatConstant.SPECIAL_FORMAT
    DTYPE_MODE_DEFAULT = "DtypeDefault"
    DTYPE_MODE_BYTE = "DtypeByte"
    FORMAT_MODE_KEY = "format_match_mode"
    DTYPE_MODE_KEY = "dtype_match_mode"
    MAGIC = "magic"
    OP_PARA_SIZE = "op_para_size"
    PARAMETERS = "parameters"
    """
    Class: class that OpBase
    """
    def __init__(self, op_type):
        self.op_type = op_type
        # when format_type is FORMAT_MODE_DEFAULT, the format not in self.special_format will be fuzz to ND
        # is op is diffent, please modify it
        self.special_format = list(BinaryBase.SPECIAL_FORMAT)
        self.input_num = 0
        self.output_num = 0
        self.binary_json = None
        self.one_binary_case_info = None
        self.is_attr_unfold = True

    @staticmethod
    def add_gen_binary_tensor(tensor, format_type, dtype_type, idx):
        tensor_format_mode, tensor_dtype_mode = format_type[idx], dtype_type[idx]
         # add special key to json for match
        tensor[BinaryBase.FORMAT_MODE_KEY] = tensor_format_mode
        tensor[BinaryBase.DTYPE_MODE_KEY] = tensor_dtype_mode
        if tensor_dtype_mode != BinaryBase.DTYPE_MODE_DEFAULT:
            tensor[BinaryBase.DTYPE_MODE_KEY] = tensor_dtype_mode
        # if the format is ND, change the FORMAT_MODE_KEY to BinaryBase.FORMAT_MODE_DEFAULT
        support_mod = (tensor[BinaryBase.FORMAT_MODE_KEY] != BinaryBase.FORMAT_MODE_AGNOSTIC)
        if tensor["format"] == "ND" and support_mod:
            tensor[BinaryBase.FORMAT_MODE_KEY] = BinaryBase.FORMAT_MODE_DEFAULT
        if tensor_format_mode == BinaryBase.FORMAT_MODE_DEFAULT:
            tensor.pop(BinaryBase.FORMAT_MODE_KEY)
        if tensor_dtype_mode == BinaryBase.DTYPE_MODE_DEFAULT:
            tensor.pop(BinaryBase.DTYPE_MODE_KEY)

        return tensor


    def fuzz_tensor(self, tensor, format_type, dtype_type):
        """
        do_fuzz_tensor for tensor
        """
        if format_type == BinaryBase.FORMAT_MODE_AGNOSTIC:
            tensor["format"] = ["ND"] * len(tensor["format"])
        elif format_type == BinaryBase.FORMAT_MODE_DEFAULT:
            tensor["format"] = \
                [old_format if old_format in self.special_format else "ND" for old_format in tensor["format"]]

        if dtype_type == BinaryBase.DTYPE_MODE_BYTE:
            tensor["dtype"] = [fuzz_dtype(get_bit_len(old_dtype)) for old_dtype in tensor["dtype"]]
        # join in shape
        tensor["shape"] = \
            [[-2] if old_format == FormatConstant.FORMAT_5HD else [-2] for old_format in tensor["format"]]
        return tensor

    def fuzz_attr(self, attrs, attr_type):
        """
        do_fuzz_attr for attr
        """
        for i, attr_info in enumerate(attrs):
            attr_name = attr_info.get("name")
            if attr_type is not None and attr_name in attr_type.keys():
                input_attr_info = attr_type.get(attr_name)
                if input_attr_info is None:
                    attrs[i]["value"] = input_attr_info
                else:
                    attrs[i]["value"] = input_attr_info
                attr_ori_type = attr_info.get("dtype")
                attrs[i]["dtype"] = attr_ori_type
            else:
                attr_ori_type = attr_info.get("dtype")
                if attr_ori_type == "bool":
                    attrs[i]["value"] = [True, False]
                else:
                    print("[ERROR]{} attr is not bool, must input from attr_type".format(self.op_type))
                    return False
                attrs[i]["dtype"] = attr_ori_type
        return attrs

    def do_fuzz(self, op_info, format_type, dtype_type, attr_type):
        """
        do_fuzz for tenser and attr
        """
        inputs, outputs, attrs = op_info
        # do fuzz tensor
        for i, tensor in enumerate(inputs):
            if inputs[i]:
                inputs[i] = self.fuzz_tensor(tensor, format_type[i], dtype_type[i])
        for i, tensor in enumerate(outputs):
            idx = i + self.input_num
            outputs[i] = self.fuzz_tensor(tensor, format_type[idx], dtype_type[idx])
        # fuzz attr
        attrs = self.fuzz_attr(attrs, attr_type)
        return [inputs, outputs, attrs]


    def check_ops_info(self, ops_info_file):
        """
        check_ops_info
        """
        if not os.path.exists(ops_info_file):
            print("[ERROR]{} ops_info_file is not existed".format(self.op_type))
            return False

        with open(ops_info_file, "r") as file_op:
            ops_info_json = json.load(file_op)

        op_json = ops_info_json.get(self.op_type)
        if op_json is None:
            print("[ERROR]{} is not existed in {}".format(self.op_type, ops_info_file))
            return False
        return op_json


    def add_gen_binary(self, result, format_type, dtype_type):
        for k, case in enumerate(result):
            tensor_list, attr_list = case
            bin_filename = []
            for i, tensor in enumerate(tensor_list):
                if isinstance(tensor, list):
                    for j, dynamic_num_tensor in enumerate(tensor):
                        tensor[j] = self.add_gen_binary_tensor(dynamic_num_tensor, format_type, dtype_type, i)
                elif tensor is not None:
                    tensor = self.add_gen_binary_tensor(tensor, format_type, dtype_type, i)

                if i < self.input_num:
                    bin_filename = self.add_input_tensor(tensor, bin_filename)
                else:
                    bin_filename = self.add_output_tensor(tensor, bin_filename)

            bin_filename = self.add_attr(attr_list, bin_filename)
            self.add_bin_file_name(bin_filename)
            self.add_binary_case()

    def gen_binary_json(self, ops_info_file, format_type, dtype_type, attr_type,
                        dynamic_list_tensor, soc, select_format):
        """
        gen_binary_json

        Parameters
        ----------
        ops_info_file : string
            the ops info path
        format_type: list or None
            the format rule key for tensor must in [FORMAT_MODE_DEFAULT, FORMAT_MODE_AGNOSTIC, FORMAT_MODE_FIXED]
        dtype_type: list or None
            the dtype rule key for tensor must in [DTYPE_MODE_DEFAULT, DTYPE_MODE_BYTE]
        attr_type: list or None
            dict info, the key is attr name, the value is list or None
        format_nd_info: dict
        op_fixed_case: list

        Returns
        -------
        None
        """
        # get supported case from ops_json
        op_json = self.check_ops_info(ops_info_file)
        # fuzz the supported case
        if not op_json:
            return False
        ana_res = get_op_supported_case(self.op_type, op_json, soc, select_format)
        if ana_res is None:
            print("[ERROR]{} get_op_supported_case failed".format(self.op_type))
            return False
        self.input_num, self.output_num = len(ana_res[0]), len(ana_res[1])

        if len(format_type) == 1:
            format_type = format_type * (self.input_num + self.output_num)
        elif not isinstance(format_type, list):
            format_type = [format_type] * (self.input_num + self.output_num)
        format_type = [BinaryBase.FORMAT_MODE_DEFAULT if key is None else key for key in format_type]

        if len(dtype_type) == 1:
            dtype_type = dtype_type * (self.input_num + self.output_num)
        elif not isinstance(dtype_type, list):
            dtype_type = [dtype_type] * (self.input_num + self.output_num)
        dtype_type = [BinaryBase.DTYPE_MODE_DEFAULT if key is None else key for key in dtype_type]
        # do fuzz
        ana_res = self.do_fuzz(ana_res, format_type, dtype_type, attr_type)
        inputs, outputs, attrs = ana_res

        # do set for binary case
        binary_tensor_list = set_tensor(inputs + outputs, dynamic_list_tensor)
        if self.is_attr_unfold:
            binary_attr_list = set_attr(attrs)
            binary_attr_list = [[]] if not binary_attr_list else binary_attr_list
        else:
            binary_attr_list = [attrs.copy()]

        if binary_tensor_list:
            result = list(itertools.product(binary_tensor_list, binary_attr_list))
        else:
            result = list(itertools.product([[]], binary_attr_list))
        self.add_gen_binary(result, format_type, dtype_type)

        return True

    def add_bin_file_name(self, bin_filename):
        """
        add_bin_filename to one_binary_case_info
        """
        if self.one_binary_case_info is None:
            self.init_binary_case()
        bin_filename = "_".join(bin_filename)
        self.one_binary_case_info["bin_filename"] = bin_filename

    def init_binary_json(self):
        """
        init_binary_json
        """
        self.binary_json = dict()
        self.binary_json["op_type"] = self.op_type
        self.binary_json["op_list"] = []

    def init_binary_case(self):
        """
        init_binary_case
        """
        self.one_binary_case_info = dict()
        self.one_binary_case_info["bin_filename"] = ""
        self.one_binary_case_info["inputs"] = []
        self.one_binary_case_info["outputs"] = []

    def add_binary_case(self):
        """
        add_binary_case
        """
        if self.binary_json is None:
            self.init_binary_json()
        self.binary_json.get("op_list").append(self.one_binary_case_info)
        self.one_binary_case_info = None

    def add_input_tensor(self, tensor, bin_filename):
        """
        add_input_tensor

        Parameters
        ----------
        tensor : dict
            tensor info

        Returns
        -------
        None
        """
        if self.one_binary_case_info is None:
            self.init_binary_case()

        self.one_binary_case_info.get("inputs").append(tensor)
        if isinstance(tensor, list):
            for dynamic_tensor in tensor:
                bin_filename.append(gen_filename_of_tensor(dynamic_tensor))
        else:
            bin_filename.append(gen_filename_of_tensor(tensor))

        return bin_filename


    def add_output_tensor(self, tensor, bin_filename):
        """
        add_output_tensor

        Parameters
        ----------
        tensor : dict
            tensor info

        Returns
        -------
        None
        """
        if self.one_binary_case_info is None:
            self.init_binary_case()

        self.one_binary_case_info.get("outputs").append(tensor)
        if isinstance(tensor, list):
            for dynamic_tensor in tensor:
                bin_filename.append(gen_filename_of_tensor(dynamic_tensor))
        else:
            bin_filename.append(gen_filename_of_tensor(tensor))

        return bin_filename


    def add_attr(self, attr_list, bin_filename):
        """
        add attr list to one_binary_case_info
        """
        if self.one_binary_case_info is None:
            self.init_binary_case()
        if attr_list != []:
            for attr in attr_list:
                bin_filename.append(str(attr.get("value")))
            self.one_binary_case_info["attrs"] = attr_list
        return bin_filename


    def dump_binary_json_to_file(self, file_path):
        """
        dump_binary_json_to_file
        """
        flags = os.O_WRONLY | os.O_CREAT
        modes = stat.S_IWUSR | stat.S_IRUSR
        with os.fdopen(os.open(file_path, flags, modes), 'w') as fp:
            fp.truncate()
            self.binary_json.get("op_list").sort(key=lambda x: x.get("bin_filename"))
            for i, kernel in enumerate(self.binary_json.get("op_list")):
                bin_filename = kernel.get("bin_filename")
                hash_md5 = hashlib.md5()
                hash_md5.update(bin_filename.encode())
                hash_bin_filename = hash_md5.hexdigest()
                op_bin_filename = self.op_type + "_" + str(hash_bin_filename)
                self.binary_json.get("op_list")[i]["bin_filename"] = op_bin_filename
            json.dump(self.binary_json, fp, indent=2)


#---------------------------------------------------------------------------------
#  binary_fuzz_json
def writer_config_csv(op_type, op_name, config_csv_path):
    """
    writer_config_csv
    """
    column = list()
    with open (config_csv_path) as f:
        read_csv = csv.reader(f)
        for row in read_csv:
            print(row)
            if row:
                column.append(row[0].replace("#", "").strip())
    if op_type not in column:
        flags = os.O_WRONLY | os.O_CREAT
        modes = stat.S_IWUSR | stat.S_IRUSR
        with os.fdopen(os.open(config_csv_path, flags, modes), 'a') as f:
            row = [op_type, op_name + ".json"]
            write_csv = csv.writer(f)
            write_csv.writerow(row)


def get_operator_func(csv_path):
    """
    get_operator_func
    """
    with open (csv_path) as f:
        f_csv = csv.DictReader(f)
        operator_func = {}
        for item in f_csv:
            func = item.get("file_name")
            func = func.replace(".py", "")
            func = func.replace("dynamic/", "")
            operator_func[item.get("op_type")] = func
    return operator_func


def fuzz_opinfo_cfg(op_type, soc_version, format_type, dtype_type, attrs, dynamic_list_tensor):
    """
    fuzz_opinfo_cfg
    """
    for soc in soc_version:
        op_name = convert_to_snake(op_type)
        op_ob = BinaryBase(op_type)
        cfg_soc = soc.lower()
        op_info_cfg = "./aic-" + cfg_soc + "-ops-info.json"
        csv_path = "./aic-" + cfg_soc + "-opc-info.csv"
        op_info_binary_cfg_path = PATH.BINARY_CONFIG_PATH + cfg_soc + "/" + op_type + "/"
        config_csv_path =  PATH.BINARY_CONFIG_PATH + "binary_config.csv"

        if not os.path.exists(csv_path):
            os.system("bash gen_opinfo_json_from_ini.sh {} {}".format(cfg_soc, op_info_cfg))
            os.system("python3 gen_opcinfo_from_opinfo.py {} {}".format(op_info_cfg, csv_path))
        operator_func = get_operator_func(csv_path)
        select_format = operator_func.get(op_type)

        is_gen = op_ob.gen_binary_json(op_info_cfg, format_type, dtype_type,
                                       attrs, dynamic_list_tensor, soc, select_format)
        if is_gen:
            try:
                os.makedirs(op_info_binary_cfg_path)
                op_info_binary_cfg = op_info_binary_cfg_path + op_name + ".json"
                op_ob.dump_binary_json_to_file(op_info_binary_cfg)
                print("[INFO] success, {} dump binary json in {}".format(op_type, soc))
                print("[INFO] new json = ", op_ob.binary_json)
            except FileExistsError:
                print("[Warning] {} binary config already exists in {}".format(op_type, soc))
                print("[Warning] new json = ", op_ob.binary_json)
                op_info_binary_cfg = op_info_binary_cfg_path + op_name + ".json"
                op_ob.dump_binary_json_to_file(op_info_binary_cfg)
                print("[INFO] success, {} dump binary json in {}".format(op_type, soc))
            writer_config_csv(op_type, op_name, config_csv_path)
        else:
            print("[ERROR]{} dump binary json fail in {}".format(op_type, soc))

        # do special filter
        if op_type == "TransData":
            op_info_binary_cfg = op_info_binary_cfg_path + op_name + ".json"
            binary_filter_for_transdata(op_info_binary_cfg, soc)
        if op_type == "SoftmaxV2":
            binary_filter_for_softmaxv2(op_info_binary_cfg, soc)


def get_cfg_attrs(var_attrs, enumerate_attrs):
    """
    get_cfg_attrs
    """
    attrs = {}
    if var_attrs is not None:
        var_attrs = var_attrs.strip(',').split(',')
        values = [None] * len(var_attrs)
        var_attrs = dict(zip(var_attrs, values))
        attrs.update(var_attrs)
    if enumerate_attrs is not None:
        enumerate_attrs = ast.literal_eval(enumerate_attrs)
        attrs.update(enumerate_attrs)
    return attrs


def binary_cfg(op_type, soc_version):
    """
    read binary_json_cfg
    """

    # mode dict
    format_mode = {"DEFAULT": BinaryBase.FORMAT_MODE_DEFAULT, "AGNOSTIC": BinaryBase.FORMAT_MODE_AGNOSTIC,
                   "FIX": BinaryBase.FORMAT_MODE_FIXED}
    dtype_mode = {"DEFAULT": BinaryBase.DTYPE_MODE_DEFAULT, "BYTE": BinaryBase.DTYPE_MODE_BYTE}

    # 读取ini文件
    cfg = configparser.ConfigParser()
    cfg.read("binary_json_cfg.ini")

    # 获取需要生成json的算子
    if op_type == "all":
        op_type = cfg.sections()
    else:
        op_type = op_type.strip(',').split(',')

    # 获取需要生成json的平台
    if soc_version == "all":
        soc_version = ["Ascend310", "Ascend310B", "Ascend610", "BS9SX1A", "Ascend310P",
                       "Ascend910", "Ascend910B", "Ascend910_95", "Hi3796CV300ES", "Hi3796CV300CS", "SD3403"]
    else:
        soc_version = soc_version.strip(',').split(',')

    # 生成算子的json
    for operator in op_type:
        try:
            items = dict(cfg.items(operator))
        except configparser.NoSectionError:
            sys.exit("[ERROR]{} not in binary_json_cfg.ini".format(operator))

        # get format_type
        format_type = items.get("format_type")
        if format_type is None:
            format_type = ["DEFAULT"]
        else:
            format_type = format_type.strip(',').split(',')
        for i, dtype in enumerate(format_type):
            format_type[i] = format_mode.get(dtype)

        # get dtype_type
        dtype_type = items.get("dtype_type")
        if dtype_type is None:
            dtype_type = ["DEFAULT"]
        else:
            dtype_type = dtype_type.strip(',').split(',')
        for i, dtype in enumerate(dtype_type):
            dtype_type[i] = dtype_mode.get(dtype)

        # get dynamic list tensor num
        dynamic_list_tensor = items.get("dynamic_list_tensor")
        dynamic_list_tensor = ast.literal_eval(dynamic_list_tensor) if dynamic_list_tensor else dynamic_list_tensor

        # get optional parameter
        nd_info = items.get("nd_info")
        var_attrs = items.get("var_attrs")
        enumerate_attrs = items.get("enumerate_attrs")
        attrs = get_cfg_attrs(var_attrs, enumerate_attrs)
        attrs = None if attrs == {} else attrs

        # fuzz json
        fuzz_opinfo_cfg(operator, soc_version, format_type, dtype_type, attrs, dynamic_list_tensor)


def auto_fuzz_all_binary_cfg(soc_version):
    """
    read binary_json_cfg
    """

    # mode dict
    format_mode = {"DEFAULT": BinaryBase.FORMAT_MODE_DEFAULT, "AGNOSTIC": BinaryBase.FORMAT_MODE_AGNOSTIC,
                   "FIX": BinaryBase.FORMAT_MODE_FIXED}
    dtype_mode = {"DEFAULT": BinaryBase.DTYPE_MODE_DEFAULT, "BYTE": BinaryBase.DTYPE_MODE_BYTE}

    # 读取ini文件
    cfg = configparser.ConfigParser()
    cfg.read("binary_json_cfg.ini")

    # 获取需要可以fuzzjson的算子
    op_type = cfg.sections()

    # 获取自动生成的算子列表
    f = open("./binary_auto_fuzz_json.ini")
    lines = f.readlines()
    lines = [line.strip() for line in lines]
    f.close()
    # 获取需要生成json的平台
    if soc_version == "all":
        soc_version = ["Ascend310", "Ascend310B", "Ascend610", "BS9SX1A", "Ascend310P",
                       "Ascend910", "Ascend910B", "Ascend910_95", "Hi3796CV300ES", "Hi3796CV300CS", "SD3403"]
    else:
        soc_version = soc_version.strip(',').split(',')

    # 生成算子的json
    for operator in op_type:
        # 不在自动刷新列表中，跳过刷新
        if operator not in lines:
            continue
        try:
            items = dict(cfg.items(operator))
        except configparser.NoSectionError:
            sys.exit("[ERROR]{} not in binary_json_cfg.ini".format(operator))

        # get format_type
        format_type = items.get("format_type")
        if format_type is None:
            format_type = ["DEFAULT"]
        else:
            format_type = format_type.strip(',').split(',')
        for i, dtype in enumerate(format_type):
            format_type[i] = format_mode.get(dtype)

        # get dtype_type
        dtype_type = items.get("dtype_type")
        if dtype_type is None:
            dtype_type = ["DEFAULT"]
        else:
            dtype_type = dtype_type.strip(',').split(',')
        for i, dtype in enumerate(dtype_type):
            dtype_type[i] = dtype_mode.get(dtype)

        # get dynamic list tensor num
        dynamic_list_tensor = items.get("dynamic_list_tensor")
        dynamic_list_tensor = ast.literal_eval(dynamic_list_tensor) if dynamic_list_tensor else dynamic_list_tensor

        # get optional parameter
        nd_info = items.get("nd_info")
        var_attrs = items.get("var_attrs")
        enumerate_attrs = items.get("enumerate_attrs")
        attrs = get_cfg_attrs(var_attrs, enumerate_attrs)
        attrs = None if attrs == {} else attrs

        # fuzz json
        fuzz_opinfo_cfg(operator, soc_version, format_type, dtype_type, attrs, dynamic_list_tensor)
