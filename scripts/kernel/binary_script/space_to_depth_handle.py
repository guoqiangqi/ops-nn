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

def space_to_depth_out(op_type, op_json, soc, select_format):
    inputs = [
        {'name': 'x', 'index': 0,
         'dtype': ["int8", "int16", "int32", "uint8", "uint16", "uint32", "uint64", "int64", "float16", "float32"],
         'format': ["NHWC", "NHWC", "NHWC", "NHWC", "NHWC", "NHWC", "NHWC", "NHWC","NHWC", "NHWC"],
         'paramType': 'required'},
         None
    ]
    outputs = [
        {'name': 'y', 'index': 0,
         'dtype': ["int8", "int16", "int32", "uint8", "uint16", "uint32", "uint64", "int64", "float16", "float32"],
         'format': ["NHWC", "NHWC", "NHWC", "NHWC", "NHWC", "NHWC", "NHWC", "NHWC","NHWC", "NHWC"],
         'paramType': 'required'},
    ]
    attrs = [{'name': 'block_size', 'dtype': 'int'}, {'name': 'data_format', 'dtype': 'string'}]
    return inputs, outputs, attrs
