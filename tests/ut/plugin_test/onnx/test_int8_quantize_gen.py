#!/usr/bin/python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""
test_int8_quantize_gen
"""

import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto


def make_quantize_case_1():
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 224, 224])
    Y = helper.make_tensor_value_info("Y", TensorProto.INT8, [2, 3, 224, 224])
    node_def = helper.make_node('Int8Quantize',
                                inputs=['X'],
                                outputs=['Y'],
                                y_scale=0.003921568859368563,
                                Y_zero_point=0,
                                )
    graph = helper.make_graph(
        [node_def],
        "test_quantize",
        [X],
        [Y],
    )

    model = helper.make_model(graph, producer_name="onnx_qauntize_test")
    model.opset_import[0].version = 11
    onnx.save(model, "./test_int8_quantize_case_1.onnx")


if __name__ == '__main__':
    make_quantize_case_1()
