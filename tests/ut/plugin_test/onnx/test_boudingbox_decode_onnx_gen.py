#!/usr/bin/python
# -*- coding: utf-8 -*-
# Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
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
import onnx
import numpy as np
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto


def make_boundingbox_decode_1():
    # Create a node (NodeProto)
    node_def = onnx.helper.make_node(
        'BoundingBoxDecode',
        inputs=['input1', 'input2'],
        outputs=['Y'],
        max_shape=[1216, 1216],
        means=[0.0, 0.0, 0.0, 0.0],
        stds=[1.0, 1.0, 1.0, 1.0],
        wh_ratio_clip=0.016
    )
    # Create the graph (GraphProto)
    graph_def = helper.make_graph(
        [node_def],
        'test_defrom_conv_1',
        inputs=[helper.make_tensor_value_info('input1', TensorProto.FLOAT, [5000, 4]),
                helper.make_tensor_value_info('input2', TensorProto.FLOAT, [5000, 4])],
        outputs=[helper.make_tensor_value_info(
            'Y', TensorProto.FLOAT, [5000, 4])]
    )
    # Create the model (ModelProto)
    model_def = helper.make_model(
        graph_def, producer_name='onnx-boundingbox_decode_1')
    model_def.opset_import[0].version = 11
    onnx.save(model_def, "./test_boundingbox_decode_1.onnx")

if __name__ == "__main__":
    make_boundingbox_decode_1()