import onnx
import numpy as np
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto

def export_mish():
    # Create one input (ValueInfoProto)
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [5, ])
  
    # Create one output (ValueInfoProto)
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [5, ])

    node = onnx.helper.make_node(
        'Mish',
        inputs=['x'],
        outputs=['y'])

    graph_def = helper.make_graph(
        [node],
        'test-model',
        [x],
        [y])

    # Create the model (ModelProto)
    model_def = helper.make_model(graph_def, producer_name='onnx-parser_test')

    onnx.checker.check_model(model_def)
    onnx.save(model_def, "./test_mish_onnx_case1.onnx")

if __name__ == '__main__':
    export_mish()