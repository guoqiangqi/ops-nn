import onnx
import os
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto

def export_ascendquant():
    # Create two input (ValueInfoProto)
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 8, 1, 1, 8])
  
    # Create one output (ValueInfoProto)
    y = helper.make_tensor_value_info('y', TensorProto.INT16, [1, 8, 2, 1, 8])

    node = helper.make_node(
        'AscendQuant',
        inputs=['x'],
        outputs=['y'],
        scale=1.0,
        offset=2.0,
        sqrt_mode=1,
        dst_type="INT16")

    graph_def = helper.make_graph(
        [node],
        'test_ascendquant',
        [x],
        [y])

    # Create the model (ModelProto)
    model_def = helper.make_model(graph_def, producer_name='onnx-parser_test')
    model_def.opset_import[0].version = 11
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model_def, current_patch + "/test_ascendquant_onnx_case1.onnx")

if __name__ == '__main__':
    export_ascendquant()

