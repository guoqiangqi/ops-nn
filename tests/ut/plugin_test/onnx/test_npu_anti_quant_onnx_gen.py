import onnx
import os
from onnx import helper
from onnx import TensorProto


def make_npu_anti_quant_onnx():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.INT8, [10, 1])
    scale = helper.make_tensor_value_info('scale', TensorProto.FLOAT, [1])
    offset = helper.make_tensor_value_info('offset', TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT16, [10, 1])
    node_def = helper.make_node(
        'NPUAntiQuant',
        inputs=['x', 'scale', 'offset'],
        outputs=['y'],
        dst_dtype = 1
    )

    graph = helper.make_graph(
        [node_def],
        'NPUAntiQuant_Graph',
        [x, scale, offset],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 1
    model.opset_import[0].domain = "npu"
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch + "/test_npu_anti_quant_case1_v11.onnx")

if __name__ == '__main__':
    make_npu_anti_quant_onnx()