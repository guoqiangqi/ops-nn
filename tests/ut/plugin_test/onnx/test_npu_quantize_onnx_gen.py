import onnx
import os
from onnx import helper
from onnx import TensorProto


def make_npu_quantize_onnx_qint8():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [10, 1])
    scale = helper.make_tensor_value_info('scale', TensorProto.FLOAT, [1])
    offset = helper.make_tensor_value_info('offset', TensorProto.INT8, [1])
    y = helper.make_tensor_value_info('y', TensorProto.INT8, [10, 1])
    node_def = helper.make_node(
        'NPUQuantize',
        inputs=['x', 'scale', 'offset'],
        outputs=['y'],
        dtype=2,
        axis=2
    )

    graph = helper.make_graph(
        [node_def],
        'NPUQuantize_Graph',
        [x, scale, offset],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 1
    model.opset_import[0].domain = "npu"
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch + "/test_npu_quantize_case1_v11.onnx")

def make_npu_quantize_onnx_qint32():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [10, 1])
    scale = helper.make_tensor_value_info('scale', TensorProto.FLOAT, [1])
    offset = helper.make_tensor_value_info('offset', TensorProto.INT8, [1])
    y = helper.make_tensor_value_info('y', TensorProto.INT8, [10, 1])
    node_def = helper.make_node(
        'NPUQuantize',
        inputs=['x', 'scale', 'offset'],
        outputs=['y'],
        dtype=3,
        axis=2
    )

    graph = helper.make_graph(
        [node_def],
        'NPUQuantize_Graph',
        [x, scale, offset],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 1
    model.opset_import[0].domain = "npu"
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch + "/test_npu_quantize_case1_v12.onnx")

def make_npu_quantize_onnx_quint8():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [10, 1])
    scale = helper.make_tensor_value_info('scale', TensorProto.FLOAT, [1])
    offset = helper.make_tensor_value_info('offset', TensorProto.INT8, [1])
    y = helper.make_tensor_value_info('y', TensorProto.INT8, [10, 1])
    node_def = helper.make_node(
        'NPUQuantize',
        inputs=['x', 'scale', 'offset'],
        outputs=['y'],
        dtype=4,
        axis=2
    )

    graph = helper.make_graph(
        [node_def],
        'NPUQuantize_Graph',
        [x, scale, offset],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 1
    model.opset_import[0].domain = "npu"
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch + "/test_npu_quantize_case1_v13.onnx")

if __name__ == '__main__':
    make_npu_quantize_onnx_qint8()
    make_npu_quantize_onnx_qint32()
    make_npu_quantize_onnx_quint8()