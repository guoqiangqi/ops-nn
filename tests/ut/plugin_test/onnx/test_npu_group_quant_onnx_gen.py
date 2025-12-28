import onnx
import os
from onnx import helper
from onnx import TensorProto


def make_npu_group_quant_onnx_qint8():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [6, 4])
    scale = helper.make_tensor_value_info('scale', TensorProto.FLOAT, [4, 4])
    group_index = helper.make_tensor_value_info('group_index', TensorProto.FLOAT, [4])
    offset = helper.make_tensor_value_info('offset', TensorProto.INT32, [1])
    y = helper.make_tensor_value_info('y', TensorProto.INT8, [6, 4])
    node_def = helper.make_node(
        'NPUGroupQuant',
        inputs=['x', 'scale', 'group_index', 'offset'],
        outputs=['y'],
        dst_type=2
    )

    graph = helper.make_graph(
        [node_def],
        'NPUGroupQuant_Graph',
        [x, scale, group_index, offset],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 1
    model.opset_import[0].domain = "npu"
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch + "/test_npu_group_quant_case1_v11.onnx")


if __name__ == '__main__':
    make_npu_group_quant_onnx_qint8()
