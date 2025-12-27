import onnx
import os
from onnx import helper
from onnx import TensorProto


def make_npu_ascend_quant_v2_onnx_int8():
    """v11"""
    inputs = helper.make_tensor_value_info('inputs', TensorProto.FLOAT, [6, 4])
    scales = helper.make_tensor_value_info('scales', TensorProto.FLOAT, [1])
    zero_points = helper.make_tensor_value_info('zero_points', TensorProto.FLOAT, [1])
    y = helper.make_tensor_value_info('y', TensorProto.INT8, [6, 4])
    node_def = helper.make_node(
        'NPUAscendQuantV2',
        inputs=['inputs', 'scales', 'zero_points'],
        outputs=['y'],
        dtype=2,
        axis=0,
        div_mode=False
    )

    graph = helper.make_graph(
        [node_def],
        'NPUAscendQuantV2_Graph',
        [inputs, scales, zero_points],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 1
    model.opset_import[0].domain = "npu"
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch + "/test_npu_ascend_quant_v2_case1_v11.onnx")


if __name__ == '__main__':
    make_npu_ascend_quant_v2_onnx_int8()
