import onnx
import os
from onnx import helper
from onnx import TensorProto


def make_geluv2_1():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [4, 8])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [4, 8])
    node_def = helper.make_node(
        'NPUGeluV2',
        inputs=['x'],
        approximate="none",
        outputs=['y'],
    )

    graph = helper.make_graph(
        [node_def],
        'NPUGeluV2_Graph',
        [x],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 1
    model.opset_import[0].domain = "npu"
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    print(current_patch)
    onnx.save(model, current_patch + "/model_test_npu_geluv2_case1_v1.onnx")

if __name__ == '__main__':
    make_geluv2_1()