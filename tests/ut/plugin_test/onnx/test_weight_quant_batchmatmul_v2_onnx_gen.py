import onnx
import os
from onnx import helper
from onnx import TensorProto


def make_weight_quant_batchmatmul_v2_v11():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.BFLOAT16, [8192, 328])
    weight = helper.make_tensor_value_info('weight', TensorProto.INT8, [320, 256])
    antiquant_scale = helper.make_tensor_value_info('antiquant_scale', TensorProto.BFLOAT16, [1, 256])
    antiquant_offset = helper.make_tensor_value_info('antiquant_offset', TensorProto.BFLOAT16, [1, 256])
    y = helper.make_tensor_value_info('y', TensorProto.BFLOAT16, [8192, 256])
    node_def = helper.make_node(
        'NPUWeightQuantBatchMatmulV2',
        inputs=['x', 'antiquant_scale', 'antiquant_offset', 'weight'],
        outputs=['y'],
        antiquant_group_size = 0
    )

    graph = helper.make_graph(
        [node_def],
        'NPUWeightQuantBatchMatmulV2',
        [x, antiquant_scale, antiquant_offset, weight],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 11
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch + "/test_weight_quant_batchmatmul_v2_case_v11.onnx")

if __name__ == '__main__':
    make_weight_quant_batchmatmul_v2_v11()