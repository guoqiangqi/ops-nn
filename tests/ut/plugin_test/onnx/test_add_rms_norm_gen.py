import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto
import os


def make_add_rms_norm_onnx():
    x1 = helper.make_tensor_value_info('x1', TensorProto.FLOAT, [128, 64, 128])
    x2 = helper.make_tensor_value_info('x2', TensorProto.FLOAT, [128, 64, 128])
    gamma = helper.make_tensor_value_info('gamma', TensorProto.FLOAT, [128, ])

    # Create one output (ValueInfoProto)
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [128, 64, 128])
    rstd = helper.make_tensor_value_info('rstd', TensorProto.FLOAT, [128, 64])
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [128, 64, 128])

    node = onnx.helper.make_node(
        'NPUAddRmsNorm',
        inputs=['x1', 'x2', 'gamma'],
        outputs=['y', 'rstd', 'x'])

    graph_def = helper.make_graph(
        [node],
        'test_add_rms_norm',
        inputs=[x1, x2, gamma],
        outputs=[y, rstd, x])

    # Create the model (ModelProto)
    model_def = helper.make_model(graph_def, producer_name='onnx-parser_test')
    model_def.opset_import[0].version = 11

    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]

    # onnx.checker.check_model(model_def)
    onnx.save(model_def, current_patch + "/model_add_rms_norm.onnx")


if __name__ == '__main__':
    make_add_rms_norm_onnx()
