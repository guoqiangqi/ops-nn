import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto


def make_rms_norm_onnx():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [128, 64, 128])
    gamma = helper.make_tensor_value_info('gamma', TensorProto.FLOAT, [128, ])

    # Create one output (ValueInfoProto)
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [128, 64, 128])
    rstd = helper.make_tensor_value_info('rstd', TensorProto.FLOAT, [128, 64])

    node = onnx.helper.make_node(
        'NPURmsNorm',
        inputs=['x', 'gamma'],
        outputs=['y', 'rstd'])

    graph_def = helper.make_graph(
        [node],
        'test_rms_norm',
        inputs=[x, gamma],
        outputs=[y, rstd])

    # Create the model (ModelProto)
    model_def = helper.make_model(graph_def, producer_name='onnx-parser_test')
    model_def.opset_import[0].version = 11

    # onnx.checker.check_model(model_def)
    onnx.save(model_def, "./model_rms_norm.onnx")


if __name__ == '__main__':
    make_rms_norm_onnx()
