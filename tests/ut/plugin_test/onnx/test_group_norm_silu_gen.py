import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto


def make_group_norm_silu():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [5, 4, 3, 3])
    x1 = helper.make_tensor_value_info('gamma', TensorProto.FLOAT, [4])
    x2 = helper.make_tensor_value_info('beta', TensorProto.FLOAT, [4])
    output = helper.make_tensor_value_info('y', TensorProto.FLOAT, [5, 4, 3, 3])
    output1 = helper.make_tensor_value_info('mean', TensorProto.FLOAT, [5, 2])
    output2 = helper.make_tensor_value_info('rstd', TensorProto.FLOAT, [5, 2])

    # Create two node
    node = helper.make_node(
        'NPUGroupNormSilu',
        ['x', 'x1', 'x2'],
        ['output', 'output1', 'output2'],
        2, 0.00001
    )

    # Create the graph (GraphProto)
    graph_def = helper.make_graph(
        nodes=[node],
        'test_npu_group_norm_silu',
        inputs=[x,x1,x2],
        outputs=[output, output1, output2],
    )

    model_def = helper.make_model(graph_def, producer_name='onnx-parser-onnx')
    model_def.opset_import[0].version = 11
    onnx.save(model_def, "./test_npu_group_norm_silu.onnx")


if __name__ == '__main__':
    make_group_norm_silu()
