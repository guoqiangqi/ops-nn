import onnx
from onnx import helper, TensorProto


def test_unique_onnx(version, dim, sorted=1):
    node = helper.make_node("Unique",
                            inputs=['X'],
                            outputs=['Y', 'indices',
                                     "inverse_indices", 'counts'],
                            sorted=sorted,
                            name='unique_1')

    graph = helper.make_graph(
        nodes=[node],
        name='test_unique',
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, dim)],
        outputs=[
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, [-1]),
            helper.make_tensor_value_info("indices", TensorProto.INT64, [-1]),
            helper.make_tensor_value_info("inverse_indices", TensorProto.INT64, [-1]),
            helper.make_tensor_value_info("counts", TensorProto.INT64, [-1])
        ]
    )

    model = helper.make_model(graph, producer_name='onnx_unique_test_1')
    model.opset_import[0].version = version
    onnx.save(model, f"./test_unique_{len(dim)}d_sorted.onnx")


if __name__ == "__main__":
    dims = [[-1], [-1, -1], [-1, -1, -1, -1]]

    for dim in dims:
        test_unique_onnx(16, dim)
