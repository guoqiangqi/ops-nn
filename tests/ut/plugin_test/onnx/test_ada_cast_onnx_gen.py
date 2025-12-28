import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto


def make_ada_cast_case_1():
    x = helper.make_tensor_value_info('x', TensorProto.UINT16, [1, 512, 512, 3])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT16, [1, 512, 512, 3])
    node_def = helper.make_node('AdaCast',
                                inputs=['x'],
                                outputs=['y'],
                                pixel=65535
                                )
    graph = helper.make_graph(
        [node_def],
        "test_ada_cast_case_1",
        [x],
        [y]
    )

    model = helper.make_model(graph, producer_name="onnx-ada_cast_test")
    model.opset_import[0].version = 11
    onnx.save(model, "./test_ada_cast_case_1.onnx")



if __name__ == '__main__':
    make_ada_cast_case_1()
