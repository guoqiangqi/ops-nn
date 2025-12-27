import onnx
from onnx import helper
import os


def make_dynamic_quant():
    print("start gen dynamic_quant onnx file")
    node = helper.make_node('NPUDynamicQuant',
                            inputs=["x", "smooth_scales"],
                            outputs=["y", "scale"])
    graph = helper.make_graph(
        nodes=[node],
        name="test_DynamicQuant",
        inputs=[helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT16, [1, 128, 1024]),
                helper.make_tensor_value_info("smooth_scales", onnx.TensorProto.FLOAT16, [1024])],
        outputs=[helper.make_tensor_value_info("y", onnx.TensorProto.INT8, [1, 128, 1024]),
                 helper.make_tensor_value_info("scale", onnx.TensorProto.FLOAT, [1, 128])]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 11
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]

    onnx.save(model, current_patch + "/model_npu_dynamic_quant.onnx")
    print("end gen dynamic_quant onnx file")

if __name__ == '__main__':
    make_dynamic_quant()
