import onnx
from onnx import helper
from onnx import TensorProto
import numpy as np
import os


def make_resize_v11():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])
    roi = helper.make_tensor('roi', TensorProto.FLOAT, [1], [1])
    scales = helper.make_tensor('scales', TensorProto.FLOAT, [4], [1, 1, 1, 1])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', 'roi', 'scales'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_half_pixel',
        mode='linear'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v11',
        [x],
        [y],
        [roi, scales]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 11
    onnx.save(model, "./test_resize_case_v11.onnx")

def make_resize_v12():
    """v12"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])
    roi = helper.make_tensor('roi', TensorProto.FLOAT, [1], [1])
    scales = helper.make_tensor('scales', TensorProto.FLOAT, [4], [1, 1, 1, 1])
    sizes = helper.make_tensor_value_info('sizes', TensorProto.INT64, [4])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', 'roi', 'scales', 'sizes'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_half_pixel',
        mode='nearest'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v12',
        [x, sizes],
        [y],
        [roi, scales],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 12
    onnx.save(model, "./test_resize_case_v12.onnx")

def make_resize_v11_dong():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])
    roi = helper.make_tensor_value_info('roi', TensorProto.FLOAT, [1])
    scales = helper.make_tensor_value_info('scales', TensorProto.FLOAT, [1, 1, 1, 1])
    sizes = helper.make_tensor('sizes', TensorProto.INT64, [4], [1, 1, 1, 1])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', 'roi', 'scales', 'sizes'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_half_pixel',
        mode='linear'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v11',
        [x, roi, scales],
        [y],
        [sizes],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 11
    onnx.save(model, "./test_resize_case_v11_dong.onnx")

def make_resize_v12_dong():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])
    roi = helper.make_tensor_value_info('roi', TensorProto.FLOAT, [1])
    scales = helper.make_tensor_value_info('scales', TensorProto.FLOAT, [4,])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', 'roi', 'scales'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_half_pixel',
        mode='nearest'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v11',
        [x, roi, scales],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 12
    onnx.save(model, "./test_resize_case_v12_dong.onnx")

def make_resize_error():
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 1, 1])
    roi = helper.make_tensor_value_info('roi', TensorProto.FLOAT, [1,])
    scales = helper.make_tensor_value_info('scales', TensorProto.FLOAT, [4,])
    sizes = helper.make_tensor_value_info('sizes', TensorProto.INT64, [4,])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', '', 'scales'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_pixel',
        mode='linerqa'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v11',
        [x, roi, scales],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 12
    onnx.save(model, "./test_resize_case_error.onnx")


def make_resize_v10():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])
    scales = helper.make_tensor('scales', TensorProto.FLOAT, [4], [1, 1, 1, 1])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', 'scales'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_half_pixel',
        mode='linear'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v10',
        [x],
        [y],
        [scales]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 10
    onnx.save(model, "./test_resize_case_v10.onnx")

def make_resize_v10_1():
    """v11"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])
    scales = helper.make_tensor('scales', TensorProto.FLOAT, [4], [1, 1, 1, 1])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', 'scales'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_half_pixel',
        mode='nearest'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v10',
        [x],
        [y],
        [scales]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 10
    onnx.save(model, "./test_resize_case_v10_1.onnx")

def make_resize_v13_nullptr_sizes():
    """v13"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [2, 32, 2, 2, 32])
    scales = helper.make_tensor('scales', TensorProto.FLOAT, [5], [1.0, 1.0, 2.0, 2.0, 2.0])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [2, 32, 4, 4, 64])

    node_def = helper.make_node(
        'Resize',
        inputs=["x", "", "scales", ""],
        outputs=["y"],
        mode='linear'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v13',
        [x],
        [y],
        [scales]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 13
    onnx.save(model, "./test_resize_v13_nullptr_sizes.onnx")

def make_resize_v17_empty_roi_and_scales():
    """v17"""
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])
    sizes = helper.make_tensor_value_info('sizes', TensorProto.INT64, [4])
    y = helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 1, 4, 4])
    node_def = helper.make_node(
        'Resize',
        inputs=['x', '', '', 'sizes'],
        outputs=['y'],
        coordinate_transformation_mode='pytorch_half_pixel',
        mode='cubic'
    )

    graph = helper.make_graph(
        [node_def],
        'Resize_v17',
        [x, sizes],
        [y],
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 17
    current_path = os.path.abspath(__file__)
    idx = current_path.rfind('/')
    current_path = current_path[:idx]
    onnx.save(model, current_path + "/test_resize_case_v17_empty_roi_and_scales.onnx")


if __name__ == '__main__':
    make_resize_v11()
    make_resize_v12()
    make_resize_v11_dong()
    make_resize_v12_dong()
    make_resize_error()
    make_resize_v10_1()
    make_resize_v10()
    make_resize_v13_nullptr_sizes()
    make_resize_v17_empty_roi_and_scales()
