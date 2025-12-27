import os
import onnx
from onnx import helper, TensorProto

def make_quant_batch_matmul_onnx():
    input1 = helper.make_tensor_value_info('input1', TensorProto.INT8, [2, 128, 2048])
    weight = helper.make_tensor_value_info('weight1', TensorProto.INT8, [2048, 128])
    scale = helper.make_tensor_value_info('scale1', TensorProto.INT64, [128])
    output = helper.make_tensor_value_info('output', TensorProto.FLOAT16, [2, 128])

    node_def = helper.make_node(
                op_type='QuantBatchMatMul',
                inputs=['input1', 'weight1', 'scale1'],
                outputs=['output'],
                name='QuantBatchMatMul'
            )
    graph_def = helper.make_graph(
        name='quant_matmul_op',
        inputs=[input1, weight, scale],
        outputs=[output],
        nodes=[node_def]
    )

    model_def = helper.make_model(graph_def, producer_name='quant_matmul')
    model_def.opset_import.extend([helper.make_opsetid('', 13)])
    current_path = os.path.abspath(__file__)
    index = current_path.rfind('/')
    relat_current_path = current_path[:index]

    onnx.save(model_def, relat_current_path + '/model_quant_batch_matmulV3.onnx')

if __name__ == '__main__':
    make_quant_batch_matmul_onnx()
