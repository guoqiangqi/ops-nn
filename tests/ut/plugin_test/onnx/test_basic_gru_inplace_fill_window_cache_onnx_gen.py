import sys
import os
import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto

SEQ_LENGTH = 1
NUM_DIRECTION = 1
BATCH_SIZE = 1
INPUT_SIZE = 114
HIDDEN_SIZE = 114
NANO_CUBE_N_SIZE = 16

def test_basic_gru_inplace_fill_window_cache_case_quantint16():
    "test_basic_gru_inplace_fill_window_cache_case: quant to int16"
    hiddensize_align = ((HIDDEN_SIZE + NANO_CUBE_N_SIZE - 1) // NANO_CUBE_N_SIZE) * NANO_CUBE_N_SIZE
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [SEQ_LENGTH, BATCH_SIZE, INPUT_SIZE])
    w = helper.make_tensor_value_info("w", TensorProto.INT8, [NUM_DIRECTION, 3*HIDDEN_SIZE, INPUT_SIZE])
    r = helper.make_tensor_value_info("r", TensorProto.INT8, [NUM_DIRECTION, 3*HIDDEN_SIZE, HIDDEN_SIZE])
    h = helper.make_tensor_value_info("h", TensorProto.FLOAT16, [NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])
    b = helper.make_tensor_value_info("b", TensorProto.INT32, [NUM_DIRECTION, 6*HIDDEN_SIZE])
    sequence_lens = helper.make_tensor_value_info("sequence_lens", TensorProto.INT32, [SEQ_LENGTH])
    clean_cache = helper.make_tensor_value_info("clean_cache", TensorProto.INT32, [BATCH_SIZE])
    deq_scale = helper.make_tensor_value_info("deq_scale", TensorProto.UINT64, [6*hiddensize_align])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [SEQ_LENGTH, NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])
    h_out = helper.make_tensor_value_info("h_out", TensorProto.FLOAT16, [NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])
    node_def = helper.make_node(
        op_type="BasicGRUInplaceFillWindowCache",
        inputs=["x","w","r","h","b","sequence_lens","clean_cache","deq_scale"],
        outputs=["y","h_out"],
        hidden_size=HIDDEN_SIZE,
        activation_alpha={},
        activation_beta={},
        activations={},
        clip=-1.0,
        direction="forward",
        linear_before_reset=1,
        quant_scale_x=1.0,
        quant_offset_x=0.0,
        quant_sqrt_mode_x=True,
        quant_scale_h=1.0,
        quant_offset_h=0.0,
        quant_sqrt_mode_h=True,
        quant_dtype=6
    )

    graph = helper.make_graph(
        nodes=[node_def],
        name="test_BasicGRUInplaceFillWindowCache_graph",
        inputs=[x, w, r, h, b, sequence_lens, clean_cache, deq_scale],
        outputs=[y, h_out]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 11
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch +"/test_basic_gru_inplace_fill_window_cache_case_000.onnx")


if __name__ == "__main__":
    test_basic_gru_inplace_fill_window_cache_case_quantint16()