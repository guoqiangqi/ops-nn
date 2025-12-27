import sys
import os
import onnx
from onnx import helper
from onnx import AttributeProto, TensorProto, GraphProto

def test_basic_lstm_inplace_fill_window_cache_case_quantint16():
    "test_basic_lstm_inplace_fill_window_cache_case: quant to int16"
    SEQ_LENGTH = 1
    NUM_DIRECTION = 1
    BATCH_SIZE = 1
    INPUT_SIZE = 64
    HIDDEN_SIZE = 128

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT16, [SEQ_LENGTH, BATCH_SIZE, INPUT_SIZE])
    w = helper.make_tensor_value_info("w", TensorProto.INT8, [NUM_DIRECTION, 4*HIDDEN_SIZE, INPUT_SIZE])
    r = helper.make_tensor_value_info("r", TensorProto.INT8, [NUM_DIRECTION, 4*HIDDEN_SIZE, HIDDEN_SIZE])
    h = helper.make_tensor_value_info("h", TensorProto.FLOAT16, [NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])
    c = helper.make_tensor_value_info("c", TensorProto.FLOAT16, [NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])
    b = helper.make_tensor_value_info("b", TensorProto.INT32, [NUM_DIRECTION, 8*HIDDEN_SIZE])
    sequence_lens = helper.make_tensor_value_info("sequence_lens", TensorProto.INT32, [BATCH_SIZE])
    clean_cache = helper.make_tensor_value_info("clean_cache", TensorProto.BOOL, [False])
    deq_scale = helper.make_tensor_value_info("deq_scale", TensorProto.UINT64, [8*HIDDEN_SIZE])

    y = helper.make_tensor_value_info("y", TensorProto.FLOAT16, [SEQ_LENGTH, NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])
    h_out = helper.make_tensor_value_info("h_out", TensorProto.FLOAT16, [NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])
    c_out = helper.make_tensor_value_info("c_out", TensorProto.FLOAT16, [NUM_DIRECTION, BATCH_SIZE, HIDDEN_SIZE])

    node_def = helper.make_node(
        op_type="BasicLSTMInplaceFillWindowCache",
        inputs=["x", "w","r","h","c","b","sequence_lens","clean_cache","deq_scale"],
        outputs=["y","h_out","c_out"],
        hidden_size=HIDDEN_SIZE,
        activation_alpha={},
        activation_beta={},
        activations={},
        clip=-1.0,
        direction="forward",
        input_forget=0,
        quant_scale_x=1.0,
        quant_offset_x=1.0,
        quant_sqrt_mode_x=False,
        quant_scale_h=1.0,
        quant_offset_h=1.0,
        quant_sqrt_mode_h=False,
        quant_dtype=6
    )

    graph = helper.make_graph(
        nodes=[node_def],
        name="test_BasicLSTMInplaceFillWindowCache_graph",
        inputs=[x, w, r, h, c, b, sequence_lens, clean_cache, deq_scale],
        outputs=[y, h_out, c_out]
    )

    model = helper.make_model(graph, producer_name="onnx-parser_test")
    model.opset_import[0].version = 11
    current_patch = os.path.abspath(__file__)
    idx = current_patch.rfind('/')
    current_patch = current_patch[:idx]
    onnx.save(model, current_patch +"/test_basic_lstm_inplace_fill_window_cache_case_000.onnx")


if __name__ == "__main__":
    test_basic_lstm_inplace_fill_window_cache_case_quantint16()