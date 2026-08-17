"""Quick verification script for quant_type/y_scale/FP16 API changes."""
import torch
import torch_npu
import cann_ops_nn.ops

def test_int8_dynamic():
    """Test INT8 dynamic with new API names (quant_type, y_scale)."""
    x = torch.randint(-127, 127, (16, 64), dtype=torch.int8).npu()
    weight_scale = torch.full((64,), 0.1, dtype=torch.float32).npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x, weight_scale=weight_scale, quant_type="dynamic",
    )
    assert y.dtype == torch.int8, f"y dtype: {y.dtype}"
    assert y_scale.dtype == torch.float32, f"y_scale dtype: {y_scale.dtype}"
    assert y.shape == (16, 32), f"y shape: {y.shape}"
    assert y_scale.shape == (16,), f"y_scale shape: {y_scale.shape}"
    print("[PASS] test_int8_dynamic: quant_type='dynamic', y_scale output OK")

def test_int8_static():
    """Test INT8 static with new API names."""
    x = torch.randint(-127, 127, (16, 64), dtype=torch.int8).npu()
    weight_scale = torch.full((64,), 0.1, dtype=torch.float32).npu()
    quant_scale = torch.tensor([1.0], dtype=torch.float32).npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x, weight_scale=weight_scale, quant_scale=quant_scale, quant_type="static",
    )
    assert y.dtype == torch.int8
    assert y.shape == (16, 32)
    print("[PASS] test_int8_static: quant_type='static', y_scale output OK")

def test_fp16_dynamic():
    """Test FP16 (new dtype) dynamic quant."""
    x = torch.randn(32, 128, dtype=torch.float16).npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x, quant_type="dynamic",
    )
    assert y.dtype == torch.int8, f"y dtype: {y.dtype}"
    assert y_scale.dtype == torch.float32, f"y_scale dtype: {y_scale.dtype}"
    assert y.shape == (32, 64), f"y shape: {y.shape}"
    assert y_scale.shape == (32,), f"y_scale shape: {y_scale.shape}"
    print("[PASS] test_fp16_dynamic: FLOAT16 input OK")

def test_bf16_dynamic():
    """Test BF16 still works with new API."""
    x = torch.randn(32, 128, dtype=torch.bfloat16).npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x, quant_type="dynamic",
    )
    assert y.dtype == torch.int8
    assert y.shape == (32, 64)
    print("[PASS] test_bf16_dynamic: BF16 still works")

def test_int32_dynamic():
    """Test INT32 still works with new API."""
    x = torch.randint(-100, 100, (32, 6144), dtype=torch.int32).npu()
    weight_scale = torch.ones(6144, dtype=torch.float32).npu()
    activation_scale = torch.ones(32, dtype=torch.float32).npu()

    y, y_scale = torch.ops.cann_ops_nn.dequant_situ_quant(
        x, weight_scale=weight_scale, activation_scale=activation_scale, quant_type="dynamic",
    )
    assert y.dtype == torch.int8
    assert y.shape == (32, 3072)
    print("[PASS] test_int32_dynamic: INT32 still works")

if __name__ == "__main__":
    test_int8_dynamic()
    test_int8_static()
    test_fp16_dynamic()
    test_bf16_dynamic()
    test_int32_dynamic()
    print("\n=== ALL TESTS PASSED ===")
