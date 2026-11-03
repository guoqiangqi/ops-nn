# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import numpy as np


def fused_bias_leakyrelu_forward(x, bias, negative_slope, scale):
    x = np.asarray(x, dtype=np.float32)
    bias = np.asarray(bias, dtype=np.float32)
    if bias.ndim != 1:
        raise ValueError("bias must be 1D")
    if bias.shape[0] != x.shape[1]:
        raise ValueError("bias.shape[0] must equal x.shape[1]")

    bias_reshaped = bias.reshape([-1 if d == 1 else 1 for d in range(x.ndim)])
    v = x + bias_reshaped

    y = np.where(v > 0.0, v, v * negative_slope)
    y = y * scale
    return y


def fused_bias_leakyrelu_backward(grad_output, forward_output, negative_slope, scale):
    grad_output = np.asarray(grad_output, dtype=np.float32)
    forward_output = np.asarray(forward_output, dtype=np.float32)

    mask = np.where(forward_output > 0.0, 1.0, negative_slope)
    grad_input = scale * grad_output * mask
    return grad_input


def grad_bias(grad_input):
    grad_input = np.asarray(grad_input, dtype=np.float32)
    axis = tuple(i for i in range(grad_input.ndim) if i != 1)
    db = grad_input.sum(axis=axis)
    return db


def pytorch_leaky_relu_backward(grad_output, x, negative_slope):
    grad_output = np.asarray(grad_output, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)

    mask = np.where(x > 0.0, 1.0, negative_slope)
    return grad_output * mask


def test_basic_forward():
    x = np.array([[1, -0.5], [1.0, -2.0], [0.3, -0.1]], dtype=np.float32)
    bias = np.array([0.1, 0.2], dtype=np.float32)
    scale = 2.0
    alpha = 0.2

    y = fused_bias_leakyrelu_forward(x, bias, alpha, scale)

    v = x + bias.reshape(1, 2)
    expected = np.where(v > 0.0, v, v * alpha) * scale
    assert np.allclose(y, expected), f"forward mismatch: {y} vs {expected}"


def test_forward_2d():
    np.random.seed(42)
    x = np.random.randn(3, 4).astype(np.float32)
    bias = np.random.randn(4).astype(np.float32)
    alpha = 0.2
    scale = np.sqrt(2.0)

    y = fused_bias_leakyrelu_forward(x, bias, alpha, scale)

    bias_r = bias.reshape(1, 4)
    v = x + bias_r
    expected = np.where(v > 0.0, v, v * alpha) * scale
    assert np.allclose(y, expected), "forward 2d mismatch"


def test_forward_4d():
    np.random.seed(42)
    x = np.random.randn(2, 3, 4, 5).astype(np.float32)
    bias = np.random.randn(3).astype(np.float32)
    alpha = 0.2
    scale = np.sqrt(2.0)

    y = fused_bias_leakyrelu_forward(x, bias, alpha, scale)

    bias_r = bias.reshape(1, 3, 1, 1)
    v = x + bias_r
    expected = np.where(v > 0.0, v, v * alpha) * scale
    assert np.allclose(y, expected), "forward 4d mismatch"


def test_backward_gradient():
    np.random.seed(42)
    grad_output = np.random.randn(2, 3, 4, 5).astype(np.float32)
    x = np.random.randn(2, 3, 4, 5).astype(np.float32)
    bias = np.random.randn(3).astype(np.float32)
    alpha = 0.2
    scale = np.sqrt(2.0)

    forward_output = fused_bias_leakyrelu_forward(x, bias, alpha, scale)
    grad_input = fused_bias_leakyrelu_backward(
        grad_output, forward_output, alpha, scale
    )

    mask = np.where(forward_output > 0.0, 1.0, alpha)
    expected = scale * grad_output * mask
    assert np.allclose(grad_input, expected), "backward gradient mismatch"


def test_mask_equivalence():
    np.random.seed(42)
    x = np.random.randn(3, 5, 6, 7).astype(np.float32)
    bias = np.random.randn(5).astype(np.float32)
    alpha = 0.2
    scale = np.sqrt(2.0)

    bias_r = bias.reshape(1, 5, 1, 1)
    v = x + bias_r
    forward_output = fused_bias_leakyrelu_forward(x, bias, alpha, scale)

    mask_from_input = v > 0.0
    mask_from_output = forward_output > 0.0
    assert np.array_equal(mask_from_input, mask_from_output), (
        "mask equivalence failed: out>0 must equal x+bias>0"
    )


def test_mask_equivalence_alpha_zero():
    np.random.seed(123)
    x = np.random.randn(2, 2, 3, 4).astype(np.float32)
    bias = np.array([0.0, 0.1], dtype=np.float32)
    alpha = 0.0
    scale = 1.0

    bias_r = bias.reshape(1, 2, 1, 1)
    v = x + bias_r
    forward_output = fused_bias_leakyrelu_forward(x, bias, alpha, scale)

    mask_from_input = v > 0.0
    mask_from_output = forward_output > 0.0
    assert np.array_equal(mask_from_input, mask_from_output), (
        "mask equivalence failed for alpha=0"
    )


def test_bias_gradient():
    np.random.seed(42)
    x = np.random.randn(2, 3, 4, 5).astype(np.float32)
    bias = np.random.randn(3).astype(np.float32)
    alpha = 0.2
    scale = np.sqrt(2.0)

    forward_output = fused_bias_leakyrelu_forward(x, bias, alpha, scale)
    grad_output = np.random.randn(2, 3, 4, 5).astype(np.float32)
    grad_input = fused_bias_leakyrelu_backward(
        grad_output, forward_output, alpha, scale
    )
    db = grad_bias(grad_input)

    expected_db = grad_input.sum(axis=(0, 2, 3))
    assert np.allclose(db, expected_db), "bias gradient mismatch"


def test_bias_gradient_2d():
    np.random.seed(42)
    grad_input = np.random.randn(10, 4).astype(np.float32)
    db = grad_bias(grad_input)

    expected_db = grad_input.sum(axis=0)
    assert np.allclose(db, expected_db), "bias gradient 2d mismatch"
    assert db.shape == (4,), f"bias shape mismatch: {db.shape}"


def test_second_order_gradient():
    np.random.seed(42)
    x = np.random.randn(2, 3, 4, 5).astype(np.float32)
    bias = np.random.randn(3).astype(np.float32)
    alpha = 0.2
    scale = np.sqrt(2.0)

    forward_output = fused_bias_leakyrelu_forward(x, bias, alpha, scale)

    gradgrad_input = np.random.randn(2, 3, 4, 5).astype(np.float32)
    gradgrad_out = fused_bias_leakyrelu_backward(
        gradgrad_input, forward_output, alpha, scale
    )

    mask = np.where(forward_output > 0.0, 1.0, alpha)
    expected = scale * gradgrad_input * mask
    assert np.allclose(gradgrad_out, expected), "second-order gradient mismatch"


def test_pytorch_comparison():
    np.random.seed(42)
    x = np.random.randn(3, 4, 5).astype(np.float32)
    grad_output = np.random.randn(3, 4, 5).astype(np.float32)
    alpha = 0.2

    pt_grad = pytorch_leaky_relu_backward(grad_output, x, alpha)

    mask = np.where(x > 0.0, 1.0, alpha)
    expected = grad_output * mask
    assert np.allclose(pt_grad, expected), "pytorch comparison mismatch"


def test_scale_factor():
    np.random.seed(42)
    x = np.random.randn(2, 2, 3, 3).astype(np.float32)
    bias = np.array([0.0, 0.0], dtype=np.float32)
    alpha = 0.2

    for scale in [1.0, 2.0, np.sqrt(2.0), 0.5]:
        forward_output = fused_bias_leakyrelu_forward(x, bias, alpha, scale)
        grad_output = np.random.randn(2, 2, 3, 3).astype(np.float32)
        grad_input = fused_bias_leakyrelu_backward(
            grad_output, forward_output, alpha, scale
        )

        mask = np.where(forward_output > 0.0, 1.0, alpha)
        expected = scale * grad_output * mask
        assert np.allclose(grad_input, expected), (
            f"scale factor test failed for scale={scale}"
        )


def test_no_bias():
    np.random.seed(42)
    x = np.random.randn(2, 3, 4, 4).astype(np.float32)
    bias = np.zeros(3, dtype=np.float32)
    alpha = 0.2
    scale = np.sqrt(2.0)

    y = fused_bias_leakyrelu_forward(x, bias, alpha, scale)
    y_no_bias = np.where(x > 0.0, x, x * alpha) * scale
    assert np.allclose(y, y_no_bias), "zero bias mismatch"


def test_integer_dimensions():
    np.random.seed(42)
    for shape in [(10, 4), (2, 3, 4), (1, 2, 3, 4), (2, 3, 4, 5, 6)]:
        x = np.random.randn(*shape).astype(np.float32)
        bias = np.ones(x.shape[1], dtype=np.float32)
        alpha = 0.2
        scale = 1.0

        y = fused_bias_leakyrelu_forward(x, bias, alpha, scale)
        grad_output = np.random.randn(*shape).astype(np.float32)
        grad_input = fused_bias_leakyrelu_backward(grad_output, y, alpha, scale)
        assert grad_input.shape == shape, f"shape mismatch for {shape}"


if __name__ == "__main__":
    test_basic_forward()
    test_forward_2d()
    test_forward_4d()
    test_backward_gradient()
    test_mask_equivalence()
    test_mask_equivalence_alpha_zero()
    test_bias_gradient()
    test_bias_gradient_2d()
    test_second_order_gradient()
    test_pytorch_comparison()
    test_scale_factor()
    test_no_bias()
    test_integer_dimensions()
    print("All tests passed: True")
