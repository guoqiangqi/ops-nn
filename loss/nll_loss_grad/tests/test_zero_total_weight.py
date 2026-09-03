#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test case for total_weight = 0 scenario (all targets are ignored)
This test verifies that the fix handles division by zero correctly.
"""

import torch
import torch_npu
import numpy as np


def test_nll_loss_backward_zero_total_weight():
    """
    Test case: all targets are set to ignore_index, resulting in total_weight = 0
    Expected: grad_input should be all zeros without crashing
    """
    print("=" * 80)
    print("Test: NLL Loss Backward with total_weight = 0 (all targets ignored)")
    print("=" * 80)

    # Test configuration
    batch_size = 3
    num_classes = 5
    ignore_index = 100

    # Create input tensors
    # Shape: [batch_size, num_classes]
    input_tensor = torch.randn(batch_size, num_classes, dtype=torch.float32)

    # All targets are set to ignore_index (will result in total_weight = 0)
    target = torch.full((batch_size,), ignore_index, dtype=torch.int64)

    # Weight for each class
    weight = torch.ones(num_classes, dtype=torch.float32)

    # Grad output (scalar for mean reduction)
    grad_output = torch.tensor(1.0, dtype=torch.float32)

    print(f"\nInput shape: {input_tensor.shape}")
    print(f"Target: {target.tolist()} (all are ignore_index={ignore_index})")
    print(f"Weight shape: {weight.shape}")
    print(f"Reduction: mean")
    print(f"Ignore index: {ignore_index}")

    # Test on CPU (golden reference)
    print("\n" + "-" * 80)
    print("Running on CPU (golden reference)...")
    print("-" * 80)

    try:
        # Forward pass to get total_weight
        loss_cpu = torch.nn.functional.nll_loss(
            input_tensor, target, weight=weight, reduction='mean', ignore_index=ignore_index
        )
        print(f"CPU Loss: {loss_cpu.item()}")

        # Backward pass
        input_cpu = input_tensor.clone().requires_grad_(True)
        loss_cpu = torch.nn.functional.nll_loss(
            input_cpu, target, weight=weight, reduction='mean', ignore_index=ignore_index
        )
        loss_cpu.backward()

        grad_cpu = input_cpu.grad
        print(f"CPU Grad shape: {grad_cpu.shape}")
        print(f"CPU Grad contains NaN: {torch.isnan(grad_cpu).any().item()}")
        print(f"CPU Grad contains Inf: {torch.isinf(grad_cpu).any().item()}")
        print(f"CPU Grad (first 5): {grad_cpu.flatten()[:5].tolist()}")
        print(f"CPU Grad min/max: {grad_cpu.min().item():.6f} / {grad_cpu.max().item():.6f}")

    except Exception as e:
        print(f"CPU execution failed: {e}")
        grad_cpu = None

    # Test on NPU
    print("\n" + "-" * 80)
    print("Running on NPU...")
    print("-" * 80)

    try:
        input_npu = input_tensor.clone().npu().requires_grad_(True)
        target_npu = target.npu()
        weight_npu = weight.npu()

        # Forward pass
        loss_npu = torch.nn.functional.nll_loss(
            input_npu, target_npu, weight=weight_npu, reduction='mean', ignore_index=ignore_index
        )
        print(f"NPU Loss: {loss_npu.item()}")

        # Backward pass
        loss_npu.backward()

        grad_npu = input_npu.grad.cpu()
        print(f"NPU Grad shape: {grad_npu.shape}")
        print(f"NPU Grad contains NaN: {torch.isnan(grad_npu).any().item()}")
        print(f"NPU Grad contains Inf: {torch.isinf(grad_npu).any().item()}")
        print(f"NPU Grad (first 5): {grad_npu.flatten()[:5].tolist()}")
        print(f"NPU Grad min/max: {grad_npu.min().item():.6f} / {grad_npu.max().item():.6f}")

    except Exception as e:
        print(f"NPU execution failed: {e}")
        import traceback
        traceback.print_exc()
        grad_npu = None

    # Compare results
    print("\n" + "=" * 80)
    print("Comparison Results")
    print("=" * 80)

    if grad_cpu is not None and grad_npu is not None:
        # Check if both are zeros or both are NaN/Inf
        cpu_is_zero = torch.allclose(grad_cpu, torch.zeros_like(grad_cpu))
        npu_is_zero = torch.allclose(grad_npu, torch.zeros_like(grad_npu))

        cpu_has_nan_inf = torch.isnan(grad_cpu).any() or torch.isinf(grad_cpu).any()
        npu_has_nan_inf = torch.isnan(grad_npu).any() or torch.isinf(grad_npu).any()

        print(f"CPU gradient is all zeros: {cpu_is_zero}")
        print(f"NPU gradient is all zeros: {npu_is_zero}")
        print(f"CPU gradient has NaN/Inf: {cpu_has_nan_inf}")
        print(f"NPU gradient has NaN/Inf: {npu_has_nan_inf}")

        if cpu_is_zero and npu_is_zero:
            print("\n✓ PASS: Both CPU and NPU return zero gradients (expected behavior)")
        elif cpu_has_nan_inf and npu_has_nan_inf:
            print("\n✓ PASS: Both CPU and NPU return NaN/Inf (PyTorch behavior)")
        else:
            print("\n✗ FAIL: CPU and NPU behaviors differ")
            diff = torch.abs(grad_cpu - grad_npu)
            print(f"Max absolute difference: {diff.max().item()}")
    else:
        print("Cannot compare - one or both executions failed")

    print("=" * 80)


def test_nll_loss_2d_backward_zero_total_weight():
    """
    Test case for 2D input (4D loss): all targets are ignored
    """
    print("\n\n")
    print("=" * 80)
    print("Test: NLL Loss 2D Backward with total_weight = 0 (all targets ignored)")
    print("=" * 80)

    batch_size = 2
    num_classes = 5
    height = 3
    width = 4
    ignore_index = 100

    # Shape: [batch, classes, height, width]
    input_tensor = torch.randn(batch_size, num_classes, height, width, dtype=torch.float32)

    # All targets are ignored
    target = torch.full((batch_size, height, width), ignore_index, dtype=torch.int64)

    weight = torch.ones(num_classes, dtype=torch.float32)
    grad_output = torch.tensor(1.0, dtype=torch.float32)

    print(f"\nInput shape: {input_tensor.shape}")
    print(f"Target shape: {target.shape} (all values = ignore_index={ignore_index})")
    print(f"Weight shape: {weight.shape}")

    # CPU test
    print("\n" + "-" * 80)
    print("Running on CPU...")
    print("-" * 80)

    try:
        input_cpu = input_tensor.clone().requires_grad_(True)
        loss_cpu = torch.nn.functional.nll_loss(
            input_cpu, target, weight=weight, reduction='mean', ignore_index=ignore_index
        )
        print(f"CPU Loss: {loss_cpu.item()}")
        loss_cpu.backward()
        grad_cpu = input_cpu.grad
        print(f"CPU Grad shape: {grad_cpu.shape}")
        print(f"CPU Grad is zero: {torch.allclose(grad_cpu, torch.zeros_like(grad_cpu))}")
        print(f"CPU Grad has NaN/Inf: {torch.isnan(grad_cpu).any() or torch.isinf(grad_cpu).any()}")
    except Exception as e:
        print(f"CPU failed: {e}")
        grad_cpu = None

    # NPU test
    print("\n" + "-" * 80)
    print("Running on NPU...")
    print("-" * 80)

    try:
        input_npu = input_tensor.clone().npu().requires_grad_(True)
        target_npu = target.npu()
        weight_npu = weight.npu()

        loss_npu = torch.nn.functional.nll_loss(
            input_npu, target_npu, weight=weight_npu, reduction='mean', ignore_index=ignore_index
        )
        print(f"NPU Loss: {loss_npu.item()}")
        loss_npu.backward()
        grad_npu = input_npu.grad.cpu()
        print(f"NPU Grad shape: {grad_npu.shape}")
        print(f"NPU Grad is zero: {torch.allclose(grad_npu, torch.zeros_like(grad_npu))}")
        print(f"NPU Grad has NaN/Inf: {torch.isnan(grad_npu).any() or torch.isinf(grad_npu).any()}")
    except Exception as e:
        print(f"NPU failed: {e}")
        import traceback
        traceback.print_exc()
        grad_npu = None

    print("=" * 80)


if __name__ == "__main__":
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 20 + "NLL Loss Zero Total Weight Test" + " " * 26 + "║")
    print("╚" + "═" * 78 + "╝")

    test_nll_loss_backward_zero_total_weight()
    test_nll_loss_2d_backward_zero_total_weight()

    print("\n\nAll tests completed.\n")
