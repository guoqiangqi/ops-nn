"""Device regression: optional pre-weight origin must not change MX quantization."""

import importlib

import pytest
import torch


@pytest.fixture(scope="module")
def operator():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU is required")
    try:
        importlib.import_module("cann_ops_nn_custom")
    except ModuleNotFoundError:
        importlib.import_module("cann_ops_nn")
    return torch.ops.cann_ops_nn.swiglu_group_quant.v2


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dst_type", [292, 291, 296, 297])
@pytest.mark.parametrize("weight_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,h,grouped", [
    (1, 258, False), (129, 258, True), (65, 34, True), (4, 512, False), (4096, 256, True)
])
def test_optional_origin_preserves_quantization(operator, dtype, dst_type, weight_dtype, rows, h, grouped):
    generator = torch.Generator().manual_seed(20260912)
    x = torch.randn((rows, h * 2), generator=generator).to(dtype).npu()
    weight = torch.linspace(-0.9, 1.1, rows).to(weight_dtype).npu()
    keep = rows - 1 if grouped else rows
    groups = torch.tensor([1, 0, keep - 1], dtype=torch.int64).npu() if grouped else None
    options = dict(dst_type=dst_type, quant_mode=1, alpha=1.702, bias=1.0, clamp_limit=7.0,
                   group_index=groups)
    without = operator(x, weight, output_origin=False, **options)
    with_origin = operator(x, weight, output_origin=True, **options)
    unweighted = operator(x, output_origin=True, **options)
    assert without[2].numel() == 0
    assert with_origin[2].shape == (rows, h)
    assert with_origin[2].dtype == dtype
    # Compare bytes, including sign-of-zero and scale padding; no tolerance relaxation.
    for actual, expected in zip(with_origin[:2], without[:2]):
        assert torch.equal(actual[:keep].cpu().view(torch.uint8), expected[:keep].cpu().view(torch.uint8))
    # Weight affects quantization, never the optional activation output.
    assert torch.equal(with_origin[2][:keep].cpu(), unweighted[2][:keep].cpu())
