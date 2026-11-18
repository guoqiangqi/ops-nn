# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Public loss TestSpec contracts; run with pytest and CPU PyTorch installed."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


def spec(operator, key=None):
    path = (
        Path(__file__).resolve().parents[1]
        / "loss"
        / operator
        / "tests/assets/golden.py"
    )
    module_spec = importlib.util.spec_from_file_location(operator, path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return getattr(module, module.__spec__[key or operator])


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("rank", [1, 2, 4])
@pytest.mark.parametrize("weighted", [False, True])
def test_nll_outputs(reduction, rank, weighted):
    x = np.array([-0.5, -2.0, -3.0], dtype=np.float32)
    weight = np.array([1.0, 4.0, 7.0], dtype=np.float32) if weighted else None
    if rank == 1:
        target = np.array(1, dtype=np.int64)
        expected_loss = 8.0 if weighted and reduction != "mean" else 2.0
        expected_weight = 4.0 if weighted else 1.0
    else:
        x = np.stack([x, x])
        target = np.array([1, -100], dtype=np.int64)
        if rank == 4:
            x = x.reshape(2, 3, 1, 1)
            target = target.reshape(2, 1, 1)
        expected_loss = 8.0 if weighted and reduction != "mean" else 2.0
        expected_weight = (4.0 if weighted else 1.0) if reduction != "none" else 0.0
        if reduction == "none":
            expected_loss = np.array([expected_loss, 0.0]).reshape(target.shape)
    outputs = spec("nll_loss").golden(x, target, weight, reduction=reduction)
    assert len(outputs) == 2
    assert outputs[0].shape == (
        target.shape if rank > 1 and reduction == "none" else (1,)
    )
    assert outputs[1].shape == (1,)
    np.testing.assert_allclose(outputs[0], expected_loss)
    np.testing.assert_allclose(outputs[1], expected_weight)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_nll_ignored_scalar(reduction):
    outputs = spec("nll_loss").golden(
        np.array([-1.0, -2.0], dtype=np.float32),
        np.array(-100, dtype=np.int64),
        reduction=reduction,
    )
    np.testing.assert_allclose(outputs[0], np.nan if reduction == "mean" else 0.0)
    np.testing.assert_equal(outputs[1], 0.0)


def test_kl_grad_scalar_and_batchmean():
    golden = spec("kl_div_loss_grad").golden
    for reduction in ("none", "sum", "mean", "batchmean"):
        for log_target in (False, True):
            output = golden(
                np.array(2.0, np.float32),
                np.array(-1.0, np.float32),
                np.array(np.log(0.25) if log_target else 0.25, np.float32),
                reduction=reduction,
                log_target=log_target,
            )
            assert output.shape == () and output.dtype == np.float32
            np.testing.assert_allclose(output, -0.5, rtol=1e-6)

    output = golden(
        np.full((2, 3), 2.0, np.float32),
        np.full((2, 3), -1.0, np.float32),
        np.array([[0.25, 0.5, 0.75], [1.0, 1.25, 1.5]], np.float32),
        reduction="batchmean",
    )
    assert output.shape == (2, 3)
    np.testing.assert_allclose(output, [[-0.25, -0.5, -0.75], [-1.0, -1.25, -1.5]])


def test_l1_grad_scalar():
    golden = spec("l1_loss_grad").golden
    for reduction in ("none", "sum", "mean"):
        for label, expected in ((1.0, -3.0), (2.0, 0.0), (4.0, 3.0)):
            output = golden(
                np.array(-3.0, np.float32),
                np.array(2.0, np.float32),
                np.array(label, np.float32),
                reduction=reduction,
            )
            assert output.shape == () and output.dtype == np.float32
            np.testing.assert_allclose(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_smooth_l1_grad_broadcast_and_zero_sigma(reduction):
    golden = spec("smooth_l1_loss_grad_v2").golden
    x = np.array([[-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]], np.float32)
    y = np.zeros_like(x)
    dout = np.array([[3.0], [-2.0]], np.float32)
    for sigma, slope in (
        (0.0, [-1.0, -1.0, -1.0, 0.0, 1.0, 1.0, 1.0]),
        (0.5, [-1.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0]),
    ):
        # README defines sign(0)=0, including sigma=0. A scalar-output backward
        # call must still preserve the IR's broadcastable per-element dout.
        with torch.no_grad():
            output = golden(x, y, dout, sigma=sigma, reduction=reduction)
        expected = np.array(slope, np.float32) * dout
        if reduction == "mean":
            expected /= 14
        assert output.shape == (2, 7) and output.dtype == np.float32
        np.testing.assert_allclose(output, expected, rtol=1e-6, atol=1e-7)

        # README also requires NaN differences to propagate, including Inf-Inf.
        # Torch's beta=0 L1 backward otherwise replaces those derivatives by 0.
        nonfinite_x = np.array([[np.nan, np.inf, -np.inf, np.inf]], np.float32)
        nonfinite_y = np.array([[0.0, np.inf, -np.inf, 0.0]], np.float32)
        with torch.no_grad():
            output = golden(
                nonfinite_x, nonfinite_y, dout, sigma=sigma, reduction=reduction
            )
        expected = np.array([np.nan, np.nan, np.nan, 1.0], np.float32) * dout
        if reduction == "mean":
            expected /= 8
        assert output.shape == (2, 4) and output.dtype == np.float32
        np.testing.assert_allclose(output, expected, rtol=1e-6, equal_nan=True)


def test_sigmoid_logits_reference_precision_and_shape():
    golden = spec("sigmoid_cross_entropy_with_logits").golden
    x = np.array([[-20.0, -4.0, 0.123456789123, 8.76543210987]], np.float32)
    y = np.array([[0.0, 0.0, 0.25, 1.0]], np.float32)
    expected = np.maximum(x, 0) - x * y + np.log1p(np.exp(-np.abs(x)))
    outputs = golden(x.astype(np.float64), y.astype(np.float64))
    assert len(outputs) == 1 and outputs[0].shape == x.shape
    assert outputs[0].dtype == np.float32 and outputs[0].flags.writeable
    np.testing.assert_allclose(outputs[0], expected, rtol=1e-6, atol=1e-7)


def test_sparse_softmax_reference_outputs():
    golden = spec("sparse_softmax_cross_entropy_with_logits").golden
    probabilities = np.array([[0.1, 0.2, 0.7], [0.6, 0.3, 0.1]], np.float64)
    outputs = golden(np.log(probabilities), np.array([2, 1], np.int32))
    assert len(outputs) == 2
    assert outputs[0].shape == (2,) and outputs[1].shape == (2, 3)
    for output in outputs:
        assert output.dtype == np.float64 and output.flags.writeable
    np.testing.assert_allclose(outputs[0], -np.log([0.7, 0.3]), rtol=1e-12)
    np.testing.assert_allclose(
        outputs[1], [[0.1, 0.2, -0.3], [0.6, -0.7, 0.1]], rtol=1e-12
    )


def test_mse_shape_and_out_registration():
    x = np.array([[1, 2, 4], [3, 5, 7]], dtype=np.float32)
    y = np.array([[0, 2, 1], [1, 2, 3]], dtype=np.float32)
    result = spec("mse_loss").golden(x, y, reduction="none")
    assert len(result) == 1 and result[0].shape == (2, 3)
    np.testing.assert_array_equal(result[0], [[1, 0, 9], [4, 9, 16]])
    out_spec = spec("mse_loss", "aclnnMseLossOut")
    out = out_spec.golden(torch.from_numpy(x), torch.from_numpy(y), 2, torch.empty(3))
    torch.testing.assert_close(out[0], torch.tensor([5.0, 9.0, 25.0]))
    assert out_spec.third_party["torch"] is not None


@pytest.mark.parametrize("route", ["golden", "third_party"])
def test_mse_out_empty_reduction(route):
    out_spec = spec("mse_loss", "aclnnMseLossOut")
    reference = (
        out_spec.golden if route == "golden" else out_spec.third_party["torch"]()
    )
    for x_shape, y_shape, broadcast_shape, reduced_shape in (
        ((0,), (0,), (0,), ()),
        ((0, 3), (0, 3), (0, 3), (3,)),
        ((2, 0, 3), (2, 0, 3), (2, 0, 3), (0, 3)),
        ((0, 1), (1, 3), (0, 3), (3,)),
        ((1, 3), (0, 1), (0, 3), (3,)),
    ):
        x, y = torch.zeros(x_shape), torch.zeros(y_shape)
        for reduction in (0, 1, 2):
            shape = broadcast_shape if reduction == 0 else reduced_shape
            out = torch.full(shape, -7.0, dtype=torch.float16)
            outputs = reference(x, y, reduction, out)
            expected = torch.full(shape, float("nan") if reduction == 1 else 0.0)
            assert len(outputs) == 1
            assert outputs[0].shape == shape and outputs[0].device == x.device
            assert outputs[0].dtype == (x.dtype if route == "golden" else out.dtype)
            torch.testing.assert_close(outputs[0].float(), expected, equal_nan=True)
            torch.testing.assert_close(out, torch.full_like(out, -7.0))


@pytest.mark.parametrize("entry", ["aclnnMseLoss", "aclnnMseLossOut"])
@pytest.mark.parametrize("reduction", [0, 1, 2])
@pytest.mark.parametrize("value", [2.0, 1e20])
def test_mse_aclnn_promoted_reference(entry, reduction, value):
    # TTK promotes float32 inputs to float64, while the output keeps its dtype.
    # Undo that promotion before squaring: large intermediates overflow FP32
    # even though the mathematical mean is finite. Out reduces only axis 0.
    x = torch.zeros((2, 64), dtype=torch.float32)
    x[0, 0] = value
    shape = x.shape if reduction == 0 else ((64,) if entry.endswith("Out") else ())
    expected = torch.zeros(shape, dtype=torch.float32)
    square = 4.0 if value == 2.0 else float("inf")
    divisor = (2 if entry.endswith("Out") else 128) if reduction == 1 else 1
    expected.reshape(-1)[0] = square / divisor
    actual = spec("mse_loss", entry).golden(
        x.double(), torch.zeros_like(x).double(), reduction, torch.empty_like(expected)
    )
    if isinstance(actual, list):
        assert len(actual) == 1
        actual = actual[0]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_cross_entropy_four_outputs(reduction):
    x = torch.tensor([[0.2, -0.7, 1.1], [-1.3, 0.5, 0.1]], dtype=torch.float32)
    target = torch.tensor([2, -100])
    weight = torch.tensor([1.0, 2.0, 3.0])
    ce = spec("cross_entropy_loss")
    expected_logp = x.double() - torch.logsumexp(x.double(), dim=1, keepdim=True)
    expected_loss = -expected_logp[0, 2]
    if reduction != "mean":
        expected_loss *= 3
    expected_loss = (
        torch.stack([expected_loss, expected_loss.new_zeros(())])
        if reduction == "none"
        else expected_loss.reshape(1)
    )
    golden = ce.golden(x.numpy(), target.numpy(), weight.numpy(), reduction=reduction)
    third_party = ce.third_party["torch"](reduction=reduction)(x, target, weight)
    for outputs in (golden, third_party):
        assert len(outputs) == 4
        assert outputs[2:] == [None, None]
        torch.testing.assert_close(torch.as_tensor(outputs[0]).double(), expected_loss)
        torch.testing.assert_close(torch.as_tensor(outputs[1]).double(), expected_logp)
    assert third_party[0].device == x.device
    assert third_party[1].dtype == x.dtype


@pytest.mark.parametrize("entry", ["cross_entropy_loss", "aclnnCrossEntropyLoss"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cross_entropy_promoted_reference(entry, dtype):
    # Native FP32 weights overflow their sum: keep framework NaN semantics,
    # rather than the finite log(C) from a higher-precision calculation.
    # Mixed delivered dtypes model low-precision logits and promoted FP32 weights.
    x = torch.zeros((8, 3), dtype=dtype)
    target = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    weight = torch.full((3,), 1e38, dtype=torch.float64)
    golden = spec("cross_entropy_loss", entry).golden
    if entry.startswith("aclnn"):
        outputs = golden(
            x,
            target,
            weight,
            "mean",
            -100,
            0.3,
            0.0,
            False,
            torch.empty(1),
            torch.empty_like(x),
            None,
            None,
        )
    else:
        outputs = golden(
            x.numpy(),
            target.numpy(),
            weight.numpy(),
            reduction="mean",
            label_smoothing=0.3,
        )
    assert len(outputs) == 4 and outputs[0].shape == (1,)
    expected = torch.nn.functional.cross_entropy(
        x.float(), target, weight.float(), label_smoothing=0.3
    )
    assert torch.isnan(expected)
    torch.testing.assert_close(
        torch.as_tensor(outputs[0]), expected.reshape(1), equal_nan=True
    )
    torch.testing.assert_close(torch.as_tensor(outputs[1]), x.float().log_softmax(1))
    assert all(output is None for output in outputs[2:])


@pytest.mark.parametrize(
    "entry", ["cross_entropy_loss_grad", "aclnnCrossEntropyLossGrad"]
)
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_cross_entropy_grad_smoothed_reduced_shape(entry, reduction):
    x = torch.tensor(
        [[0.2, -0.7, 1.1], [-1.3, 0.5, 0.1]],
        dtype=torch.float32,
        requires_grad=True,
    )
    target = torch.tensor([2, 1])
    weight = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32)
    loss = torch.nn.functional.cross_entropy(
        x, target, weight=weight, reduction=reduction, label_smoothing=0.3
    )
    expected = torch.autograd.grad(loss * 1.25, x)[0]
    log_prob = x.detach().log_softmax(1).double()
    weight = weight.double()
    upstream = torch.tensor([1.25], dtype=torch.float64)
    golden = spec("cross_entropy_loss_grad", entry).golden
    if entry.startswith("aclnn"):
        actual = golden(
            upstream,
            log_prob,
            target,
            weight,
            None,
            None,
            reduction,
            -100,
            0.3,
            0.0,
            torch.empty_like(log_prob),
        )
    else:
        actual = golden(
            upstream.numpy(),
            log_prob.numpy(),
            target.numpy(),
            weight.numpy(),
            reduction=reduction,
            label_smoothing=0.3,
        )
    assert actual.shape == log_prob.shape
    torch.testing.assert_close(torch.as_tensor(actual), expected)


@pytest.mark.parametrize(
    "entry", ["cross_entropy_loss_grad", "aclnnCrossEntropyLossGrad"]
)
def test_cross_entropy_grad_ignored_targets(entry):
    # Ignored labels may be outside [0, C). A zero total weight does not
    # justify zeroing valid rows: those still have NaN mean gradients.
    cases = [
        (-100, [-100, 2, 0], [1.0, 2.0, 4.0], "mean", 0.3, False),
        (7, [7, 2, 0], [1.0, 2.0, 4.0], "sum", 0.0, False),
        (-100, [-100, 2, 0], None, "none", 0.3, False),
        (1, [1, 1, 1], [1.0, 2.0, 4.0], "mean", 0.0, False),
        (1, [1, 1, 1], None, "mean", 0.3, False),
        (1, [1, 2, 0], [0.0, 0.0, 0.0], "mean", 0.3, False),
        (-100, [-100, 2, 0], [1.0, 2.0, 4.0], "mean", 0.3, True),
    ]
    golden = spec("cross_entropy_loss_grad", entry).golden
    for ignore, labels, weights, reduction, smoothing, nan_ignored in cases:
        logits = torch.tensor(
            [[0.2, -0.7, 1.1], [-1.3, 0.5, 0.1], [0.3, 1.7, -0.2]],
            dtype=torch.float32,
            requires_grad=True,
        )
        if nan_ignored:
            # Ignoring the loss must not erase NaNs in log-softmax backward.
            with torch.no_grad():
                logits[0] = torch.nan
        target = torch.tensor(labels)
        weight = (
            torch.tensor(weights, dtype=torch.float32) if weights is not None else None
        )
        loss = torch.nn.functional.cross_entropy(
            logits,
            target,
            weight,
            reduction=reduction,
            ignore_index=ignore,
            label_smoothing=smoothing,
        )
        upstream = torch.tensor(
            [1.25, -0.5, 2.0] if reduction == "none" else 1.25,
            dtype=torch.float32,
        )
        expected = torch.autograd.grad(loss, logits, upstream)[0]
        log_prob = logits.detach().log_softmax(1).double()
        upstream = upstream.double()
        weight = weight.double() if weight is not None else None
        if entry.startswith("aclnn"):
            actual = golden(
                upstream,
                log_prob,
                target,
                weight,
                None,
                None,
                reduction,
                ignore,
                smoothing,
                0.0,
                torch.empty_like(log_prob),
            )
        else:
            actual = golden(
                upstream.numpy(),
                log_prob.numpy(),
                target.numpy(),
                weight.numpy() if weight is not None else None,
                reduction=reduction,
                ignore_index=ignore,
                label_smoothing=smoothing,
            )
        assert actual.shape == log_prob.shape
        torch.testing.assert_close(torch.as_tensor(actual), expected, equal_nan=True)


@pytest.mark.parametrize("scale", [0.0, 0.25])
@pytest.mark.parametrize("return_zloss", [False, True])
def test_cross_entropy_conditional_zloss(scale, return_zloss):
    ce = spec("cross_entropy_loss")
    x = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], np.float32)
    target = np.array([0, 1])
    attrs = {"return_zloss": return_zloss, "lse_square_scale_for_zloss": scale}
    golden = ce.golden(x, target, **attrs)
    third_party = ce.third_party["torch"](**attrs)(
        torch.from_numpy(x), torch.from_numpy(target)
    )
    expected_lse = np.log(3) + np.array([0.0, 1.0])
    for outputs in (golden, third_party):
        assert len(outputs) == 4
        if return_zloss:
            np.testing.assert_allclose(outputs[2], scale * expected_lse**2, rtol=1e-6)
            assert outputs[2].shape == (2,)
        else:
            assert outputs[2] is None
        if scale:
            np.testing.assert_allclose(outputs[3], expected_lse, rtol=1e-6)
            assert outputs[3].shape == (2,)
        else:
            assert outputs[3] is None

    # Keep the per-row proto reference for active outputs. InferShape's (1,)
    # placeholders must produce a contract diagnostic, not a misleading numeric
    # failure or an exemption for an active output. Inactive placeholders are OK.
    for shape_key in ("output_shapes", "output_ori_shapes"):
        for aux_shape in ((2,), (-1,)):
            shapes = ((1,), (2, 3), aux_shape, aux_shape)
            declared = ce.golden(x, target, **attrs, **{shape_key: shapes})
            for actual, expected in zip(declared, golden):
                if expected is None:
                    assert actual is None
                else:
                    np.testing.assert_array_equal(actual, expected)
        placeholders = {shape_key: ((1,), (2, 3), (1,), (1,))}
        if return_zloss or scale:
            with pytest.raises(ValueError, match="contract conflict"):
                ce.golden(x, target, **attrs, **placeholders)
        else:
            assert ce.golden(x, target, **attrs, **placeholders)[2:] == [None, None]


def test_input_hooks_keep_slots_and_ignored_labels():
    bce = spec("binary_cross_entropy", "torch.nn.functional.binary_cross_entropy")
    x = torch.tensor([-2.0, 0.0, 0.005, 0.5, 0.995, 1.0, 2.0])
    y = torch.tensor([-0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    tail = (None, False, True, "sum")
    outputs = bce.customize_inputs(x, y, *tail)
    assert outputs[0] is x and outputs[1] is y and outputs[2:] == tail
    torch.testing.assert_close(
        x, torch.tensor([0.99, 0.0, 0.005, 0.5, 0.995, 1.0, 0.99])
    )
    torch.testing.assert_close(y, torch.tensor([0.2, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0]))
    weight = torch.tensor([-3.0, 0.0, 0.5, 2.0, 7.0, 1.0, 2.0])
    original_weight = weight.clone()
    assert bce.customize_inputs(x, y, weight)[2] is weight
    torch.testing.assert_close(weight, original_weight)
    assert bce.customize_inputs(x, y, weight=weight) == (x, y)
    torch.testing.assert_close(weight, original_weight)
    nll = spec("nll_loss", "torch.nn.functional.nll_loss")
    x = torch.zeros(1, 3, 2, 4)
    labels = torch.tensor([[[-100, 5, 7, 2], [1, 0, 4, 3]]])
    tail = (None, None, -100, None, "none")
    outputs = nll.customize_inputs(x, labels, *tail)
    assert outputs[0] is x and outputs[1] is labels and outputs[2:] == tail
    torch.testing.assert_close(labels, torch.tensor([[[-100, 2, 1, 2], [1, 0, 1, 0]]]))


@pytest.mark.parametrize(
    "operator,api", [("mse_loss", "mse_loss"), ("lp_loss", "l1_loss")]
)
def test_e2e_weight_and_legacy_reduction(operator, api):
    golden = spec(operator, "torch.nn.functional." + api).golden
    x, y, weight = (
        torch.tensor([1.0, 4.0]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([2.0, 1.0]),
    )
    expected = 11.0 / 3 if api == "mse_loss" else 5.0 / 3
    torch.testing.assert_close(golden(x, y, weight=weight)[0], torch.tensor(expected))
    expected = 10.0 if api == "mse_loss" else 4.0
    torch.testing.assert_close(golden(x, y, False, True)[0], torch.tensor(expected))
    # Framework type promotion is part of the native API contract, not a
    # high-precision golden override. Do not cast mixed-input outputs to half.
    torch.testing.assert_close(
        golden(x.half(), y, reduction="sum")[0], torch.tensor(expected)
    )


@pytest.mark.parametrize(
    "operator,api", [("mse_loss", "mse_loss"), ("lp_loss", "l1_loss")]
)
def test_e2e_unweighted_legacy_torch_signature(operator, api, monkeypatch):
    current = getattr(torch.nn.functional, api)

    # Torch 2.4 has no weight parameter. Exercise that public signature without
    # dropping the optional weighted behavior supported by newer versions.
    def legacy(input, target, size_average=None, reduce=None, reduction="mean"):
        return current(input, target, size_average, reduce, reduction)

    monkeypatch.setattr(torch.nn.functional, api, legacy)
    golden = spec(operator, "torch.nn.functional." + api).golden
    x, y = torch.tensor([1.0, 4.0]), torch.tensor([0.0, 1.0])
    expected = 10.0 if api == "mse_loss" else 4.0
    torch.testing.assert_close(golden(x, y, reduction="sum")[0], torch.tensor(expected))


def test_nll_graph_keeps_attributes_and_optional_weight():
    graph = spec("nll_loss", "torch.nn.functional.nll_loss").torch_graph
    x = torch.tensor([[-0.5, -2.0, -3.0], [-1.0, -4.0, -5.0], [-2.0, -0.25, -1.0]])
    for ignore_index, weight, losses, total in (
        (1, torch.tensor([1.0, 4.0, 7.0]), [21.0, 0.0, 2.0], 8.0),
        (-100, None, [3.0, 0.0, 2.0], 2.0),
    ):
        target = torch.tensor([2, ignore_index, 0])
        expected = torch.tensor(losses)
        for reduction in ("none", "mean", "sum"):
            model = graph(weight=weight, ignore_index=ignore_index, reduction=reduction)
            reduced = expected if reduction == "none" else expected.sum()
            if reduction == "mean":
                reduced = reduced / total
            torch.testing.assert_close(model(x, target), reduced)
        # The module must retain the functional API's legacy-argument precedence.
        model = graph(weight, False, ignore_index, True, "none")
        torch.testing.assert_close(model(x, target), expected.sum())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "operator,api",
    [
        ("mse_loss", "mse_loss"),
        ("lp_loss", "l1_loss"),
        ("smooth_l1_loss_v2", "smooth_l1_loss"),
        ("nll_loss", "nll_loss"),
        ("binary_cross_entropy", "binary_cross_entropy"),
    ],
)
def test_e2e_native_precision_with_large_intermediates(operator, api, dtype):
    # Match the legacy CPU framework reference, including native intermediate
    # overflow. Genuine FP64 inputs remain FP64; FP32 inputs must not be promoted.
    kwargs = {}
    if api == "mse_loss":
        x = torch.zeros((2, 64), dtype=dtype)
        x[0, 0] = 1e20
        y = torch.zeros_like(x)
        expected = float(x[0, 0]) ** 2 / x.numel()
    elif api == "nll_loss":
        x = torch.full((8, 3), -2.0, dtype=dtype)
        y = torch.arange(8) % 3
        kwargs["weight"] = torch.full((3,), 1e38, dtype=dtype)
        expected = 2.0
    elif api == "binary_cross_entropy":
        x = torch.full((8,), 0.5, dtype=dtype)
        y = torch.zeros_like(x)
        kwargs["weight"] = torch.full_like(x, 1e38)
        expected = np.log(2) * float(kwargs["weight"][0])
    else:
        x = torch.full((8,), 2e38, dtype=dtype)
        y = torch.zeros_like(x)
        expected = float(x[0]) - (0.5 if api == "smooth_l1_loss" else 0.0)
    if dtype == torch.float32:
        expected = float("nan") if api == "nll_loss" else float("inf")
    outputs = spec(operator, "torch.nn.functional." + api).golden(
        x, y, reduction="mean", **kwargs
    )
    assert len(outputs) == 1 and outputs[0].shape == ()
    assert outputs[0].device.type == "cpu"
    torch.testing.assert_close(
        outputs[0], torch.tensor(expected, dtype=dtype), equal_nan=True
    )


@pytest.mark.parametrize("promoted", [False, True])
def test_bce_aclnn_native_weighted_mean(promoted):
    # BCE requires input/target/weight/out to share a dtype. TTK preserves the
    # pure output slot's declared dtype even when it promotes every input.
    x = torch.full((8,), 0.5, dtype=torch.float32)
    weight = torch.full_like(x, 1e38)
    if promoted:
        x, weight = x.double(), weight.double()
    actual = spec("binary_cross_entropy", "aclnnBinaryCrossEntropy").golden(
        x, torch.zeros_like(x), weight, 1, torch.empty((), dtype=torch.float32)
    )
    torch.testing.assert_close(actual, torch.tensor(float("inf")))


def test_ctc_two_outputs_and_unreachable_padding():
    # Two valid time steps, plus padding beyond max(input_lengths). Paths are
    # [blank,label], [label,blank], [label,label]; the padding changes no loss.
    probs = torch.tensor(
        [[[0.6, 0.4], [0.7, 0.3]], [[0.2, 0.8], [0.1, 0.9]], [[0.9, 0.1], [0.8, 0.2]]]
    )
    outputs = spec("ctc_loss_v2").golden(
        probs.log().numpy(),
        np.array([[1], [1]]),
        np.array([2, 1]),
        np.array([1, 0]),
        output_shapes=((2,), (2, 3, 8)),
    )
    assert len(outputs) == 2
    assert outputs[0].shape == (2,) and outputs[1].shape == (2, 3, 8)
    np.testing.assert_allclose(outputs[0], -np.log([0.88, 0.7]), rtol=1e-6)
    np.testing.assert_allclose(outputs[1][0, 0, :2], np.log([0.6, 0.4]), rtol=1e-6)
    np.testing.assert_allclose(
        outputs[1][0, 1, :3], np.log([0.12, 0.8, 0.08]), rtol=1e-6
    )
    assert np.isneginf(outputs[1][:, 2:, :]).all()
    assert np.isneginf(outputs[1][0, :, 3:]).all()
    assert np.isneginf(outputs[1][1, 1:, :]).all()
    assert np.isneginf(outputs[1][1, :, 1:]).all()

    # Preserve double precision; do not hide a malformed output declaration by
    # cropping the reference or accepting a time-major alpha layout.
    inputs = (
        np.log(np.array([[[0.123456789123, 0.876543210877]]], np.float64)),
        np.array([[1]]),
        np.array([1]),
        np.array([1]),
    )
    golden = spec("ctc_loss_v2").golden
    loss, alpha = golden(*inputs, output_shapes=((1,), (1, 1, 8)))
    assert loss.dtype == alpha.dtype == np.float64
    np.testing.assert_allclose(loss, -np.log([0.876543210877]), rtol=1e-14)
    for shape in [(1, 1, 2), (2, 1, 8), (1, 2, 8)]:
        with pytest.raises(ValueError, match="log_alpha"):
            golden(*inputs, output_shapes=((1,), shape))


def test_l2_retains_supported_double_precision():
    x = np.array([1e20, 3e19], dtype=np.float64)
    actual = spec("l2_loss").golden(x, output_dtypes=["float64"])
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, 5.45e39, rtol=1e-14)
