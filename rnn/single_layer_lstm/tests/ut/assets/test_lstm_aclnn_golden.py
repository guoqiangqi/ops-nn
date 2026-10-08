"""CPU tests for public ACLNN golden signatures, caches and gradient grouping."""
import importlib.util
from pathlib import Path

import pytest
import torch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[5]
FORWARD_DIR = ROOT / "rnn/single_layer_lstm/tests/assets"
BACKWARD_DIR = ROOT / "rnn/single_layer_lstm_grad/tests/assets"
forward_entry = load(FORWARD_DIR / "golden.py", "forward_entry")
backward_entry = load(BACKWARD_DIR / "golden.py", "backward_entry")
forward = load(FORWARD_DIR / "lstm_e2e_golden.py", "forward")
backward = load(BACKWARD_DIR / "lstm_training_e2e_golden.py", "backward")


def inputs(dtype, layers, batch_first, bias=True, batch=2, width=5, hidden=7):
    rng = torch.Generator().manual_seed(2026)
    def sample(shape):
        return (torch.randn(shape, generator=rng) * 0.1).to(dtype)
    x = sample((batch, 3, width) if batch_first else (3, batch, width))
    hx = [sample((layers, batch, hidden)), sample((layers, batch, hidden))]
    params = []
    for layer in range(layers):
        params.extend([sample((4 * hidden, width if layer == 0 else hidden)),
                       sample((4 * hidden, hidden))])
        if bias:
            params.extend([sample((4 * hidden,)), sample((4 * hidden,))])
    return x, hx, params


def test_discovery_registers_public_aclnn_names():
    for entry, api in [(forward_entry, "aclnnLSTM"), (backward_entry, "aclnnLstmBackward")]:
        assert callable(getattr(entry, entry.__spec__[api]).golden)
    assert "npu_vf_testkits.lstm" in forward_entry.__spec__
    assert "npu_vf_testkits.lstm_train" in backward_entry.__spec__


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_forward_matches_aten_and_returns_all_saved_states(dtype, layers, batch_first, bias):
    x, hx, params = inputs(dtype, layers, batch_first, bias)
    actual = forward.aclnn_lstm_golden(x, params, hx, None, bias, layers, 0., True, False, batch_first)
    expected = forward.forward_golden(x, hx, params, bias, layers, 0., True, False, batch_first)
    assert len(actual) == 10
    for a, e in zip(actual[:3], expected):
        torch.testing.assert_close(a, e, atol=1e-12, rtol=1e-12)
    for cache in actual[3:]:
        assert len(cache) == layers
        assert all(t.shape == (3, 2, 7) and t.dtype == torch.float64 for t in cache)
    ii, jj, ff, oo, hh, cc, tc = actual[3:]
    for layer in range(layers):
        previous = torch.cat([hx[1][layer:layer+1].double(), cc[layer][:-1]])
        torch.testing.assert_close(cc[layer], ff[layer] * previous + ii[layer] * jj[layer])
        torch.testing.assert_close(hh[layer], oo[layer] * tc[layer])
        torch.testing.assert_close(tc[layer], cc[layer].tanh())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("layers", [1, 2])
@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_backward_matches_independent_cell_autograd(dtype, layers, batch_first, bias):
    x, hx, params = inputs(dtype, layers, batch_first, bias)
    outputs = forward.aclnn_lstm_golden(x, params, hx, None, bias, layers, 0., True, False, batch_first)
    caches = [[t.to(dtype) for t in cache] for cache in outputs[3:]]
    seeds = [torch.full_like(value, 0.125, dtype=dtype) for value in outputs[:3]]
    actual = backward.aclnn_lstm_backward_golden(
        x, hx, params, *seeds, *caches, None, bias, layers, 0., True, False,
        batch_first, (True, True, True, True))
    # Separate cell recurrence rather than calling the VF golden under test.
    leaves = [t.detach().double().requires_grad_() for t in [x, *hx, *params]]
    xx = leaves[0].transpose(0, 1) if batch_first else leaves[0]
    stride = 4 if bias else 2
    finals_h, finals_c = [], []
    for layer in range(layers):
        wi, wh = leaves[3+layer*stride:5+layer*stride]
        b = sum(leaves[5+layer*stride:7+layer*stride]) if bias else 0.
        hp, cp = leaves[1][layer], leaves[2][layer]
        ys = []
        for step in range(3):
            ig, fg, jg, og = (xx[step] @ wi.T + hp @ wh.T + b).chunk(4, -1)
            cp = fg.sigmoid() * cp + ig.sigmoid() * jg.tanh()
            hp = og.sigmoid() * cp.tanh()
            ys.append(hp)
        xx = torch.stack(ys)
        finals_h.append(hp)
        finals_c.append(cp)
    refs = (xx.transpose(0, 1) if batch_first else xx,
            torch.stack(finals_h), torch.stack(finals_c))
    expected = torch.autograd.grad(refs, leaves, [s.double() for s in seeds])
    assert len(actual) == 4 and len(actual[3]) == len(params)
    for a, e in zip((*actual[:3], *actual[3]), expected):
        torch.testing.assert_close(a, e, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("batch,width,hidden", [(0, 5, 7), (2, 0, 7), (2, 5, 0)])
def test_empty_public_dimensions(batch, width, hidden):
    x, hx, params = inputs(torch.float32, 1, False, batch=batch, width=width, hidden=hidden)
    outputs = forward.aclnn_lstm_golden(x, params, hx)
    expected = forward.forward_golden(x, hx, params, True, 1, 0., True, False, False)
    for a, e in zip(outputs[:3], expected):
        torch.testing.assert_close(a, e, atol=1e-12, rtol=1e-12)
    result = backward.aclnn_lstm_backward_golden(
        x, hx, params, None, None, None,
        *[[t.float() for t in cache] for cache in outputs[3:]])
    assert all(torch.count_nonzero(t) == 0 for t in (*result[:3], *result[3]))


def test_saved_state_dtype_and_layout_are_validated():
    x, hx, params = inputs(torch.float16, 1, True)
    outputs = forward.aclnn_lstm_golden(x, params, hx, batchFirst=True)
    caches = [[t.half() for t in cache] for cache in outputs[3:]]
    bad = list(caches)
    bad[0] = [bad[0][0].float()]
    with pytest.raises(ValueError, match="same-dtype time-first"):
        backward.aclnn_lstm_backward_golden(x, hx, params, None, None, None, *bad, batchFirst=True)
    bad[0] = [caches[0][0].transpose(0, 1)]
    with pytest.raises(ValueError, match="same-dtype time-first"):
        backward.aclnn_lstm_backward_golden(x, hx, params, None, None, None, *bad, batchFirst=True)


def test_eval_returns_only_public_outputs_and_empty_saved_lists():
    x, hx, params = inputs(torch.float32, 1, False)
    outputs = forward.aclnn_lstm_golden(x, params, hx, train=False)
    assert all(cache == [] for cache in outputs[3:])


def test_output_placeholders_are_not_used_as_reference_values():
    x, hx, params = inputs(torch.float32, 1, False)
    actual = forward.aclnn_lstm_golden(x, params, hx, output=torch.full((1,), float('nan')))
    assert torch.isfinite(actual[0]).all()


@pytest.mark.parametrize("api", ["aclnnLSTM", "aclnnLstmBackward"])
def test_acl_smoke_csv_shapes_ranges_and_output_groups(api):
    import ast
    import csv
    directory = FORWARD_DIR.parent if api == "aclnnLSTM" else BACKWARD_DIR.parent
    name = "ttk_aclnn_lstm_smoke.csv" if api == "aclnnLSTM" else "ttk_aclnn_lstm_backward_smoke.csv"
    rows = list(csv.DictReader((directory / "st" / name).open()))
    assert len(rows) == 12
    tensor_names = (
        ("input", "params", "hx", "batchSizes", "output", "hy", "cy",
         "iOut", "jOut", "fOut", "oOut", "hOut", "cOut", "tanhCOut")
        if api == "aclnnLSTM" else
        ("input", "hx", "params", "dy", "dh", "dc", "i", "g", "f", "o", "h", "c", "tanhc",
         "batchSizesOptional", "dxOut", "dhPrevOut", "dcPrevOut", "dparamsOut"))
    def tensor(shape, dtype, ranges):
        if shape is None:
            return None
        if shape and isinstance(shape[0], tuple):
            return [tensor(s, d, r) for s, d, r in zip(shape, dtype, ranges)]
        lo, hi = ranges
        return torch.full(shape, (lo + hi) / 2, dtype=getattr(torch, dtype))
    for row in rows:
        shapes = ast.literal_eval(row["tensor_view_shapes"])
        dtypes = ast.literal_eval(row["tensor_dtypes"])
        ranges = ast.literal_eval(row["input_data_ranges"])
        indexes = ast.literal_eval(row["output_tensor_indexes"])
        assert len(shapes) == len(dtypes) == len(tensor_names)
        assert indexes == tuple(range(len(ranges), len(shapes)))
        kwargs = {key: tensor(s, d, v) for key, s, d, v in zip(tensor_names, shapes, dtypes, ranges)}
        kwargs.update(ast.literal_eval(row["attributes"]))
        fn = forward.aclnn_lstm_golden if api == "aclnnLSTM" else backward.aclnn_lstm_backward_golden
        result = fn(**kwargs)
        assert len(result) == len(indexes)
        for value, index in zip(result, indexes):
            expected_shape = shapes[index]
            if isinstance(value, list):
                assert tuple(tuple(t.shape) for t in value) == expected_shape
            else:
                assert tuple(value.shape) == expected_shape
