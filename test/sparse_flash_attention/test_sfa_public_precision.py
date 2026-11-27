"""Guard public SFA against the ASC golden in eager and ACLGraph execution."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from asc_sfa_golden import _t_increattention_bnsd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "samples/sparse_flash_attention"))
import sparse_flash_attention as sfa


def _inputs(heads, *, layout, rows, split_rope=False):
    tnd = layout == "TND"
    kvlen, topk = (131072, 2048) if tnd else (192, 129)
    page = 128
    pages = (kvlen + page - 1) // page
    dtype = torch.bfloat16
    generator = torch.Generator().manual_seed(20261113)

    def randn(*shape):
        return torch.randn(shape, dtype=dtype, generator=generator)

    def packed(*shape):
        tensor = torch.empty((*shape, 576), dtype=dtype)
        tensor[..., :512].copy_(randn(*shape, 512))
        tensor[..., 512:].copy_(randn(*shape, 64))
        return tensor

    q = packed(rows, heads)
    k = packed(pages, page, 1)
    # Reverse the page table so swapping logical and physical page IDs fails.
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32)[None, :]
    row = torch.arange(rows)[:, None]
    visible = kvlen if tnd else kvlen - rows + row + 1
    indices = ((row * 137 + torch.arange(topk)[None, :] * 47) % visible).to(torch.int32)
    indices = indices[:, None, :]
    sinks = torch.linspace(-1, 1, heads) if tnd else None
    sparse_mode = 0 if tnd else 3
    stats_shape = (1, rows, heads) if tnd else (1, 1, rows, heads)
    scale = 576 ** -0.5
    logical_k = k.flip(0).reshape(1, 1, pages * page, 576)
    out, maximum, denominator = _t_increattention_bnsd(dict(
        b=1, numHeads=heads, numKeyValueHeads=1,
        actualSeqLengths_q=[rows], actualSeqLengths_kv=[kvlen],
        scaleValue=scale, sparse_blocksize=1, sparse_blockcount=topk,
        sparse_indices_bnsd_tensor=indices.transpose(0, 1).unsqueeze(0),
        sparse_mode=sparse_mode, sinks_tensor=sinks,
        q_bnsd_shape=[1, heads, rows, 512], v_bnsd_shape=[1, 1, pages * page, 512],
        q_bnsd_tensor=q.transpose(0, 1).unsqueeze(0),
        k_bnsd_tensor=logical_k, q_dtype="bfloat16",
        softmax_max_shape=stats_shape, softmax_sum_shape=stats_shape,
        return_softmax_lse=True, layout_query=layout,
    ))
    out = out.transpose(1, 2)
    if tnd:
        out = out.squeeze(0)
    else:
        q, indices = q.unsqueeze(0), indices.unsqueeze(0)
    args = dict(
        query=q, key=k, value=None,
        sparse_indices=indices, block_table=table, sinks=sinks,
        actual_seq_lengths_query=torch.tensor([rows], dtype=torch.int32),
        actual_seq_lengths_kv=torch.tensor([kvlen], dtype=torch.int32),
        scale_value=scale, layout_query=layout, layout_kv="PA_BSND",
        sparse_mode=sparse_mode, return_softmax_lse=True,
    )
    if split_rope:
        for name in ("query", "key"):
            tensor = args[name]
            args[name] = tensor[..., :512].contiguous()
            args[name + "_rope"] = tensor[..., 512:].contiguous()
    return (out, maximum, denominator), {
        name: value.npu() if isinstance(value, torch.Tensor) else value
        for name, value in args.items()
    }


def _validate(expected, actual):
    for name, ref, result in zip(("out", "max", "sum"), expected, actual):
        assert result.shape == ref.shape, name
        got = result.float().cpu().numpy()
        ref = ref.numpy()
        assert np.isfinite(got).all(), name
        # Same thresholds as the existing SFA ASC check_result(ref, got.float()).
        close = np.isclose(got, ref, rtol=0.005, atol=0.000025)
        relative = np.abs(got - ref) / (
            np.maximum(np.maximum(np.abs(got), np.abs(ref)), 2 ** -14 / 0.005) + 2e-10
        )
        assert close.mean() >= 0.995, (name, close.mean())
        assert np.max(relative[~close], initial=0) < 10, name


def _addresses(inputs):
    return {
        name: value.data_ptr()
        for name, value in inputs.items()
        if isinstance(value, torch.Tensor)
    }


@pytest.mark.parametrize(
    ("heads", "layout", "rows"),
    [
        pytest.param(64, "BSND", 3, id="bsnd-causal-64"),
        pytest.param(96, "BSND", 3, id="bsnd-causal-96"),
        pytest.param(128, "BSND", 3, id="bsnd-causal-128"),
        pytest.param(64, "TND", 8, id="tnd-pa-decode-64"),
        pytest.param(96, "TND", 8, id="tnd-pa-n96-s1-8"),
        pytest.param(96, "TND", 1024, id="tnd-pa-n96-s1-1024"),
        pytest.param(96, "TND", 2048, id="tnd-pa-n96-s1-2048"),
        pytest.param(96, "TND", 4096, id="tnd-pa-n96-s1-4096"),
        pytest.param(128, "TND", 8, id="tnd-pa-decode-128"),
    ],
)
@pytest.mark.parametrize("split_rope", [False, True], ids=["packed-rope", "split-rope"])
def test_sfa_public_precision(heads, layout, rows, split_rope):
    torch.npu.set_device(0)
    torch.set_num_threads(2)
    expected, args = _inputs(heads, layout=layout, rows=rows, split_rope=split_rope)
    eager = sfa.sparse_flash_attention(**args)
    torch.npu.synchronize()
    _validate(expected, eager)
    if layout != "TND":
        return

    assert sfa._LAST_PA_CONFIG["mode"] == "vector"
    # Eager execution has already compiled the variant before capture.
    inputs = _addresses(args)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = sfa.sparse_flash_attention(**args)
    outputs = tuple(tensor.data_ptr() for tensor in captured)
    for _ in range(3):
        graph.replay()
        torch.npu.synchronize()
        assert _addresses(args) == inputs
        assert tuple(tensor.data_ptr() for tensor in captured) == outputs
        _validate(expected, captured)


@pytest.mark.parametrize(
    ("key_width", "query_width", "rope_args", "message"),
    [
        (512, 576, True, "512 dimensions to match key"),
        (576, 512, False, "576 dimensions to match key"),
        (512, 512, False, "query_rope must match Q"),
        (576, 576, True, "must be None"),
    ],
)
def test_sfa_rejects_mixed_rope_format(key_width, query_width, rope_args, message):
    with pytest.raises(ValueError, match=message):
        sfa.sparse_flash_attention(
            query=torch.empty((1, 96, query_width), dtype=torch.bfloat16),
            key=torch.empty((1, 128, 1, key_width), dtype=torch.bfloat16),
            query_rope=torch.empty((1, 96, 64), dtype=torch.bfloat16) if rope_args else None,
            key_rope=torch.empty((1, 128, 1, 64), dtype=torch.bfloat16) if rope_args else None,
            value=None,
            sparse_indices=torch.zeros((1, 1, 1), dtype=torch.int32),
            scale_value=576 ** -0.5,
            layout_query="TND",
            layout_kv="PA_BSND",
        )
