# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""QSFA white-box regression: 100 public-API precision cases, plus ACLGraph.

Default pytest collection contains exactly 100 base cases. Case100 includes
eager and ACLGraph capture/three replays. Use --aclgraph to run only case100.
Original formal golden arithmetic and the ASC comparator are unchanged.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

import pytest
import torch

import qsfa_generalization_support as support
from qsfa_test_support import _configure_kernel_timeout

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "samples/kv_quant_sparse_flash_attention"
ASC_DIR = Path(__file__).with_name("asc_source")
COMPARE_SHA = "3cfc42ce1529b2be035825fef3790ccba431c7ba2f75bb0e859f5205ee994536"


@dataclass(frozen=True)
class WhiteboxCase:
    spec: support.GeneralizationSpec
    category: str
    coverage: tuple[str, ...]
    addr_mode: str = "auto"
    expected_addr: str | None = None
    gap_bytes: int = 0
    index_pattern: str = "random"


def whitebox_cases(cores=28):
    cases = []

    def add(
        category, tags, *, mode="auto", expected=None, gap=0, pattern="random", **kwargs
    ):
        name = f"wb{len(cases) + 1:03d}_{category}_n{kwargs.get('n_heads', 64)}"
        spec = support.GeneralizationSpec(name, seed=2026110300 + len(cases), **kwargs)
        cases.append(
            WhiteboxCase(spec, category, tuple(tags), mode, expected, gap, pattern)
        )

    for n in (64, 96, 128):
        for layout in ("TND", "BSND"):
            for q_type in ("bfloat16", "float16"):
                for kv_type in ("float8_e4m3fn", "int8"):
                    pos = len(cases)
                    add(
                        "dtype_layout",
                        (
                            "q-layout",
                            "q-dtype",
                            "kv-dequant-group128",
                            "mask",
                            "sink-lse",
                        ),
                        n_heads=n,
                        layout_q=layout,
                        q_dtype=q_type,
                        kv_dtype=kv_type,
                        q_lengths=(3, 1),
                        kv_lengths=(37, 19),
                        storage_s1=4,
                        sparse_mode=0 if (pos // 2 + pos % 2 + pos // 8) % 2 else 3,
                        sinks_kind=("none", "zero", "finite")[pos % 3],
                        return_stats=bool((pos // 2 + pos // 4 + pos // 8) % 2),
                        expected="local",
                    )
    for n in (64, 96, 128):
        for k in (1, 127, 128, 129, 640, 2048):
            add(
                "k_tile",
                ("tile128-tail", "zero-prefix", "paired-dma", "sentinel-prefix"),
                n_heads=n,
                k=k,
                q_lengths=(4,),
                kv_lengths=(2051,),
                prefix_lengths=(0, 1, max(1, k - 1), k),
                sinks_kind="finite",
                sparse_mode=0,
                expected="local",
                pattern="sequential",
            )
    for n in (64, 96, 128):
        for page in (1, 48, 64, 128, 256, 1024):
            gap = 32 if page == 128 else 0
            add(
                "page_stride",
                (
                    "page-tail",
                    "physical-page-shuffle",
                    "stride0-non-row-multiple" if gap else "page-size",
                ),
                n_heads=n,
                block_size=page,
                q_lengths=(3, 2),
                kv_lengths=(2 * page + 1, page + 3),
                k=129,
                prefix_lengths=(0, 1, 127, 128, 129),
                sparse_mode=0,
                gap=gap,
                expected="local" if page in (64, 256) else "off",
                sinks_kind="finite",
            )
    for n in (64, 96, 128):
        for rows in (128, 129):
            add(
                "route_rows",
                ("local-pipe-row-boundary", "prepass-group-tail"),
                n_heads=n,
                q_lengths=(rows,),
                kv_lengths=(257,),
                k=129,
                prefix_lengths=(0, 1, 128, 129),
                sparse_mode=0,
                expected="local" if rows == 128 else "pipe",
                return_stats=False,
            )
        if n != 64:
            add(
                "route_force_off",
                ("scalar-gather",),
                n_heads=n,
                q_lengths=(5,),
                kv_lengths=(2051,),
                k=129,
                mode="off",
                expected="off",
                sparse_mode=0,
            )
        add(
            "route_force_local",
            ("local-vector-k2048",),
            n_heads=n,
            q_lengths=(5,),
            kv_lengths=(2051,),
            k=2048,
            prefix_lengths=(1, 128, 129, 2047, 2048),
            mode="local",
            expected="local",
            sinks_kind="finite",
        )
        add(
            "route_force_pipe",
            ("pipe-ring-reuse", "cross-query-pipeline"),
            n_heads=n,
            q_lengths=(42 * (cores // (2 if n > 64 else 1)),),
            kv_lengths=(257,),
            k=129,
            prefix_lengths=(0, 1, 128, 129),
            sparse_mode=0,
            mode="pipe",
            expected="pipe",
            return_stats=False,
        )
        add(
            "route_k2049",
            ("vector-capacity-fallback",),
            n_heads=n,
            q_lengths=(3,),
            kv_lengths=(2051,),
            k=2049,
            prefix_lengths=(1, 129, 2049),
            expected="off",
            sinks_kind="finite",
            return_stats=False,
        )
    for n in (64, 96, 128):
        add(
            "actual_tnd_empty",
            ("tnd-raw-ends", "empty-batch", "mask-leading-empty", "zero-kv"),
            n_heads=n,
            q_lengths=(0, 5, 0, 2),
            kv_lengths=(0, 2, 0, 0),
            k=17,
            sinks_kind="finite",
            expected="local",
        )
        add(
            "actual_bsnd",
            ("bsnd-independent-lengths", "invalid-q-zero", "causal-mask"),
            n_heads=n,
            layout_q="BSND",
            q_lengths=(2, 0, 3),
            storage_s1=4,
            kv_lengths=(129, 0, 5),
            k=129,
            sinks_kind="none",
            expected="local",
        )
        add(
            "actual_bsnd_none",
            ("bsnd-actual-none", "sink-none", "lse-disabled"),
            n_heads=n,
            layout_q="BSND",
            q_lengths=(3, 3),
            storage_s1=3,
            omit_actual_q=True,
            kv_lengths=(129, 129),
            k=17,
            sparse_mode=0,
            return_stats=False,
            expected="local",
        )
        add(
            "actual_all_kv_zero",
            ("all-empty-kv", "empty-lse-disabled"),
            n_heads=n,
            q_lengths=(2, 1),
            kv_lengths=(0, 0),
            k=17,
            sparse_mode=0,
            sinks_kind="finite",
            return_stats=False,
            expected="local",
        )
    for n in (64, 96, 128):
        logical = cores // (2 if n > 64 else 1)
        for rows in (logical, logical + 1):
            add(
                "partition",
                (
                    "ceil-partition-boundary",
                    "head-group-1" if n == 64 else "head-group-2",
                ),
                n_heads=n,
                q_lengths=(1, rows - 1),
                kv_lengths=(129, 129),
                k=129,
                sinks_kind="finite",
                expected="local",
            )
    for tag, n, q_lengths, layout in (
        ("below", 64, (1,) * 199, "TND"),
        ("batch_above", 96, (1,) * 200, "TND"),
        ("bsnd_above", 128, (1,) * 200, "BSND"),
        ("longest_reject", 64, (2, 0) + (1,) * 198, "TND"),
    ):
        add(
            "cache_" + tag,
            (
                "cache-256MiB-shape-upperbound",
                "cache-q-span-gate",
                "multibatch-sentinel-prefix",
            ),
            n_heads=n,
            q_lengths=q_lengths,
            kv_lengths=(2048,) * len(q_lengths),
            k=2048,
            layout_q=layout,
            storage_s1=1,
            omit_actual_q=layout == "BSND",
            prefix_lengths=(1,),
            sparse_mode=0,
            sinks_kind="finite",
            return_stats=False,
            expected="pipe",
        )
    add(
        "requested_decode",
        (
            "requested-performance-shape",
            "n96-48-heads-per-cube",
            "aclgraph-counterpart",
        ),
        n_heads=96,
        q_lengths=(8,),
        kv_lengths=(102912,),
        k=2048,
        block_size=128,
        sparse_mode=3,
        sinks_kind="finite",
        return_stats=False,
        expected="local",
    )
    assert len(cases) == 100 and len({x.spec.name for x in cases}) == 100
    return cases


def manifest(cores=28):
    return [
        dict(
            **asdict(c),
            storage_rows=(
                sum(c.spec.q_lengths)
                if c.spec.layout_q == "TND"
                else len(c.spec.q_lengths) * c.spec.storage_s1
            ),
        )
        for c in whitebox_cases(cores)
    ]


def _asc_compare():
    path = ASC_DIR / "result_compare_method.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == COMPARE_SHA
    spec = importlib.util.spec_from_file_location("qsfa_original_ASC_compare", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_result


def _check_result(expected, actual):
    # Preserve actual dtype: ASC selects BF16/FP16/stat tolerances from it.
    value = _asc_compare()(expected, actual)
    return dict(
        pass_=str(value[0]).lower() in ("pass", "passed", "true"),
        raw_ASC_result=list(value),
        expected_dtype=str(expected.dtype),
        actual_dtype=str(actual.dtype),
        elements=actual.numel(),
    )


@contextmanager
def _mode(value):
    key = "CANNBOTDSL_QSFA_ADDR_VEC_MODE"
    before = os.environ.get(key)
    os.environ[key] = value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = before


def _inputs(c, device):
    s = c.spec
    case = support.make_generalization_case(s)
    if c.index_pattern == "sequential":
        flat = case["indices"].reshape(-1, s.k)
        for row, b in enumerate(case["row_batch"]):
            count = int(case["counts"][row])
            if count:
                flat[row, :count] = (
                    torch.arange(count, dtype=torch.int32) % s.kv_lengths[b]
                )
    support._assert_packing(case)
    expected = support.reference_generalization_online(case)
    raw = case["physical"].to(device)
    if c.gap_bytes:
        page_bytes = s.block_size * support.ROW_BYTES
        storage = torch.full(
            (raw.shape[0] * (page_bytes + c.gap_bytes),),
            0xA5,
            dtype=torch.uint8,
            device=device,
        )
        padded = torch.as_strided(
            storage,
            raw.shape,
            (page_bytes + c.gap_bytes, support.ROW_BYTES, support.ROW_BYTES, 1),
        )
        padded.copy_(raw)
        raw = padded
    kv = raw.view(support.KV_DTYPES[s.kv_dtype])
    kwargs = dict(
        query=case["q"].to(device),
        key=kv,
        value=kv,
        sparse_indices=case["indices"].to(device),
        block_table=case["table"].to(device),
        actual_seq_lengths_query=None
        if case["actual_q"] is None
        else case["actual_q"].to(device),
        actual_seq_lengths_kv=case["actual_kv"].to(device),
        scale_value=support.SCALE,
        key_quant_mode=2,
        value_quant_mode=2,
        sparse_block_size=1,
        layout_query=s.layout_q,
        layout_kv="PA_BSND",
        sparse_mode=s.sparse_mode,
        attention_mode=2,
        quant_scale_repo_mode=1,
        tile_size=128,
        rope_head_dim=64,
        sinks=None if case["sinks"] is None else case["sinks"].to(device),
        return_softmax_lse=s.return_stats,
    )
    return case, expected, kwargs


def _validate(c, case, expected, actual):
    s = c.spec
    actual = tuple(x.cpu() for x in actual)
    checks = {}
    for i, (name, want, got) in enumerate(zip(("out", "max", "sum"), expected, actual)):
        assert got.dtype == (support.Q_DTYPES[s.q_dtype] if i == 0 else torch.float32)
        if i and not s.return_stats:
            assert got.numel() == 0
            checks[name] = dict(pass_=True, empty=True)
            continue
        assert got.shape == want.shape, (name, got.shape, want.shape)
        checks[name] = _check_result(want, got)
    empty = (case["counts"] == 0) | ~case["valid_q"]
    assert torch.isfinite(actual[0]).all()
    assert torch.count_nonzero(actual[0].reshape(-1, s.n_heads, 512)[empty]) == 0
    if s.return_stats:
        assert torch.isneginf(actual[1].reshape(-1, s.n_heads)[empty]).all()
        assert torch.count_nonzero(actual[2].reshape(-1, s.n_heads)[empty]) == 0
    return checks


def run_case(c, device="npu:0", graph=False):
    import torch_npu  # noqa: F401

    torch.npu.set_device(device)
    _configure_kernel_timeout()
    torch.set_num_threads(4)
    sys.path.insert(0, str(SOURCE_DIR))
    op = importlib.import_module("kv_quant_sparse_flash_attention")
    start = time.monotonic()
    case, expected, kwargs = _inputs(c, device)
    if c.category == "requested_decode":
        assert (
            case["counts"].tolist() == [2048] * 8 and int(case["counts"].sum()) == 16384
        )
    support.check_public_contract(op.kv_quant_sparse_flash_attention)
    with _mode(c.addr_mode):
        eager = op.kv_quant_sparse_flash_attention(**kwargs)
        torch.npu.synchronize()
        checks = _validate(c, case, expected, eager)
        actual_route = op._LAST_ADDR_MODE
        assert actual_route == c.expected_addr, (actual_route, c.expected_addr)
        replays = []
        if graph:
            assert c.category == "requested_decode"
            # Compile/warmup outside capture; input/output allocations stay alive.
            op.kv_quant_sparse_flash_attention(**kwargs)
            torch.npu.synchronize()
            input_addresses = {
                name: value.data_ptr()
                for name, value in kwargs.items()
                if isinstance(value, torch.Tensor)
            }
            captured_graph = torch.npu.NPUGraph()
            with torch.npu.graph(captured_graph):
                captured = op.kv_quant_sparse_flash_attention(**kwargs)
            torch.npu.synchronize()
            output_addresses = [x.data_ptr() for x in captured]
            for replay in range(3):
                captured_graph.replay()
                torch.npu.synchronize()
                assert input_addresses == {
                    name: value.data_ptr()
                    for name, value in kwargs.items()
                    if isinstance(value, torch.Tensor)
                }
                assert output_addresses == [x.data_ptr() for x in captured]
                replay_checks = _validate(c, case, expected, captured)
                replays.append(
                    dict(
                        replay=replay + 1,
                        checks=replay_checks,
                        pass_=all(x["pass_"] for x in replay_checks.values()),
                    )
                )
    upper = (
        min(
            kwargs["sparse_indices"].numel(),
            kwargs["key"].shape[0] * kwargs["key"].shape[1],
        )
        * 656
    )
    rows = case["q"].numel() // (c.spec.n_heads * 576)
    predicted_cache = (
        4
        if upper >= 256 * 1024 * 1024
        and (
            rows <= 1 or (rows <= len(c.spec.q_lengths) and max(c.spec.q_lengths) <= 1)
        )
        else 0
    )
    if c.category.startswith("cache_"):
        assert predicted_cache == (
            4 if c.category in ("cache_bsnd_above", "cache_batch_above") else 0
        )
    return dict(
        name=c.spec.name,
        execution="eager+aclgraph" if graph else "eager",
        spec=asdict(c.spec),
        category=c.category,
        coverage=c.coverage,
        actual_route=actual_route,
        expected_route=c.expected_addr,
        q_shape=list(case["q"].shape),
        kv_stride=list(kwargs["key"].stride()),
        actual_q=None if case["actual_q"] is None else case["actual_q"].tolist(),
        valid_counts=case["counts"].tolist(),
        selected_kv_upperbound_bytes=upper,
        source_predicted_cachemode=predicted_cache,
        checks=checks,
        replays=replays,
        pass_=all(x["pass_"] for x in checks.values())
        and all(x["pass_"] for x in replays),
        seconds=time.monotonic() - start,
        all_output_elements_checked=True,
        compare_thresholds_modified=False,
    )


@pytest.mark.parametrize(
    "case_index", range(100), ids=[x.spec.name for x in whitebox_cases()]
)
def test_qsfa_precision(case_index):
    import torch_npu  # noqa: F401

    cores = int(torch.npu.get_device_properties("npu:0").cube_core_num)
    c = whitebox_cases(cores)[case_index]
    result = run_case(c, graph=c.category == "requested_decode")
    print(json.dumps(result), flush=True)
    assert result["pass_"], json.dumps(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--case", help="comma-separated 1-based indexes; default all100"
    )
    parser.add_argument("--aclgraph", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.list:
        args.output.write_text(json.dumps(manifest(), indent=2))
        return
    import torch_npu  # noqa: F401

    cores = int(torch.npu.get_device_properties("npu:0").cube_core_num)
    cases = whitebox_cases(cores)
    selected = (
        [cases[int(i) - 1] for i in args.case.split(",")]
        if args.case
        else (cases[-1:] if args.aclgraph else cases)
    )
    results = []
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest(cores), indent=2)
    )
    for c in selected:
        try:
            result = run_case(
                c, graph=args.aclgraph or c.category == "requested_decode"
            )
        except Exception as exc:
            result = dict(
                name=c.spec.name,
                pass_=False,
                error=str(exc),
                traceback=traceback.format_exc(),
            )
        results.append(result)
        print(json.dumps(result), flush=True)
        args.output.write_text(
            json.dumps(
                dict(
                    terminal=False,
                    cores=cores,
                    completed=len(results),
                    passed=sum(bool(r["pass_"]) for r in results),
                    results=results,
                ),
                indent=2,
            )
        )
    summary = dict(
        terminal=True,
        cores=cores,
        completed=len(results),
        passed=sum(bool(r["pass_"]) for r in results),
        pass_=all(r["pass_"] for r in results),
        results=results,
    )
    args.output.write_text(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["pass_"] else 1)


if __name__ == "__main__":
    main()
