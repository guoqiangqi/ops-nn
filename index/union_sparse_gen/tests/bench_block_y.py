# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Isolated blockY 4/8/16/128 comparison. Never modifies operator sources or installs."""

import argparse
import gc
import importlib
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom as ops


def cases():
    result = []
    for by in (4, 8, 16, 128):
        for u in (8, 16, 32):
            for kv in (16384, 65536, 262144):
                result.append(
                    dict(
                        name=f"by{by}_u{u}_kv{kv}",
                        family="KV",
                        by=by,
                        u=u,
                        q=[16384],
                        kv=[kv],
                    )
                )
            result.append(
                dict(
                    name=f"by{by}_u{u}_B32",
                    family="batch",
                    by=by,
                    u=u,
                    q=[512] * 32,
                    kv=[65536] * 32,
                )
            )
            result.append(
                dict(
                    name=f"by{by}_u{u}_mixed",
                    family="mixed",
                    by=by,
                    u=u,
                    q=[512] * 32,
                    kv=[4096] * 31 + [65536],
                )
            )
    return result


def generalization_cases():
    """Separate fixed per-request KV from fixed total KV; exercise padded layouts."""
    result = []
    for by in (16, 128):
        for u in (8, 16, 32):
            for batch in (1, 8, 32, 128):
                q = [16384 // batch] * batch
                for family, kv in (
                    ("per_request_kv", [65536] * batch),
                    ("total_kv", [65536 // batch] * batch),
                ):
                    result.append(
                        dict(
                            name=f"by{by}_u{u}_{family}_B{batch}",
                            family=family,
                            by=by,
                            u=u,
                            q=q,
                            kv=kv,
                        )
                    )
            qcap = [0, 1, 31, 33, 511, 1025, 2049] * 2 + [3, 65, 257]
            qused = [v // 2 for v in qcap]
            kcap = [65536] * len(qcap)
            kused = [0, by - 1, by + 3, 4097, 32769, 65535, 8193] * 2 + [1, 511, 16385]
            for optional in ("q", "kv", "both"):
                spec = dict(
                    name=f"by{by}_u{u}_effective_{optional}",
                    family="effective",
                    by=by,
                    u=u,
                    q=qcap,
                    kv=kcap,
                )
                if optional in ("q", "both"):
                    spec["sq"] = qused
                if optional in ("kv", "both"):
                    spec["sk"] = kused
                result.append(spec)
            result.append(
                dict(
                    name=f"by{by}_u{u}_last_blocks",
                    family="tail",
                    by=by,
                    u=u,
                    q=[511, 513, 1025],
                    kv=[65535, 65537, 131073],
                    last_blocks=True,
                )
            )
    return result


def offsets(lengths):
    total = [0]
    for length in lengths:
        total.append(total[-1] + length)
    return torch.tensor(total, dtype=torch.int32)


def make_case(spec):
    u, k = spec["u"], spec.get("k", 513)
    by = spec["by"]
    q = spec.get("sq", spec["q"])
    kv = spec.get("sk", spec["kv"])
    total = sum(spec["q"])
    idx = torch.full((1, total, k), -1, dtype=torch.int32)
    count = torch.zeros((1, total), dtype=torch.int32)
    groups = []
    storage_start = 0
    for q_capacity, q_used, kv_used in zip(spec["q"], q, kv):
        blocks = (kv_used + by - 1) // by
        cnt = min(k, blocks)
        delta = min(35, (blocks - cnt) // max(u - 1, 1))
        if spec.get("last_blocks"):
            delta = 0
        base = blocks - cnt if spec.get("last_blocks") else 0
        if q_used and cnt:
            slot = torch.arange(k)[None, :]
            row = torch.arange(q_used)[:, None]
            vals = base + (row % u) * delta + slot
            idx[0, storage_start : storage_start + q_used] = torch.where(
                slot < cnt, vals, -1
            ).to(torch.int32)
            count[0, storage_start : storage_start + q_used] = cnt
        for start in range(0, q_used, u):
            rows = min(u, q_used - start)
            groups.append((start, rows, q_used, kv_used, cnt, delta, base))
        storage_start += q_capacity
    cq, ck = offsets(spec["q"]), offsets(spec["kv"])
    sq = torch.tensor(q, dtype=torch.int32) if "sq" in spec else None
    sk = torch.tensor(kv, dtype=torch.int32) if "sk" in spec else None
    max_blocks = max(1, max(((v + by - 1) // by for v in kv), default=0))
    capacity = min(u * k, max_blocks)
    return idx, count, cq, ck, sq, sk, groups, capacity, max_blocks


def check_outputs(actual, groups, capacity, by):
    """CPU-only closed-form golden for the constructed overlapping intervals.

    Slot s selects [base+s*delta, base+s*delta+cnt), so the slots selecting
    a block form a contiguous bit interval. Intersect it with right causal
    alignment and valid query slots. No device result derives expected values.
    """
    got = tuple(t.cpu() for t in actual)
    for tensor, shape in zip(
        got,
        ((1, len(groups), capacity), (1, len(groups)), (1, len(groups), capacity * by)),
    ):
        assert tensor.dtype == torch.int32 and tuple(tensor.shape) == shape
    rank = torch.arange(capacity, dtype=torch.int64)[None, :]
    token_rank = torch.arange(capacity * by, dtype=torch.int64)[None, :]
    block_rank = token_rank // by
    lane = token_rank % by
    for start in range(0, len(groups), 32):
        meta = torch.tensor(groups[start : start + 32], dtype=torch.int64)
        local, rows, q_len, kv_len, cnt, delta, base = [v[:, None] for v in meta.T]
        n = torch.where(cnt > 0, cnt + (rows - 1) * delta, 0)
        expected_idx = torch.where(rank < n, rank + base, -1).to(torch.int32)
        b = block_rank
        positive_delta = delta.clamp(min=1)
        lower = -torch.div(-(b - cnt + 1), positive_delta, rounding_mode="floor")
        lower = torch.where(delta > 0, lower, 0).clamp(min=0)
        upper = torch.div(b, positive_delta, rounding_mode="floor")
        upper = torch.where(delta > 0, upper, rows - 1)
        upper = torch.minimum(upper, rows - 1)
        kv_pos = (b + base) * by + lane
        lower = torch.maximum(lower, kv_pos - (kv_len - q_len + local))
        valid = (b < n) & (kv_pos < kv_len) & (lower <= upper)
        lower = lower.clamp(min=0, max=32)
        upper = upper.clamp(min=-1, max=31)
        mask = ((1 << (upper + 1)) - 1) & ~((1 << lower) - 1)
        expected_mask = torch.where(valid, mask, 0).to(torch.int32)
        sl = slice(start, start + len(meta))
        for name, observed, expected in (
            ("idx", got[0][0, sl], expected_idx),
            ("count", got[1][0, sl], n[:, 0].to(torch.int32)),
            ("mask", got[2][0, sl], expected_mask),
        ):
            if not torch.equal(observed, expected):
                where = (observed != expected).nonzero()[0].tolist()
                raise AssertionError(f"{name} mismatch chunk={start} local={where}")
    return "bit_exact_full_outputs"


def measure(fn):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    event_ms, wall_ms = [], []
    for _ in range(3):
        a, b = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        begin = time.perf_counter()
        a.record()
        for _ in range(50):
            fn()
        b.record()
        b.synchronize()
        wall_ms.append((time.perf_counter() - begin) * 1000 / 50)
        event_ms.append(a.elapsed_time(b) / 50)
    return dict(
        event_interval_ms=event_ms,
        p50_event_ms=statistics.median(event_ms),
        wall_ms=wall_ms,
        p50_wall_ms=statistics.median(wall_ms),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--case", action="append")
    parser.add_argument(
        "--suite", choices=("original", "generalization"), default="original"
    )
    args = parser.parse_args()
    torch.set_num_threads(8)
    selected = cases() if args.suite == "original" else generalization_cases()
    if args.case:
        selected = [c for c in selected if c["name"] in args.case]
    if args.reverse:
        selected.reverse()
    module = importlib.import_module(
        "cann_ops_nn_custom.ops.index.union_sparse_gen.union_sparse_gen"
    )
    native = module.union_sparse_gen_builder.load().union_sparse_gen_launch
    selected = [s for s in selected if s["by"] == 128 and s["u"] == 8]
    payload = dict(
        device=torch.npu.get_device_name(0),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        install_path=__import__("os").environ.get("ASCEND_CUSTOM_OPP_PATH"),
        visible_devices=__import__("os").environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        suite=args.suite,
        warmup=5,
        repeats=50,
        groups=3,
        results=[],
    )
    for spec in selected:
        begin = time.perf_counter()
        try:
            idx, count, cq, ck, sq, sk, groups, cap, blocks = make_case(spec)
            nidx, ncount, ncq, nck = [t.npu() for t in (idx, count, cq, ck)]
            nsq = sq.npu() if sq is not None else None
            nsk = sk.npu() if sk is not None else None

            def low():
                return native(
                    nidx,
                    ncount,
                    ncq,
                    nck,
                    nsq,
                    nsk,
                    1,
                    spec["by"],
                    spec["u"],
                    1,
                    -1,
                    -1,
                    4,
                    True,
                    0,
                    len(groups),
                    blocks,
                )

            def high():
                return ops.union_sparse_gen(
                    nidx,
                    ncount,
                    cq,
                    ck,
                    sq,
                    sk,
                    block_y=spec["by"],
                    union_size=spec["u"],
                )

            actual = low()
            torch.npu.synchronize()
            precision = check_outputs(actual, groups, cap, spec["by"])
            # The public wrapper must also derive identical output dimensions and values.
            high_actual = high()
            torch.npu.synchronize()
            assert all(
                torch.equal(a.cpu(), b.cpu()) for a, b in zip(actual, high_actual)
            )
            del actual, high_actual
            low_times, high_times = measure(low), measure(high)
            row = dict(
                **spec,
                B=len(spec["q"]),
                T=sum(spec["q"]),
                K=spec.get("k", 513),
                G=len(groups),
                U=cap,
                max_logical_blocks=blocks,
                output_mib=(4 * (spec["by"] + 1) * len(groups) * cap + 4 * len(groups))
                / (1 << 20),
                precision=precision,
                low=low_times,
                wrapper=high_times,
            )
            print(
                json.dumps(
                    dict(
                        name=spec["name"],
                        low_ms=low_times["p50_event_ms"],
                        wrapper_ms=high_times["p50_event_ms"],
                        seconds=time.perf_counter() - begin,
                    )
                ),
                flush=True,
            )
        except Exception as exc:
            row = dict(**spec, error=repr(exc))
            print(json.dumps(row), flush=True)
        payload["results"].append(row)
        Path(args.out).write_text(json.dumps(payload, indent=2))
        gc.collect()
    if any("error" in r for r in payload["results"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
