# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""CPU cross-reference, full NPU precision and frozen full-chain A/B timings."""

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
import subprocess
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch_npu  # noqa: F401
import cann_ops_nn_custom  # noqa: F401
from gen_atk_union_sparse_gen import spec_at
from union_sparse_gen_data import build_inputs, geometry
from executor_union_sparse_gen import fused, reference, digest
from npu_small_ops import SmallOps

p = argparse.ArgumentParser()
p.add_argument("--arch", required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--mode", choices=["screen", "full", "model"], default="full")
p.add_argument("--case-ids", default=None)
a = p.parse_args()
torch.set_num_threads(1)
vendor = Path(os.environ["USM_EXPECTED_VENDOR"])
files = (
    list(vendor.glob("op_impl/ai_core/tbe/kernel/*/union_sparse_gen/*.o"))
    + [vendor / "op_api/lib/libcust_opapi.so"]
    + list(vendor.rglob("libcust_opmaster_rt2.0.so"))
)
data = dict(
    arch=a.arch,
    device=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
    mode=a.mode,
    binaries={
        str(f.relative_to(vendor)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
    },
    records=[],
)


def measure(fn):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    ev = []
    wall = []
    for _ in range(3):
        start, end = (
            torch.npu.Event(enable_timing=True),
            torch.npu.Event(enable_timing=True),
        )
        begin = time.perf_counter()
        start.record()
        for _ in range(50):
            fn()
        end.record()
        end.synchronize()
        ev.append(start.elapsed_time(end) * 1000 / 50)
        wall.append((time.perf_counter() - begin) * 1e6 / 50)
    return dict(event_us=ev, event_median_us=statistics.median(ev), wall_us=wall)


def compare(got, expected):
    assert len(got) == 3
    for t, e in zip(got, expected):
        assert (
            t.dtype == e.dtype == torch.int32
            and t.shape == e.shape
            and torch.equal(t.cpu(), e)
        )


ids = (
    [0, 1, 2, 3, 4, 5, 6, 7, 20, 40, 80, 100, 140, 166, 180, 199]
    if a.mode == "screen"
    else ([198, 199] if a.mode == "model" else list(range(200)))
)
if a.case_ids is not None:
    ids = [int(v) for v in a.case_ids.split(",")]
for i in ids:
    s = spec_at(i)
    cpu = build_inputs(s)
    expected = reference(s, cpu)
    # Independent scalar oracle, not copied from the NPU pipeline.
    scalar_checked = a.mode == "full" and expected[2].numel() <= 65536
    if scalar_checked:
        compare(reference(s, cpu, False), expected)
    x = {n: v.npu() if v is not None else None for n, v in cpu.items()}
    compare(fused(s, x), expected)
    rec = dict(
        case_id=i,
        spec=s,
        geometry=geometry(s),
        input_sha256=digest(cpu.values()),
        output_sha256=digest(expected),
        precision=True,
        scalar_checked=scalar_checked,
        results=[],
    )
    runners = {"fused": lambda: fused(s, x)}
    algs = ("sort", "dense")
    for alg in algs:
        try:
            runner = SmallOps(s, x, a.arch, alg)
        except ValueError:
            continue
        compare(runner(), expected)
        runners[alg] = runner

    def check_ownership(label):
        card = os.environ.get("USM_DEVICE")
        if card is None:
            raise RuntimeError(
                "USM_DEVICE physical id is required for performance ownership checks"
            )
        proc = subprocess.check_output(
            ["npu-smi", "info", "-t", "proc-mem", "-i", card], text=True
        )
        pids = set(map(int, re.findall(r"Process id:\s*(\d+)", proc)))
        foreign = pids - {os.getpid()}
        rec.setdefault("ownership", []).append(
            dict(
                label=label,
                pids=sorted(pids),
                foreign=sorted(foreign),
                time_ns=time.time_ns(),
            )
        )
        if foreign:
            data.setdefault("invalid_windows", []).append(rec)
            a.output.write_text(json.dumps(data, indent=2))
            raise RuntimeError(("FOREIGN_WINDOW_INVALID", i, label, sorted(foreign)))

    for window in ("forward", "reverse"):
        check_ownership(window + "_before")
        names = list(runners)
        if window == "reverse":
            names.reverse()
        for name in names:
            rec["results"].append(
                dict(window=window, pipeline=name, **measure(runners[name]))
            )
        check_ownership(window + "_after")
    data["records"].append(rec)
    a.output.write_text(json.dumps(data, indent=2))
    print("PASS", i, flush=True)
print("COMPLETE", len(data["records"]), flush=True)
