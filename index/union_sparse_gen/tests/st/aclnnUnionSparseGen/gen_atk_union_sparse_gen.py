# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Frozen 200-case suite and ATK registered generalization generator."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

OP_NAME = "union_sparse_gen"


FAMILY_COUNTS = {
    "basic": 40,
    "prefix": 32,
    "fixed": 32,
    "count": 48,
    "duplicates": 16,
    "empty": 16,
    "resource": 16,
}
MSS_CASES = {"a2": [72, 1], "a5": [72, 125]}
REJECTED_SPECS = [
    *[{"block_shape": [1, y]} for y in (4, 8, 16)],
    {"union_size": 16},
    {"union_size": 32},
    {"is_input_idx_sorted": False},
    {"residual_block_mode": 1},
    {"mask_type": 2},
    {"layout_sparse_pattern": 0},
]


def spec_at(index):
    if not 0 <= index < 200:
        raise ValueError("delivery case_id must be in [0,200)")
    j = index
    for family, size in FAMILY_COUNTS.items():
        if j < size:
            break
        j -= size
    k_values = [
        1,
        2,
        7,
        16,
        17,
        31,
        32,
        33,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
        1024,
    ]
    k = k_values[j % len(k_values)]
    q = [1, 7, 8, 9, 16, 31, 64, 129][j % 8]
    logical = [1, 2, 16, 64, 128, 129, 512, 2048][(j // 3) % 8]
    qs, ks = [q], [max(q, logical * 128 - j % 127)]
    extra = {}
    pattern = ["random", "overlap", "duplicates", "boundary"][j % 4]
    heads = 1 + int(j % 5 == 0)
    seed_id = index
    if family == "basic" and j in (0, 1):
        k, qs, ks, heads = (
            (16 if j == 0 else 129),
            [11],
            [16383 if j == 0 else 131071],
            1,
        )
    elif family == "prefix":
        qs = [j % 3, 9 + j, 0, 17 + j % 11]
        ks = [max(n, (logical + b) * 128 - b) for b, n in enumerate(qs)]
        extra = {
            "seq_used_q": [max(0, n - b) for b, n in enumerate(qs)],
            "seq_used_kv": [max(0, n - 3 * b) for b, n in enumerate(ks)],
        }
        if j % 3 == 0:
            extra["omit_cu_kv"] = True
    elif family == "fixed":
        # 16 exact pairs; the second half supplies the equivalent prefix.
        pair = j % 16
        seed_id = 72 + pair
        k = k_values[pair % len(k_values)]
        heads = 1 + pair % 2
        slot = [16, 32, 64, 128][pair % 4]
        qs = [slot] * (2 + pair % 3)
        ks = [max(slot, (128 + pair * 7 + b) * 128 - 1) for b in range(len(qs))]
        extra = {
            "seq_used_q": [max(0, slot - 1 - b * 3) for b in range(len(qs))],
            "seq_used_kv": [n - b for b, n in enumerate(ks)],
            "omit_cu_q": j < 16,
            "omit_cu_kv": True,
            "pair_id": pair,
        }
        pattern = ["random", "overlap", "duplicates", "boundary"][pair % 4]
        if pair == 0:
            k, heads, ks = 16, 1, [16384] * len(qs)
            extra["seq_used_kv"] = ks.copy()
    elif family == "count":
        k = [16, 17, 32, 33, 128, 129, 256, 257, 512, 513, 1024, 1][j % 12]
        qs, ks, pattern = [17 + j % 9], [max(128, logical * 128 - 1)], "boundary"
    elif family == "duplicates":
        k = [16, 129, 513, 1024][j % 4]
        qs, ks, pattern = (
            [33 + j],
            [(128 + j) * 128 - 1],
            "overlap" if j < 8 else "duplicates",
        )
    elif family == "empty":
        qs = [0, j % 8, 0, 1 + j % 9]
        ks = [0, 128 + j, 0, 257 + j]
        if j == 0:
            qs, ks = [], []
        elif j == 1:
            qs, ks = [0, 0], [0, 0]
        elif j == 2:
            qs, ks = [16, 16], [0, 0]
            extra = {
                "omit_cu_q": True,
                "omit_cu_kv": True,
                "seq_used_q": [0, 0],
                "seq_used_kv": [0, 0],
            }
        elif j == 3:
            qs, ks = [8, 8], [0, 0]
        pattern = "zero" if j % 2 else "boundary"
    elif family == "resource":
        k = [16, 63, 64, 65, 128, 129, 512, 513][j % 8]
        qs = [11 if j < 8 else 65]
        ks = [[128, 129, 512, 2048, 65536][j % 5] * 128 - 1]
        if j in (14, 15):
            qs, ks, k, heads = (
                [16384 if j == 14 else 2048],
                [16384 if j == 14 else 262144],
                16 if j == 14 else 512,
                1,
            )
        pattern = "random" if j % 2 == 0 else "overlap"
    return dict(
        name=f"{family}_{j:02d}_y128_w8_k{k}",
        family=family,
        heads=heads,
        q_storage_lengths=qs,
        kv_storage_lengths=ks,
        top_k=k,
        union_size=8,
        block_shape=[1, 128],
        mask_type=1,
        is_input_idx_sorted=True,
        residual_block_mode=0,
        pattern=pattern,
        seed=20261112 + seed_id * 7919,
        **extra,
    )


def case_config(index):
    s = spec_at(index)
    b = len(s["q_storage_lengths"])
    h = s["heads"]
    q = sum(s["q_storage_lengths"])
    k = s["top_k"]
    shapes = {
        "sparse_block_idx": [h, q, k],
        "sparse_block_count": [h, q],
        "cu_sqlen_q": [b + 1],
        "cu_sqlen_kv": [b + 1],
        "seq_used_q": [b],
        "seq_used_kv": [b],
    }
    inputs = [
        dict(
            name=n,
            type="tensor",
            required=True,
            dtype="int32",
            shape=shape,
            range_values=[0, 0],
            backward=False,
        )
        for n, shape in shapes.items()
    ]
    # Explicit attributes expose the generated contract in ATK reports.
    for n, v in [
        ("block_shape", s["block_shape"]),
        ("union_size", s["union_size"]),
        ("mask_type", s["mask_type"]),
        ("is_input_idx_sorted", s["is_input_idx_sorted"]),
        ("residual_block_mode", s["residual_block_mode"]),
        ("case_id", index),
    ]:
        if isinstance(v, list):
            # ATK represents an integer-list attribute as per-element attrs,
            # rather than interpreting [1,128] as a scalar random interval.
            inputs.append(
                [
                    dict(
                        name=n,
                        type="attrs",
                        required=True,
                        dtype="int",
                        range_values=value,
                        backward=False,
                    )
                    for value in v
                ]
            )
        else:
            inputs.append(
                dict(
                    name=n,
                    type="attr",
                    required=True,
                    dtype="bool" if isinstance(v, bool) else "int",
                    range_values=v,
                    backward=False,
                )
            )
    return dict(
        id=index,
        default_seed=s["seed"],
        name=OP_NAME,
        aclnn_name="UnionSparseGen",
        version="v2.1",
        api="pytorch",
        api_type="executor_union_sparse_gen",
        backward=False,
        standard={"acc": "equal", "perf": "not_key"},
        inputs=inputs,
        outputs=None,
    )


try:
    from atk.case_generator.generator.base_generator import CaseGenerator
    from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
except ModuleNotFoundError as exc:
    if exc.name != "atk":
        raise
else:

    @GENERATOR_REGISTRY.register("generator_union_sparse_gen")
    class Generator(CaseGenerator):
        def after_case_config(self, case_config):
            from atk.configs.case_config import CaseConfig

            return CaseConfig(**globals()["case_config"](max(int(self.index) - 1, 0)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output-dir", default=str(Path(__file__).parent / "atk_output" / "cases")
    )
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    suites = {
        "": range(200),
        "_mss_a2": MSS_CASES["a2"],
        "_mss_a5": MSS_CASES["a5"],
    }
    for suffix, ids in suites.items():
        (out / f"atk_union_sparse_gen{suffix}.json").write_text(
            json.dumps([case_config(i) for i in ids], indent=2) + "\n",
            encoding="utf8",
            newline="\n",
        )
    (out / "atk_union_sparse_gen_specs.json").write_text(
        json.dumps({str(i): spec_at(i) for i in range(200)}, indent=2) + "\n",
        encoding="utf8",
        newline="\n",
    )
    (out / "rejected_specs.json").write_text(
        json.dumps(REJECTED_SPECS, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(
        "accuracy=200, Y128/W8/sorted/mask1/residual0=200, shared accuracy/performance matrix=200, MSS=2/A2 2/A5"
    )


if __name__ == "__main__":
    main()
