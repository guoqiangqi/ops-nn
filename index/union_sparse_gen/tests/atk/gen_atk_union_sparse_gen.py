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


def spec_at(index):
    # First seven cases provide one representative of each architecture key.
    key_profiles = [
        (128, 8, 16, 128, True, 0),
        (128, 8, 129, 1024, True, 0),
        (8, 8, 513, 2048, True, 0),
        (128, 8, 16, 64, False, 1),
        (128, 8, 513, 1048576, False, 1),
        (128, 16, 17, 129, True, 0),
        (128, 32, 17, 129, True, 0),
    ]
    if index < len(key_profiles):
        y, w, k, l, ordered, res = key_profiles[index]
        qs, ks, extra = [w + 3], [l * y - 1], {}
    else:
        i = index - 7
        y = 128 if index < 167 else (4, 8, 16)[i % 3]
        w = (8, 8, 8, 16, 32)[i % 5]
        k = (
            1,
            2,
            7,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            65,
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
        )[i % 21]
        l = (1, 2, 16, 63, 64, 127, 128, 129, 511, 512, 513, 2048, 65536)[(i // 4) % 13]
        ordered = bool((i // 2) % 2)
        res = i % 2
        qs = [w + 1] if i % 3 else [0, 1, w - 1, w, w + 3]
        ks = [max(0, l * y - 1 - j * y) for j in range(len(qs))]
        extra = {}
        if i % 4 == 0:
            extra["seq_used_q"] = [max(0, n - (j % 3)) for j, n in enumerate(qs)]
        if i % 4 in (0, 1):
            extra["seq_used_kv"] = [max(0, n - j - 1) for j, n in enumerate(ks)]
        if i % 8 == 0:
            extra["omit_cu_kv"] = True
    return dict(
        name=f"case_{index:03d}_y{y}_w{w}_k{k}",
        heads=1 + int(index % 7 == 0),
        q_storage_lengths=qs,
        kv_storage_lengths=ks,
        top_k=k,
        union_size=w,
        block_y=y,
        mask_type=1,
        is_input_idx_sorted=ordered,
        residual_block_mode=res,
        pattern="random"
        if index == 4
        else ("random", "overlap", "duplicates", "boundary", "zero")[index % 5],
        seed=20261111 + index * 7919,
        **extra,
    )


def case_config(index):
    s = spec_at(index)
    b = len(s["q_storage_lengths"])
    h = s["heads"]
    q = sum(s["q_storage_lengths"])
    k = s["top_k"]
    shapes = {
        "sparse_idx": [h, q, k],
        "sparse_count": [h, q],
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
        ("block_y", s["block_y"]),
        ("union_size", s["union_size"]),
        ("mask_type", s["mask_type"]),
        ("is_input_idx_sorted", s["is_input_idx_sorted"]),
        ("residual_block_mode", s["residual_block_mode"]),
        ("case_id", index),
    ]:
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
    p.add_argument("--output-dir", default=str(Path(__file__).parent))
    a = p.parse_args()
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    suites = {
        "": range(200),
        "_perf": range(200),
        "_mss_a2": [0, 1, 2, 3, 4],
        "_mss_a5": [0, 3, 4, 5, 6],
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
    print("accuracy=200, Y128=166, performance=200, MSS=5/architecture")


if __name__ == "__main__":
    main()
