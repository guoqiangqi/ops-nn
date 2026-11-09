# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate frozen ATK accuracy and determinism/memory cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


OP_NAME = "union_sparse_gen"
EXECUTOR = "executor_union_sparse_gen"


CASES = [
    (
        "y4-unsorted-tail",
        2,
        [33, 0, 9],
        [130, 0, 16],
        17,
        8,
        {"block_y": 4, "is_input_idx_sorted": False, "residual_block_mode": 1},
    ),
    (
        "y4-optional-kv",
        2,
        [40, 0, 5],
        [523, 0, 2],
        17,
        32,
        {
            "block_y": 4,
            "is_input_idx_sorted": False,
            "residual_block_mode": 1,
            "seq_used_q": [33, 0, 4],
            "seq_used_kv": [523, 0, 2],
            "omit_cu_kv": True,
        },
    ),
    ("tiny", 1, [3], [10], 2, 8, {}),
    ("empty-kv", 1, [32], [0], 1, 8, {}),
    ("partial-kv", 1, [7], [7], 3, 8, {}),
    ("full-kv-block", 2, [8], [8], 4, 16, {}),
    ("query-tail", 2, [33], [65], 8, 32, {}),
    ("zero-query-requests", 2, [0, 1, 0, 9], [0, 8, 16, 64], 5, 8, {}),
    ("slot-31", 1, [32], [8], 1, 32, {}),
    ("duplicates", 2, [17], [73], 12, 16, {"duplicates": True}),
    (
        "seq-padding",
        2,
        [8, 16],
        [8192, 4096],
        16,
        8,
        {
            "seq_used_q": [6, 4],
            "seq_used_kv": [4096, 512],
        },
    ),
    (
        "seq-q-only",
        2,
        [16, 8],
        [1024, 512],
        8,
        8,
        {"seq_used_q": [7, 3]},
    ),
    (
        "seq-kv-only",
        2,
        [16, 8],
        [1024, 512],
        8,
        16,
        {"seq_used_kv": [900, 129]},
    ),
    ("capacity-513", 1, [8], [4104], 65, 8, {}),
    ("topk-512", 1, [512], [8192], 512, 8, {}),
    ("model-like", 4, [64, 32, 16], [4096, 2048, 1024], 64, 16, {}),
    ("wide-1024", 1, [32], [8192], 8, 32, {}),
    ("chunk-fallback-1025", 1, [32], [8200], 8, 32, {}),
    ("kv-511", 1, [15], [511], 7, 8, {}),
    ("kv-513", 1, [15], [513], 7, 16, {}),
    ("kv-1023", 1, [31], [1023], 8, 32, {}),
    (
        "multi-request-mixed",
        3,
        [1, 7, 8, 9, 15, 16, 17, 31, 32, 33],
        [0, 7, 8, 9, 63, 64, 65, 255, 256, 257],
        8,
        32,
        {},
    ),
]

MSS_NAMES = {
    "y4-unsorted-tail",
    "y4-optional-kv",
    "tiny",
    "duplicates",
    "slot-31",
    "seq-padding",
    "wide-1024",
    "chunk-fallback-1025",
}


def _spec(name, heads, q_lengths, kv_lengths, top_k, union_size, extra, case_id):
    spec = {
        "name": name,
        "heads": heads,
        "q_storage_lengths": q_lengths,
        "kv_storage_lengths": kv_lengths,
        "top_k": top_k,
        "union_size": union_size,
        "block_x": 1,
        "block_y": 8,
        "is_causal": True,
        "seed": 20261021 + case_id * 7919,
    }
    spec.update(extra)
    return spec


def _case(case_id, spec):
    return {
        "id": case_id,
        "default_seed": spec["seed"],
        "name": OP_NAME,
        "aclnn_name": "",
        "version": "v1",
        "api": "pytorch",
        "api_type": EXECUTOR,
        "expected_error_msg": None,
        "backward": False,
        "standard": {
            "acc": {"single_bm": {}},
            "perf": "not_key",
        },
        "outputs": None,
        "inputs": [
            {
                "name": "npu_marker",
                "type": "tensor",
                "required": True,
                "dtype": "int32",
                "shape": [1],
                "range_values": [0, 0],
                "backward": False,
            },
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    specs = [
        _spec(name, heads, q_lengths, kv_lengths, top_k, union_size, extra, case_id)
        for case_id, (
            name,
            heads,
            q_lengths,
            kv_lengths,
            top_k,
            union_size,
            extra,
        ) in enumerate(CASES)
    ]
    accuracy = [_case(case_id, spec) for case_id, spec in enumerate(specs)]
    mss = [
        _case(case_id, spec)
        for case_id, spec in enumerate(specs)
        if spec["name"] in MSS_NAMES
    ]
    (out / "atk_union_sparse_gen.json").write_text(
        json.dumps(accuracy, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out / "atk_union_sparse_gen_mss.json").write_text(
        json.dumps(mss, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out / "atk_union_sparse_gen_specs.json").write_text(
        json.dumps({str(case_id): spec for case_id, spec in enumerate(specs)}, indent=2)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps({"accuracy": len(accuracy), "mss": len(mss)}, indent=2))


if __name__ == "__main__":
    main()
