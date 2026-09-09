#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Replay repository Llama2-labelled signatures; not full-model evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from generate_cases import VERSION, capabilities, materialize, row


def generate(destination, seed):
    source = (
        Path(__file__).resolve().parents[2]
        / "ut/op_host/test_quant_batch_matmul_v3.csv"
    )
    wanted = {"Key-llama2-case29", "Key-llama2-case35"}
    selected = [
        r
        for r in csv.DictReader(source.open(encoding="utf-8"))
        if r["socVersion"] == "Ascend950" and r["prefix"] in wanted
    ]
    if {r["prefix"] for r in selected} != wanted or len(selected) != 2:
        raise ValueError("Expected exactly two repository network-labelled regressions")
    cap = next(c for c in capabilities() if c["scene"] == "S05" and c["bias"] is None)
    cases = []
    for index, record in enumerate(selected):
        expected = dict(
            x1Dtype="INT8",
            x2Dtype="INT8",
            scaleDtype="FLOAT",
            yDtype="FLOAT16",
            pertokenFlag="1",
            biasFlag="0",
            offsetFlag="0",
            quantMode="1",
            x1Format="ND",
            x2Format="ND",
            x1dim="3",
            x2dim="3",
        )
        if any(record[k] != value for k, value in expected.items()):
            raise ValueError("Source signature changed; review its scene mapping")
        case = materialize(
            cap,
            seed,
            700000 + index * 4,
            "REPO_NETWORK_REGRESSION",
            ((int(record["batchA"]),), (int(record["batchB"]),)),
            (bool(int(record["transA"])), bool(int(record["transB"]))),
            shape=tuple(int(record[k]) for k in ("m", "n", "k")),
        )
        case["provenance"] = dict(
            source="tests/ut/op_host/test_quant_batch_matmul_v3.csv",
            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            source_case=record["caseName"],
            label=record["prefix"],
            limitation="Repository label only; model revision/layer not provided",
        )
        cases.append(case)
    destination.mkdir(parents=True, exist_ok=True)
    for api in ("kernel", "aclnn"):
        rows = [row(c, api) for c in cases]
        with (destination / f"ttk_{api}_mix_nd.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (destination / "manifest.json").write_text(
        json.dumps(
            dict(
                version=VERSION, master_seed=seed, cases=cases, network_supplied=False
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(
        f"Generated {len(generate(args.directory, args.seed))} repository regressions"
    )
