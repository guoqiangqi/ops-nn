#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Generate reproducible NDHWC TTK matrices without executing device tests."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random


FIELDS = (
    "testcase_name",
    "op_name",
    "input_shapes",
    "input_dtypes",
    "input_formats",
    "input_ori_shapes",
    "input_ori_formats",
    "output_shapes",
    "output_dtypes",
    "output_formats",
    "output_ori_shapes",
    "output_ori_formats",
    "attributes",
    "input_data_ranges",
)
DTYPES = ("float16", "float32")
CHANNELS = (
    1,
    2,
    3,
    7,
    8,
    9,
    15,
    16,
    31,
    32,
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
    513,
)
SPATIAL = (
    (1, 1, 1),
    (2, 1, 1),
    (1, 3, 5),
    (3, 1, 7),
    (3, 5, 1),
    (2, 3, 5),
    (3, 5, 7),
    (7, 9, 11),
    (16, 31, 33),
    (1, 1, 63),
    (1, 1, 64),
    (1, 1, 65),
    (1, 1, 65537),
    (1, 1, 131073),
    (1, 1, 262145),
)


def row(name, shape, dtype, fmt="NDHWC", data_range=(-1, 1)):
    shape = tuple(shape)
    channel_last = fmt in ("NHWC", "NDHWC")
    output = list(shape)
    for axis in range(1, len(shape) - 1) if channel_last else range(2, len(shape)):
        output[axis] = 1
    outputs = (tuple(output), tuple(output))
    values = (
        name,
        "in_training_reduce_v2",
        (shape,),
        (dtype,),
        (fmt,),
        (shape,),
        (fmt,),
        outputs,
        ("float32", "float32"),
        ("ND", "ND"),
        outputs,
        ("ND", "ND"),
        {},
        (data_range,),
    )
    return {
        key: value if isinstance(value, str) else repr(value)
        for key, value in zip(FIELDS, values)
    }


def write(output_dir, name, rows):
    assert len(rows) == len({item["testcase_name"] for item in rows})
    path = output_dir / (name + ".csv")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return {
        "file": path.name,
        "cases": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261012)
    manifests = []
    general = {"uniform": [], "normal": []}
    mandatory = [(2, 3, 5, 7, channels) for channels in CHANNELS]
    mandatory += [
        (1, *spatial, channels) for channels in (1, 3, 7) for spatial in SPATIAL
    ]
    mandatory += [(n, 2, 3, 5, 129) for n in (1, 2, 3, 31, 32, 63, 64, 65)]
    for distribution, dtype in itertools.product(general, DTYPES):
        shapes = list(dict.fromkeys(mandatory))
        seen = set(shapes)
        while len(shapes) < 250:
            shape = (
                rng.choice((1, 2, 3, 4, 8, 31, 65)),
                *rng.choice(SPATIAL),
                rng.choice(CHANNELS),
            )
            if math.prod(shape) <= 8 * 1024 * 1024 and shape not in seen:
                shapes.append(shape)
                seen.add(shape)
        for index, shape in enumerate(shapes):
            name = f"ndhwc_gen_{distribution}_{dtype}_{index:03d}"
            general[distribution].append(row(name, shape, dtype))
    for distribution, rows in general.items():
        manifests.append(write(args.output_dir, "generalization_" + distribution, rows))

    smoke_shapes = (
        (1, 1, 1, 1, 1),
        (2, 3, 5, 7, 3),
        (3, 1, 1, 65, 7),
        (1, 3, 5, 7, 129),
        (1, 1, 1, 131073, 1),
        (1, 17, 31, 33, 9),
    )
    smoke = [
        row(f"ndhwc_smoke_{dtype}_{index}", shape, dtype)
        for dtype in DTYPES
        for index, shape in enumerate(smoke_shapes)
    ]
    manifests.append(write(args.output_dir, "smoke", smoke))

    perf_shapes = [
        (n, depth, size, size, c)
        for n, depth, size, c in itertools.product(
            (1, 4), (2, 8), (7, 14), (16, 64, 128, 256)
        )
    ]
    perf_shapes += [(1, 3, 5, 7, c) for c in CHANNELS]
    perf_shapes += [(1, *spatial, c) for c in (1, 3, 7) for spatial in SPATIAL[-3:]]
    perf_shapes = list(dict.fromkeys(perf_shapes))
    while len(perf_shapes) < 100:
        shape = (rng.choice((1, 2, 4, 8)), *rng.choice(SPATIAL), rng.choice(CHANNELS))
        if math.prod(shape) <= 8 * 1024 * 1024 and shape not in perf_shapes:
            perf_shapes.append(shape)
    performance, reference, geir = [], [], []
    for dtype in DTYPES:
        for index, shape in enumerate(perf_shapes):
            name = f"ndhwc_perf_{dtype}_{index:03d}"
            performance.append(row(name, shape, dtype))
            n, d, h, w, c = shape
            reference.append(
                row(name.replace("ndhwc_", "nhwc_"), (n, d * h, w, c), dtype, "NHWC")
            )
            if index % 2 == 0:
                geir.append(row(name.replace("perf", "geir"), shape, dtype))
    manifests.append(write(args.output_dir, "performance", performance))
    manifests.append(write(args.output_dir, "performance_nhwc_reference", reference))
    manifests.append(write(args.output_dir, "geir", geir))
    threshold = [
        row(f"ndhwc_threshold_{dtype}_c{c}_r{r}", (3, 1, 1, r, c), dtype)
        for dtype, c, r in itertools.product(DTYPES, (1, 2, 3, 7, 8, 9), (63, 64, 65))
    ]
    manifests.append(write(args.output_dir, "threshold", threshold))
    manifest = {
        "seed": 20261012,
        "max_generalization_elements": 8 * 1024 * 1024,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cases": manifests,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifests, indent=2))


if __name__ == "__main__":
    main()
