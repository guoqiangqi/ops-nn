#!/usr/bin/env python3
"""Generate a deterministic, rounding-safe GroupQuant fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


X_SHAPE = [6, 4]
SCALE_SHAPE = [4, 4]
GROUP_INDEX_SHAPE = [4]
OFFSET_SHAPE = [1]
X_NAME = "float32_input_x_group_quant.bin"
SCALE_NAME = "float32_input_scale_group_quant.bin"
GROUP_INDEX_NAME = "int32_input_group_index_group_quant.bin"
OFFSET_NAME = "float32_input_offset_group_quant.bin"
GOLDEN_NAME = "int8_golden_group_quant.bin"
MANIFEST_NAME = "data_manifest.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def record(name: str, payload: bytes, dtype: str, shape: list[int]) -> dict:
    return {
        "path": name,
        "dtype": dtype,
        "shape": shape,
        "format": "ND",
        "byte_order": "little",
        "size": len(payload),
        "sha256": sha256_bytes(payload),
    }


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    x_values = [float((index * 5) % 25 - 12) for index in range(24)]
    # The official kernel defines group_index as non-decreasing cumulative row
    # ends with the last value equal to x.shape[0]. Integer scales keep expected
    # int8 values exact while distinct groups make boundary selection observable.
    scale_values = [
        float(group + 1)
        for group in range(4)
        for _column in range(4)
    ]
    group_index_values = [1, 3, 5, 6]
    offset_values = [0.0]
    y_values = []
    group = 0
    for row in range(6):
        while row >= group_index_values[group]:
            group += 1
        y_values.extend(
            round(x_values[row * 4 + column] * scale_values[group * 4 + column])
            for column in range(4)
        )

    x_payload = struct.pack("<24f", *x_values)
    scale_payload = struct.pack("<16f", *scale_values)
    group_index_payload = struct.pack("<4i", *group_index_values)
    offset_payload = struct.pack("<f", *offset_values)
    golden_payload = struct.pack("<24b", *y_values)
    payloads = {
        X_NAME: x_payload,
        SCALE_NAME: scale_payload,
        GROUP_INDEX_NAME: group_index_payload,
        OFFSET_NAME: offset_payload,
        GOLDEN_NAME: golden_payload,
    }
    for name, payload in payloads.items():
        (output_dir / name).write_bytes(payload)

    metadata = {
        "schema_version": 1,
        "operator": "GroupQuant",
        "fixture": {
            "x_shape": X_SHAPE,
            "scale_shape": SCALE_SHAPE,
            "group_index_shape": GROUP_INDEX_SHAPE,
            "group_index_values": group_index_values,
            "offset_shape": OFFSET_SHAPE,
            "output_shape": X_SHAPE,
            "dst_type": 2,
            "rounding_boundary_policy": "integer-valued-prequantized-values",
        },
        "x": record(X_NAME, x_payload, "float32", X_SHAPE),
        "scale": record(SCALE_NAME, scale_payload, "float32", SCALE_SHAPE),
        "group_index": record(
            GROUP_INDEX_NAME, group_index_payload, "int32", GROUP_INDEX_SHAPE
        ),
        "offset": record(OFFSET_NAME, offset_payload, "float32", OFFSET_SHAPE),
        "golden": {
            **record(GOLDEN_NAME, golden_payload, "int8", X_SHAPE),
            "verification": {
                "mode": "exact",
                "dtype": "bytes",
                "rtol": 0.0,
                "atol": 0.0,
                "nan_equal": False,
            },
        },
        "generation": {
            "method": "independent-python-formula",
            "formula": "int8(round(x * scale[group_for_row] + offset))",
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "contract_source": (
                "quant/group_quant/tests/ut/op_host/"
                "test_group_quant_tiling.cpp:tiling_demo_case"
            ),
            "formula_source": "quant/group_quant/docs/aclnnGroupQuant.md",
            "group_index_source": (
                "quant/group_quant/op_kernel/group_quant_base.h:"
                "CheckGroupIndex"
            ),
        },
    }
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(generate(arguments.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
