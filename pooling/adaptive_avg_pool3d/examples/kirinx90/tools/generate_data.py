#!/usr/bin/env python3
"""Generate and verify a deterministic AdaptiveAvgPool3d float16 fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


INPUT_SHAPE = [1, 64, 24, 24, 10]
OUTPUT_SHAPE = [1, 16, 12, 12, 10]
OUTPUT_SIZE = [16, 12, 12]
_, INPUT_D, INPUT_H, INPUT_W, CHANNELS = INPUT_SHAPE
_, OUTPUT_D, OUTPUT_H, OUTPUT_W, _ = OUTPUT_SHAPE
INPUT_COUNT = INPUT_D * INPUT_H * INPUT_W * CHANNELS
OUTPUT_COUNT = OUTPUT_D * OUTPUT_H * OUTPUT_W * CHANNELS
INPUT_BYTES = INPUT_COUNT * 2
OUTPUT_BYTES = OUTPUT_COUNT * 2
INPUT_NAME = "float16_input_adaptive_avg_pool3d.bin"
GOLDEN_NAME = "float16_golden_adaptive_avg_pool3d.bin"
OUTPUT_NAME = "float16_output_adaptive_avg_pool3d.bin"
MANIFEST_NAME = "data_manifest.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def output_offset(output_d: int, output_h: int, output_w: int, channel: int) -> float:
    return float((output_d * 3 + output_h * 5 + output_w * 7 + channel) % 17 - 8)


def input_value(depth: int, height: int, width: int, channel: int) -> float:
    output_d = depth // 4
    output_h = height // 2
    output_w = width // 2
    local_index = (depth % 4) * 4 + (height % 2) * 2 + (width % 2)
    return output_offset(output_d, output_h, output_w, channel) + local_index - 7.5


def build_input_values() -> list[float]:
    return [
        input_value(depth, height, width, channel)
        for depth in range(INPUT_D)
        for height in range(INPUT_H)
        for width in range(INPUT_W)
        for channel in range(CHANNELS)
    ]


def build_golden_values() -> list[float]:
    return [
        output_offset(depth, height, width, channel)
        for depth in range(OUTPUT_D)
        for height in range(OUTPUT_H)
        for width in range(OUTPUT_W)
        for channel in range(CHANNELS)
    ]


def pack_float16(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}e", *values)


def unpack_float16(payload: bytes, expected_size: int, label: str) -> list[float]:
    if len(payload) != expected_size:
        raise ValueError(f"{label} must contain {expected_size} bytes, got {len(payload)}")
    return [item[0] for item in struct.iter_unpack("<e", payload)]


def file_record(path: str, payload: bytes, shape: list[int]) -> dict:
    return {
        "path": path,
        "dtype": "float16",
        "shape": shape,
        "format": "ND",
        "byte_order": "little",
        "size": len(payload),
        "sha256": sha256_bytes(payload),
    }


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    input_payload = pack_float16(build_input_values())
    golden_payload = pack_float16(build_golden_values())
    (output_dir / INPUT_NAME).write_bytes(input_payload)
    (output_dir / GOLDEN_NAME).write_bytes(golden_payload)

    metadata = {
        "schema_version": 1,
        "operator": "AdaptiveAvgPool3d",
        "fixture": {
            "input_shape": INPUT_SHAPE,
            "output_shape": OUTPUT_SHAPE,
            "output_size": OUTPUT_SIZE,
            "dtype": "float16",
            "format": "ND",
            "pool_block": [4, 2, 2],
        },
        "input": file_record(INPUT_NAME, input_payload, INPUT_SHAPE),
        "golden": {
            **file_record(GOLDEN_NAME, golden_payload, OUTPUT_SHAPE),
            "comparison": {"method": "byte-exact"},
        },
        "generation": {
            "method": "independent-uniform-adaptive-average",
            "formula": (
                "each 4x2x2 block is offset + (local_index - 7.5), "
                "so its exact average is offset"
            ),
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "contract_source": (
                "pooling/adaptive_avg_pool3d/tests/ut/op_host/"
                "test_adaptive_avg_pool3d_tiling.cpp:"
                "test_case_multi_w_float16_1"
            ),
            "semantics_source": (
                "pooling/adaptive_avg_pool3d/docs/"
                "aclnnAdaptiveAvgPool3d.md"
            ),
        },
    }
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def independently_pool(inputs: list[float]) -> list[float]:
    values = []
    for output_d in range(OUTPUT_D):
        for output_h in range(OUTPUT_H):
            for output_w in range(OUTPUT_W):
                for channel in range(CHANNELS):
                    total = 0.0
                    for local_d in range(4):
                        for local_h in range(2):
                            for local_w in range(2):
                                depth = output_d * 4 + local_d
                                height = output_h * 2 + local_h
                                width = output_w * 2 + local_w
                                flat = (
                                    ((depth * INPUT_H + height) * INPUT_W + width)
                                    * CHANNELS
                                    + channel
                                )
                                total += inputs[flat]
                    values.append(total / 16.0)
    return values


def verify_output(input_path: Path, golden_path: Path, output_path: Path) -> dict:
    input_payload = input_path.read_bytes()
    inputs = unpack_float16(input_payload, INPUT_BYTES, "input")
    if inputs != build_input_values():
        raise ValueError("input does not match the deterministic float16 fixture")
    expected_payload = pack_float16(independently_pool(inputs))
    if golden_path.read_bytes() != expected_payload:
        raise ValueError("golden does not match independent 4x2x2 averaging")
    if output_path.read_bytes() != expected_payload:
        raise ValueError(
            "output does not match independent AdaptiveAvgPool3d byte-exact oracle"
        )
    return {
        "element_count": OUTPUT_COUNT,
        "pool_block": [4, 2, 2],
        "comparison": {"method": "byte-exact"},
        "input_sha256": sha256_bytes(input_payload),
        "golden_sha256": sha256_bytes(golden_path.read_bytes()),
        "output_sha256": sha256_bytes(output_path.read_bytes()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(generate(arguments.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
