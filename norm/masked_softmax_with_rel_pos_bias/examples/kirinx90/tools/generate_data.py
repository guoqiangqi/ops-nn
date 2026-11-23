#!/usr/bin/env python3
"""Generate a deterministic MaskedSoftmaxWithRelPosBias float32 fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


X_SHAPE = [48, 1, 1, 16, 16]
MASK_SHAPE = [1, 16, 16]
BIAS_SHAPE = [1, 16, 16]
OUTPUT_SHAPE = X_SHAPE
ROWS_PER_BATCH = 16
ROW_SIZE = 16
BATCHES = 48
X_ELEMENTS = math.prod(X_SHAPE)
AUX_ELEMENTS = math.prod(MASK_SHAPE)
SCALE_VALUE = 2.0
INNER_PRECISION_MODE = 0
RTOL = 1e-4
ATOL = 1e-5

X_VALUES = [(index % 17 - 8) / 8.0 for index in range(X_ELEMENTS)]
MASK_VALUES = [(index % 5 - 2) / 16.0 for index in range(AUX_ELEMENTS)]
BIAS_VALUES = [(index % 7 - 3) / 32.0 for index in range(AUX_ELEMENTS)]

X_NAME = "float32_input_x_masked_softmax_with_rel_pos_bias.bin"
MASK_NAME = "float32_input_atten_mask_masked_softmax_with_rel_pos_bias.bin"
BIAS_NAME = "float32_input_relative_pos_bias_masked_softmax_with_rel_pos_bias.bin"
GOLDEN_NAME = "float32_golden_masked_softmax_with_rel_pos_bias.bin"
MANIFEST_NAME = "data_manifest.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def pack_float32(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def unpack_float32(payload: bytes, count: int, label: str) -> list[float]:
    expected_size = count * 4
    if len(payload) != expected_size:
        raise ValueError(
            f"{label} must contain {count} float32 values "
            f"({expected_size} bytes), got {len(payload)} bytes"
        )
    return [item[0] for item in struct.iter_unpack("<f", payload)]


def masked_softmax(
    x_values: list[float],
    mask_values: list[float],
    bias_values: list[float],
) -> list[float]:
    if len(x_values) != X_ELEMENTS:
        raise ValueError(f"x must contain {X_ELEMENTS} values")
    if len(mask_values) != AUX_ELEMENTS or len(bias_values) != AUX_ELEMENTS:
        raise ValueError(f"mask and bias must each contain {AUX_ELEMENTS} values")

    output: list[float] = []
    for batch in range(BATCHES):
        for row in range(ROWS_PER_BATCH):
            x_offset = (batch * ROWS_PER_BATCH + row) * ROW_SIZE
            aux_offset = row * ROW_SIZE
            logits = [
                SCALE_VALUE * x_values[x_offset + column]
                + mask_values[aux_offset + column]
                + bias_values[aux_offset + column]
                for column in range(ROW_SIZE)
            ]
            maximum = max(logits)
            exponentials = [math.exp(value - maximum) for value in logits]
            denominator = sum(exponentials)
            output.extend(value / denominator for value in exponentials)
    return output


def file_record(path: str, payload: bytes, shape: list[int]) -> dict:
    return {
        "path": path,
        "dtype": "float32",
        "shape": shape,
        "format": "ND",
        "byte_order": "little",
        "size": len(payload),
        "sha256": sha256_bytes(payload),
    }


def generate(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    x_payload = pack_float32(X_VALUES)
    mask_payload = pack_float32(MASK_VALUES)
    bias_payload = pack_float32(BIAS_VALUES)
    x_values = unpack_float32(x_payload, X_ELEMENTS, "x")
    mask_values = unpack_float32(mask_payload, AUX_ELEMENTS, "atten_mask")
    bias_values = unpack_float32(bias_payload, AUX_ELEMENTS, "relative_pos_bias")
    golden_payload = pack_float32(
        masked_softmax(x_values, mask_values, bias_values)
    )

    for name, payload in (
        (X_NAME, x_payload),
        (MASK_NAME, mask_payload),
        (BIAS_NAME, bias_payload),
        (GOLDEN_NAME, golden_payload),
    ):
        (output_dir / name).write_bytes(payload)

    comparison = {
        "method": "allclose",
        "rtol": RTOL,
        "atol": ATOL,
        "equal_nan": False,
    }
    metadata = {
        "schema_version": 1,
        "operator": "MaskedSoftmaxWithRelPosBias",
        "fixture": {
            "input_shapes": [X_SHAPE, MASK_SHAPE, BIAS_SHAPE],
            "output_shape": OUTPUT_SHAPE,
            "dtype": "float32",
            "format": "ND",
            "scale_value": SCALE_VALUE,
            "inner_precision_mode": INNER_PRECISION_MODE,
        },
        "x": file_record(X_NAME, x_payload, X_SHAPE),
        "atten_mask": file_record(MASK_NAME, mask_payload, MASK_SHAPE),
        "relative_pos_bias": file_record(BIAS_NAME, bias_payload, BIAS_SHAPE),
        "golden": {
            **file_record(GOLDEN_NAME, golden_payload, OUTPUT_SHAPE),
            "comparison": comparison,
        },
        "generation": {
            "method": "independent-python-formula",
            "formula": (
                "softmax(2.0 * x + atten_mask + relative_pos_bias) "
                "along the last axis"
            ),
            "stability": "subtract row maximum before exp",
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "contract_source": (
                "norm/masked_softmax_with_rel_pos_bias/tests/ut/op_host/"
                "test_masked_softmax_with_rel_pos_bias_tiling.cpp:B_tiling_50"
            ),
            "formula_source": (
                "norm/masked_softmax_with_rel_pos_bias/README.md"
            ),
        },
    }
    (output_dir / MANIFEST_NAME).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def allclose(actual: list[float], expected: list[float]) -> tuple[bool, float]:
    errors = [abs(left - right) for left, right in zip(actual, expected)]
    return (
        all(
            math.isclose(left, right, rel_tol=RTOL, abs_tol=ATOL)
            for left, right in zip(actual, expected)
        ),
        max(errors, default=0.0),
    )


def verify_output(
    x_path: Path,
    mask_path: Path,
    bias_path: Path,
    golden_path: Path,
    output_path: Path,
) -> dict:
    x_values = unpack_float32(x_path.read_bytes(), X_ELEMENTS, "x")
    mask_values = unpack_float32(
        mask_path.read_bytes(), AUX_ELEMENTS, "atten_mask"
    )
    bias_values = unpack_float32(
        bias_path.read_bytes(), AUX_ELEMENTS, "relative_pos_bias"
    )
    expected = masked_softmax(x_values, mask_values, bias_values)
    golden = unpack_float32(golden_path.read_bytes(), X_ELEMENTS, "golden")
    output = unpack_float32(output_path.read_bytes(), X_ELEMENTS, "output")
    golden_passed, _ = allclose(golden, expected)
    if not golden_passed:
        raise ValueError("golden does not match the independent allclose oracle")
    output_passed, max_abs_error = allclose(output, expected)
    if not output_passed:
        raise ValueError("output does not match the independent allclose oracle")
    return {
        "element_count": X_ELEMENTS,
        "max_abs_error": max_abs_error,
        "comparison": {
            "method": "allclose",
            "rtol": RTOL,
            "atol": ATOL,
            "equal_nan": False,
        },
        "input_sha256s": [
            sha256_bytes(path.read_bytes())
            for path in (x_path, mask_path, bias_path)
        ],
        "golden_sha256": sha256_bytes(golden_path.read_bytes()),
        "output_sha256": sha256_bytes(output_path.read_bytes()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(generate(arguments.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
