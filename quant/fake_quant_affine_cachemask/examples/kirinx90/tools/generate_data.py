#!/usr/bin/env python3
"""Generate a rounding-safe FakeQuantAffineCachemask fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


ELEMENTS = 32
X_SHAPE = [ELEMENTS, 1]
PARAM_SHAPE = [ELEMENTS]
QUANT_MIN = -200
QUANT_MAX = 200
X_NAME = "float32_input_x_fake_quant_affine_cachemask.bin"
SCALE_NAME = "float32_input_scale_fake_quant_affine_cachemask.bin"
ZERO_POINT_NAME = "int32_input_zero_point_fake_quant_affine_cachemask.bin"
Y_GOLDEN_NAME = "float32_y_golden_fake_quant_affine_cachemask.bin"
MASK_GOLDEN_NAME = "bool_mask_golden_fake_quant_affine_cachemask.bin"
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
    target_qvals = [-205, -201, -200, -199, -1, 0, 1, 199, 200, 201, 205]
    scales = [0.5, 1.0, 2.0, 4.0]
    x_values = []
    scale_values = []
    zero_points = []
    y_values = []
    mask_values = []
    for index in range(ELEMENTS):
        qval = target_qvals[index % len(target_qvals)]
        scale = scales[index % len(scales)]
        zero_point = index % 7 - 3
        # qval+0.25 is exactly representable for the selected power-of-two
        # scales and remains strictly away from all half-way rounding ties.
        x = scale * (qval - zero_point + 0.25)
        clipped = max(QUANT_MIN, min(QUANT_MAX, qval))
        x_values.append(x)
        scale_values.append(scale)
        zero_points.append(zero_point)
        y_values.append((clipped - zero_point) * scale)
        mask_values.append(QUANT_MIN <= qval <= QUANT_MAX)

    x_payload = struct.pack(f"<{ELEMENTS}f", *x_values)
    scale_payload = struct.pack(f"<{ELEMENTS}f", *scale_values)
    zero_point_payload = struct.pack(f"<{ELEMENTS}i", *zero_points)
    y_payload = struct.pack(f"<{ELEMENTS}f", *y_values)
    mask_payload = bytes(mask_values)
    for name, payload in {
        X_NAME: x_payload,
        SCALE_NAME: scale_payload,
        ZERO_POINT_NAME: zero_point_payload,
        Y_GOLDEN_NAME: y_payload,
        MASK_GOLDEN_NAME: mask_payload,
    }.items():
        (output_dir / name).write_bytes(payload)

    metadata = {
        "schema_version": 1,
        "operator": "FakeQuantAffineCachemask",
        "fixture": {
            "x_shape": X_SHAPE,
            "parameter_shape": PARAM_SHAPE,
            "output_shapes": [X_SHAPE, X_SHAPE],
            "axis": 0,
            "quant_min": QUANT_MIN,
            "quant_max": QUANT_MAX,
            "rounding_boundary_policy": "quarter-step-away-from-half-ties",
        },
        "x": record(X_NAME, x_payload, "float32", X_SHAPE),
        "scale": record(SCALE_NAME, scale_payload, "float32", PARAM_SHAPE),
        "zero_point": record(
            ZERO_POINT_NAME, zero_point_payload, "int32", PARAM_SHAPE
        ),
        "golden_y": {
            **record(Y_GOLDEN_NAME, y_payload, "float32", X_SHAPE),
            "verification": {
                "mode": "allclose",
                "dtype": "float32",
                "rtol": 0.0,
                "atol": 0.0,
                "nan_equal": False,
            },
        },
        "golden_mask": {
            **record(MASK_GOLDEN_NAME, mask_payload, "bool", X_SHAPE),
            "verification": {
                "mode": "exact",
                "dtype": "bool",
                "rtol": 0.0,
                "atol": 0.0,
                "nan_equal": False,
            },
        },
        "generation": {
            "method": "independent-python-formula",
            "qval_formula": "nearby_int(x / scale) + zero_point",
            "y_formula": "(clip(qval, quant_min, quant_max) - zero_point) * scale",
            "mask_formula": "quant_min <= qval <= quant_max",
        },
        "provenance": {
            "repository": "https://gitcode.com/cann/ops-nn.git",
            "ref": "v9.0.0",
            "commit": "0413e303e6cd1986b592c3e039f2579ac0f10b62",
            "contract_source": (
                "quant/fake_quant_affine_cachemask/tests/ut/op_host/"
                "test_fake_quant_affine_cachemask_tiling.cpp:"
                "test_fake_quant_affine_cachemask_float32"
            ),
            "formula_source": (
                "quant/fake_quant_affine_cachemask/docs/"
                "aclnnFakeQuantPerChannelAffineCachemask.md"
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
