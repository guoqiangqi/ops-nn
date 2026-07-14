#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np

SEED = 20250714


def float32_to_bfloat16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)


def bfloat16_to_float32(values):
    return (np.asarray(values, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def cast(values, dtype):
    if dtype == "float32":
        return np.asarray(values, dtype=np.float32)
    if dtype == "float16":
        return np.asarray(values, dtype=np.float16)
    if dtype == "bfloat16":
        return bfloat16_to_float32(float32_to_bfloat16(values))
    raise ValueError(f"unsupported dtype: {dtype}")


def write_tensor(path, values, dtype):
    if dtype == "bfloat16":
        float32_to_bfloat16(values).tofile(path)
    else:
        np.asarray(values, dtype=np.dtype(dtype)).tofile(path)


def generate(dtype, rows, classes, case_dir):
    rng = np.random.default_rng(SEED)
    input_dir = case_dir / "input"
    output_dir = case_dir / "output"
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    features = cast(rng.normal(0.0, 1.0, size=(rows, classes)).astype(np.float32), dtype)
    label_logits = rng.normal(0.0, 1.0, size=(rows, classes)).astype(np.float32)
    label_logits -= np.max(label_logits, axis=-1, keepdims=True)
    labels = np.exp(label_logits)
    labels /= np.sum(labels, axis=-1, keepdims=True)
    labels = cast(labels, dtype)

    compute_features = np.asarray(features, dtype=np.float32)
    compute_labels = np.asarray(labels, dtype=np.float32)
    row_max = np.max(compute_features, axis=-1, keepdims=True)
    shifted = compute_features - row_max
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_softmax = shifted - log_sum_exp
    softmax = np.exp(log_softmax)
    loss = cast(-np.sum(compute_labels * log_softmax, axis=-1), dtype)
    backprop = cast(softmax - compute_labels, dtype)

    write_tensor(input_dir / "features.bin", features, dtype)
    write_tensor(input_dir / "labels.bin", labels, dtype)
    write_tensor(output_dir / "golden_loss.bin", loss, dtype)
    write_tensor(output_dir / "golden_backprop.bin", backprop, dtype)
    metadata = {"dtype": dtype, "shape": [rows, classes], "seed": SEED, "labels_axis_sum_max_error":
                float(np.max(np.abs(np.sum(compute_labels, axis=-1) - 1.0)))}
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, sort_keys=True))


CASE_DTYPE = "float16"
CASE_ROWS = 4096
CASE_CLASSES = 1024


def main():
    generate(CASE_DTYPE, CASE_ROWS, CASE_CLASSES, Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
