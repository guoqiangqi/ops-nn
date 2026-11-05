#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Load compiled .om model, execute on NPU, compare with CPU golden.
# Usage: python3 verify_output.py --model=x.om --data-dir=./data --case=e01_basic_nchw

import argparse
import os
import sys
import numpy as np


def load_data(data_dir, case_name):
    """Load test inputs and golden from data directory."""
    x = np.load(os.path.join(data_dir, f"{case_name}_x.npy"))
    offsets = np.load(os.path.join(data_dir, f"{case_name}_offsets.npy"))
    weight = np.load(os.path.join(data_dir, f"{case_name}_weight.npy"))
    bias_path = os.path.join(data_dir, f"{case_name}_bias.npy")
    bias = np.load(bias_path) if os.path.exists(bias_path) else None
    golden = np.load(os.path.join(data_dir, f"{case_name}_golden.npy"))
    return x, offsets, weight, bias, golden


def compare(output, golden, atol):
    """Compare NPU output with CPU golden."""
    if output.shape != golden.shape:
        print(f"  Shape mismatch: got {output.shape}, want {golden.shape}")
        return False
    out_f = output.astype(np.float32)
    gold_f = golden.astype(np.float32)
    max_diff = float(np.max(np.abs(out_f - gold_f))) if out_f.size > 0 else 0.0
    if max_diff > atol:
        print(f"  Max diff {max_diff:.6f} > atol {atol}")
        return False
    print(f"  Max diff {max_diff:.6f} <= atol {atol}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .om file")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--device", default="0", type=int)
    parser.add_argument("--atol", default="0.001", type=float)
    args = parser.parse_args()

    x, offsets, weight, bias, golden = load_data(args.data_dir, args.case)

    try:
        import acl
    except ImportError:
        print("  SKIP: pyACL not available")
        sys.exit(2)

    device_id = args.device
    ret = acl.init()
    ret = acl.rt.set_device(device_id)
    context, ret = acl.rt.create_context()

    # Load model
    model_id, ret = acl.mdl.load_from_file(args.model)
    if ret != 0:
        print(f"  FAIL: load model ret={ret}")
        sys.exit(1)

    model_desc = acl.mdl.create_desc()
    acl.mdl.get_desc(model_desc, model_id)

    # Get input/output info
    input_num = acl.mdl.get_num_inputs(model_desc)
    output_num = acl.mdl.get_num_outputs(model_desc)

    # Prepare input dataset
    input_dataset = acl.mdl.create_dataset()
    tensors = [x, offsets, weight]
    if bias is not None:
        tensors.append(bias)

    input_names = ["x", "offsets", "weight", "bias"]
    for i in range(input_num):
        name_size = acl.mdl.get_input_size(model_desc, i)
        if i < len(tensors):
            data = tensors[i].tobytes()
        else:
            data = np.zeros(name_size, dtype=np.uint8).tobytes()
        data_buf = acl.util.bytes_to_ptr(
            acl.util.numpy_contiguous_to_bytes(np.frombuffer(data, dtype=np.uint8))
        )
        acl.mdl.add_dataset_buffer(input_dataset, data_buf, len(data))

    # Prepare output dataset
    output_dataset = acl.mdl.create_dataset()
    for i in range(output_num):
        out_size = acl.mdl.get_output_size(model_desc, i)
        out_buf = acl.util.bytes_to_ptr(
            acl.util.numpy_contiguous_to_bytes(np.zeros(out_size, dtype=np.uint8))
        )
        acl.mdl.add_dataset_buffer(output_dataset, out_buf, out_size)

    # Execute
    ret = acl.mdl.execute(model_id, input_dataset, output_dataset)
    if ret != 0:
        print(f"  FAIL: execute ret={ret}")
        sys.exit(1)

    # Get output
    for i in range(output_num):
        out_size = acl.mdl.get_output_size(model_desc, i)
        buf = acl.util.ptr_to_bytes(output_dataset.buffers[i], out_size)
        output = np.frombuffer(
            buf, dtype=np.float16 if golden.dtype != np.float32 else np.float32
        )
        output = output.reshape(golden.shape)
        if compare(output, golden, args.atol):
            print("  NUMERIC PASS")
            sys.exit(0)
        else:
            print("  NUMERIC FAIL")
            sys.exit(1)

    acl.mdl.unload(model_id)
    acl.rt.destroy_context(context)
    acl.rt.reset_device(device_id)
    acl.finalize()


if __name__ == "__main__":
    main()
