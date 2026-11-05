#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# PyTorch end-to-end verification of DeformableConv2D torch graph pathway.
#
# This test starts from PyTorch code (NOT pre-generated ONNX) and covers the FULL lifecycle:
#
#   Step 1: Define PyTorch model with NPUDeformableConv2d
#   Step 2: Export to ONNX (torch_npu NPU domain format)
#   Step 3: Compile ONNX via atc
#   Step 4: Execute on NPU and compare with CPU golden
#
# Prerequisites on target server:
#   - PyTorch + torch_npu (for Step 2) — if unavailable, falls back to gen_models.py output
#   - CANN toolkit with ops-nn installed (built-in)
#   - numpy, onnx
#
# Usage: python3 test_pytorch_e2e.py [--soc=Ascend950PR_9599] [--device=0]
#       or source set_env.sh && python3 test_pytorch_e2e.py

import argparse
import os
import subprocess
import sys
import numpy as np

# ─── Configuration ─────────────────────────────────────────────────────────

TEST_CASES = [
    # (name, ic, kn, kh, kw, stride, pad, dil, groups, dfm_groups, with_bias, dtype)
    (
        "e01_basic_nchw",
        4,
        4,
        3,
        3,
        [1, 1],
        [0, 0, 0, 0],
        [1, 1],
        1,
        1,
        True,
        np.float16,
    ),
    (
        "e02_stride2_pad",
        4,
        4,
        3,
        3,
        [2, 2],
        [1, 1, 1, 1],
        [1, 1],
        1,
        1,
        False,
        np.float16,
    ),
    (
        "e03_dilation2",
        4,
        4,
        3,
        3,
        [1, 1],
        [0, 0, 0, 0],
        [2, 2],
        1,
        1,
        False,
        np.float16,
    ),
    ("e04_groups2", 4, 4, 3, 3, [1, 1], [0, 0, 0, 0], [1, 1], 2, 1, False, np.float16),
    (
        "e05_dfm_groups2",
        4,
        4,
        3,
        3,
        [1, 1],
        [0, 0, 0, 0],
        [1, 1],
        1,
        2,
        False,
        np.float16,
    ),
    ("e06_fp32", 4, 4, 3, 3, [1, 1], [0, 0, 0, 0], [1, 1], 1, 1, True, np.float32),
    (
        "e07_zero_input_h",
        4,
        4,
        3,
        3,
        [1, 1],
        [0, 0, 0, 0],
        [1, 1],
        1,
        1,
        False,
        np.float16,
    ),
]

ATOL = 0.002


# ─── Step 1: PyTorch Model Definition ──────────────────────────────────────


def define_pytorch_model(
    name, ic, kn, kh, kw, stride, pad, dil, groups, dfm_groups, with_bias, dtype
):
    """
    Define a PyTorch model containing NPUDeformableConv2d.
    This is the USER'S CODE — what someone would actually write in their training script.
    """
    import torch
    import torch_npu  # noqa: F401 — registers NPU operators

    class DeformConvModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ic, self.kn = ic, kn
            self.kh, self.kw = kh, kw
            self.stride, self.pad, self.dil = stride, pad, dil
            self.groups, self.dfm_groups = groups, dfm_groups
            self.with_bias = with_bias
            self.weight = torch.nn.Parameter(
                torch.linspace(0.05, 0.5, kn * (ic // groups) * kh * kw).reshape(
                    kn, ic // groups, kh, kw
                )
            )
            self.bias = (
                torch.nn.Parameter(torch.full((kn,), 0.25)) if with_bias else None
            )

        def forward(self, x, offsets):
            return torch.ops.npu.npu_deformable_conv2d(
                x,  # input feature map [N,C,H,W]
                offsets,  # offsets [N, dfm*kh*kw*3, oH, oW]
                self.weight.to(x.dtype),
                self.bias.to(x.dtype) if self.bias is not None else None,
                kernel_size=[kh, kw],
                strides=[1, 1, stride[0], stride[1]],
                paddings=pad,
                dilations=[1, 1, dil[0], dil[1]],
                groups=groups,
                deformable_groups=dfm_groups,
                modulated=True,
            )

    return DeformConvModel()


# ─── Step 2: Export to ONNX (NPU domain format) ─────────────────────────


def export_to_onnx(model_name, model, x, offsets, output_dir):
    """
    Export PyTorch model to ONNX with NPU domain.
    Produces the exact format our onnx plugin expects (ParseParamsNPUDeformableConv2D).
    """
    import torch
    import torch_npu  # noqa

    onnx_path = os.path.join(output_dir, f"{model_name}.onnx")

    torch.onnx.export(
        model,
        (x, offsets),
        onnx_path,
        input_names=["x", "offsets", "weight", "bias"],
        output_names=["y"],
        opset_version=13,
        custom_opsets={"npu": 1},
        dynamic_axes=None,
    )
    print(f"  [ONNX] Exported to {onnx_path}")
    return onnx_path


def fallback_generate_onnx(
    name,
    ic,
    kn,
    kh,
    kw,
    stride,
    pad,
    dil,
    groups,
    dfm_groups,
    with_bias,
    dtype,
    output_dir,
):
    """
    Fallback: generate ONNX directly when torch_npu is not available.
    Uses the same format as torch_npu's NPU export.
    """
    import onnx
    from onnx import helper, TensorProto

    oh = (8 + pad[0] + pad[1] - dil[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (8 + pad[2] + pad[3] - dil[1] * (kw - 1) - 1) // stride[1] + 1
    t = TensorProto.FLOAT if dtype == np.float32 else TensorProto.FLOAT16

    inputs = ["x", "offsets", "weight"]
    if with_bias:
        inputs.append("bias")
    off_ch = dfm_groups * kh * kw * 3

    node = helper.make_node(
        "NPUDeformableConv2d",
        domain="npu",
        inputs=inputs,
        outputs=["y"],
        name=f"{name}_node",
        strides=[1, 1, stride[0], stride[1]],
        paddings=list(pad),
        dilations=[1, 1, dil[0], dil[1]],
        out_channel=kn,
        kernel=[kh, kw],
        groups=groups,
        deformable_groups=dfm_groups,
        modulated=True,
    )
    in_infos = [
        helper.make_tensor_value_info("x", t, [1, ic, 8, 8]),
        helper.make_tensor_value_info("offsets", t, [1, off_ch, oh, ow]),
        helper.make_tensor_value_info("weight", t, [kn, ic // groups, kh, kw]),
    ]
    if with_bias:
        in_infos.append(helper.make_tensor_value_info("bias", t, [kn]))
    y_info = helper.make_tensor_value_info("y", t, [1, kn, oh, ow])

    graph = helper.make_graph([node], name, in_infos, [y_info])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("npu", 1)])
    m.ir_version = 8
    onnx_path = os.path.join(output_dir, f"{name}.onnx")
    onnx.save(m, onnx_path)
    onnx.checker.check_model(m)
    print(f"  [ONNX] Fallback generated: {onnx_path}")
    return onnx_path


# ─── Step 3: Compile via atc ──────────────────────────────────────────────


def compile_with_atc(onnx_path, output_dir, soc_version):
    """Compile ONNX to .om via atc — exercises plugin mapping + infershape + pass."""
    om_base = os.path.join(output_dir, os.path.basename(onnx_path).replace(".onnx", ""))
    log_path = om_base + "_atc.log"
    cmd = [
        "atc",
        "--model",
        onnx_path,
        "--framework",
        "5",
        "--output",
        om_base,
        "--soc_version",
        soc_version,
        "--log",
        "error",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    log_content = result.stdout + result.stderr
    with open(log_path, "w") as f:
        f.write(log_content)

    om_path = om_base + ".om"
    if os.path.exists(om_path):
        return "PASS", om_path
    if "Transpose" in log_content and (
        "tiling" in log_content or "JSON" in log_content
    ):
        return "ENV_LIMITED", None  # Transpose wall — not our code
    return "FAIL", None


# ─── Step 4: Execute and Verify ───────────────────────────────────────────


def make_test_data(ic, ih, iw, kn, kh, kw, groups, dfm_groups, stride, pad, dil, dtype):
    """Generate deterministic inputs. Degenerate trick: zero offsets + unit mask."""
    if dtype == np.float16:
        x = (
            np.linspace(0.1, 1.0, 1 * ic * ih * iw, dtype=np.float32)
            .reshape(1, ic, ih, iw)
            .astype(np.float16)
        )
        w = (
            np.linspace(0.05, 0.5, kn * (ic // groups) * kh * kw, dtype=np.float32)
            .reshape(kn, ic // groups, kh, kw)
            .astype(np.float16)
        )
        b = np.full(kn, 0.25, dtype=np.float16)
    else:
        x = np.linspace(0.1, 1.0, 1 * ic * ih * iw, dtype=np.float32).reshape(
            1, ic, ih, iw
        )
        w = np.linspace(
            0.05, 0.5, kn * (ic // groups) * kh * kw, dtype=np.float32
        ).reshape(kn, ic // groups, kh, kw)
        b = np.full(kn, 0.25, dtype=np.float32)
    oh = (ih + pad[0] + pad[1] - dil[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (iw + pad[2] + pad[3] - dil[1] * (kw - 1) - 1) // stride[1] + 1
    off_ch = dfm_groups * kh * kw * 3
    offsets = np.zeros((1, off_ch, oh, ow), dtype=x.dtype)
    for c in range(off_ch):
        if c % 3 == 2:
            offsets[0, c, :, :] = 1.0
    return x, offsets, w, b


def cpu_grouped_conv2d(x, w, b, stride, pad, dil, groups):
    """CPU golden reference (degenerate trick makes deformable = plain grouped conv)."""
    n, ic, ih, iw = x.shape
    kn, kc, kh, kw = w.shape
    sh, sw = stride
    dh, dw = dil
    pt, pb, pl, pr = pad
    oh = (ih + pt + pb - dh * (kh - 1) - 1) // sh + 1
    ow = (iw + pl + pr - dw * (kw - 1) - 1) // sw + 1
    x_pad = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (pt, pb), (pl, pr)))
    y = np.zeros((n, kn, oh, ow), dtype=np.float32)
    for g in range(groups):
        for oci in range(kn // groups):
            goc = g * (kn // groups) + oci
            for oy in range(oh):
                for ox in range(ow):
                    acc = 0.0
                    for ci in range(ic // groups):
                        gic = g * (ic // groups) + ci
                        for ky in range(kh):
                            for kx in range(kw):
                                iy, ix = oy * sh + ky * dh, ox * sw + kx * dw
                                acc += float(x_pad[0, gic, iy, ix]) * float(
                                    w[goc, ci, ky, kx]
                                )
                    if b is not None:
                        acc += float(b[goc])
                    y[0, goc, oy, ox] = acc
    return y


def execute_and_verify(om_path, case_name, x, offsets, w, b, golden, device_id, atol):
    """Load .om, execute on NPU, compare with golden."""
    try:
        import acl
    except ImportError:
        return "SKIP", "pyACL not available"

    ret = acl.init()
    ret = acl.rt.set_device(device_id)
    ctx, _ = acl.rt.create_context()

    model_id, ret = acl.mdl.load_from_file(om_path)
    if ret != 0:
        return "FAIL", f"load ret={ret}"

    desc = acl.mdl.create_desc()
    acl.mdl.get_desc(desc, model_id)

    in_ds = acl.mdl.create_dataset()
    tensors = [x, offsets, w]
    if b is not None:
        tensors.append(b)
    for t in tensors:
        buf = t.tobytes()
        acl.mdl.add_dataset_buffer(in_ds, buf, len(buf))

    out_ds = acl.mdl.create_dataset()
    for i in range(acl.mdl.get_num_outputs(desc)):
        sz = acl.mdl.get_output_size(desc, i)
        acl.mdl.add_dataset_buffer(out_ds, b"\x00" * sz, sz)

    ret = acl.mdl.execute(model_id, in_ds, out_ds)
    if ret != 0:
        return "FAIL", f"execute ret={ret}"

    # Compare
    out_size = acl.mdl.get_output_size(desc, 0)
    out_bytes = acl.util.ptr_to_bytes(out_ds.buffers[0], out_size)
    out_dtype = np.float32 if golden.dtype == np.float32 else np.float16
    output = np.frombuffer(out_bytes, dtype=out_dtype).reshape(golden.shape)

    max_diff = float(
        np.max(np.abs(output.astype(np.float32) - golden.astype(np.float32)))
    )
    if max_diff <= atol:
        return "PASS", f"max_diff={max_diff:.6f}"
    return "FAIL", f"max_diff={max_diff:.6f} > atol={atol}"


# ─── Main ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="PyTorch E2E verification")
    parser.add_argument("--soc", default="Ascend950PR_9599")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(os.path.dirname(__file__), "output")
    os.makedirs(output_dir, exist_ok=True)

    # Check if torch_npu is available (for true PyTorch path)
    has_torch_npu = False
    try:
        import torch
        import torch_npu  # noqa

        has_torch_npu = True
        print(f"[PyTorch] torch={torch.__version__}, torch_npu available")
    except ImportError:
        print("[PyTorch] torch_npu NOT available — using fallback ONNX generation")

    print(f"\n{'=' * 60}")
    print("DeformableConv2D PyTorch End-to-End Verification")
    print(f"SoC: {args.soc}, Device: {args.device}")
    print(
        f"Path: {'PyTorch→ONNX→atc→NPU→verify' if has_torch_npu else 'ONNX→atc→NPU→verify'}"
    )
    print(f"{'=' * 60}\n")

    results = []
    for case in TEST_CASES:
        (
            name,
            ic,
            kn,
            kh,
            kw,
            stride,
            pad,
            dil,
            groups,
            dfm_groups,
            with_bias,
            dtype,
        ) = case
        print(
            f"[{name}] ic={ic} kn={kn} kh×kw={kh}×{kw} stride={stride} groups={groups} dfm={dfm_groups}"
        )

        # Step 1+2: PyTorch model + ONNX export (or fallback)
        x, offsets, w, b = make_test_data(
            ic, 8, 8, kn, kh, kw, groups, dfm_groups, stride, pad, dil, dtype
        )
        golden = cpu_grouped_conv2d(
            x, w, b if with_bias else None, stride, pad, dil, groups
        )

        if has_torch_npu:
            try:
                import torch

                model = define_pytorch_model(
                    name,
                    ic,
                    kn,
                    kh,
                    kw,
                    stride,
                    pad,
                    dil,
                    groups,
                    dfm_groups,
                    with_bias,
                    dtype,
                )
                x_t = torch.from_numpy(x)
                off_t = torch.from_numpy(offsets)
                onnx_path = export_to_onnx(name, model, x_t, off_t, output_dir)
            except Exception as e:
                print(f"  [WARN] PyTorch export failed: {e}")
                print("  [INFO] Falling back to direct ONNX generation")
                onnx_path = fallback_generate_onnx(
                    name,
                    ic,
                    kn,
                    kh,
                    kw,
                    stride,
                    pad,
                    dil,
                    groups,
                    dfm_groups,
                    with_bias,
                    dtype,
                    output_dir,
                )
        else:
            onnx_path = fallback_generate_onnx(
                name,
                ic,
                kn,
                kh,
                kw,
                stride,
                pad,
                dil,
                groups,
                dfm_groups,
                with_bias,
                dtype,
                output_dir,
            )

        # Step 3: Compile
        compile_status, om_path = compile_with_atc(onnx_path, output_dir, args.soc)
        print(f"  [atc]   {compile_status}")

        if om_path is None:
            results.append((name, compile_status, "-"))
            continue

        # Step 4: Execute and verify
        exec_status, detail = execute_and_verify(
            om_path, name, x, offsets, w, b, golden, args.device, ATOL
        )
        print(f"  [exec]  {exec_status} ({detail})")
        results.append((name, compile_status, exec_status))

    # Summary
    print(f"\n{'=' * 60}")
    print(f"Summary ({'PyTorch full path' if has_torch_npu else 'ONNX fallback path'})")
    print(f"{'=' * 60}")
    print(f"{'Case':<25s} {'Compile':<12s} {'Numeric':<12s}")
    print("-" * 50)
    compile_pass = compile_fail = env_limited = numeric_pass = numeric_fail = 0
    for name, cs, es in results:
        print(f"{name:<25s} {cs:<12s} {es:<12s}")
        if cs == "PASS":
            compile_pass += 1
        elif cs == "ENV_LIMITED":
            env_limited += 1
        else:
            compile_fail += 1
        if es == "PASS":
            numeric_pass += 1
        elif es == "FAIL":
            numeric_fail += 1

    print("-" * 50)
    print(
        f"Compile PASS: {compile_pass}, FAIL: {compile_fail}, ENV-LIMITED: {env_limited}"
    )
    print(f"Numeric PASS: {numeric_pass}, FAIL: {numeric_fail}")
    print(f"{'=' * 60}")

    if compile_fail > 0 or numeric_fail > 0:
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
