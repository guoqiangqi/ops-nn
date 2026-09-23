# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run each immutable generated case through GE Session and verify its raw output."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
from golden import compare, unpack_int4, from_nz, pack_int4
from cases import generate


def prepare(manifest_path):
    root = manifest_path.parent.resolve()
    m = json.loads(manifest_path.read_text())
    for d in m["inputs"].values():
        if (
            d
            and hashlib.sha256((root / d["file"]).read_bytes()).hexdigest()
            != d["sha256"]
        ):
            raise ValueError("input/golden hash changed")
    # Standard TransData-producer mode consumes actual ND bytes, never relabels NZ.
    weight = m["inputs"]["weight"]
    if weight.get("format") == "FRACTAL_NZ":
        packed = np.fromfile(root / weight["file"], np.uint8)
        logical = from_nz(unpack_int4(packed, weight["storage_shape"]), weight["shape"])
        pack_int4(logical).tofile(root / (weight["file"] + ".nd"))
    names = [
        n
        for n in (
            "x",
            "weight",
            "antiquant_scale",
            "antiquant_offset",
            "quant_scale",
            "quant_offset",
            "bias",
        )
        if m["inputs"][n]
    ]
    lines = [
        f"{int(m['transpose_x'])} {int(m['transpose_weight'])} {m['group_size']} -1 {m['fused_op_type'] or 'none'} {len(names)}"
    ]

    def shape(a):
        return str(len(a)) + " " + " ".join(map(str, a))

    for name in names:
        d = m["inputs"][name]
        lines += [
            f"{name} {d['dtype']} {d.get('format', 'ND')} {root / d['file']}",
            shape(d["shape"]),
            shape(d.get("storage_shape", d["shape"])),
        ]
    lines += [m["output"], shape(m["output_shape"])]
    dest = root / "ge_inputs.txt"
    dest.write_text("\n".join(lines) + "\n")
    return m, dest


def check_output(m, root, output):
    dtype = np.dtype(m["output"])
    expected = np.fromfile(root / "y.bin", dtype).reshape(m["output_shape"])
    if not output.exists() or output.stat().st_size != expected.nbytes:
        return {"pass": False, "reason": "missing output or byte count mismatch"}
    return compare(
        np.fromfile(output, dtype).reshape(expected.shape), expected, **m["comparison"]
    )


def dynamic_run(path, runner, device, prepare_only):
    original = json.loads(path.read_text())
    case = {
        key: original[key]
        for key in (
            "name",
            "m",
            "k",
            "n",
            "group_size",
            "transpose_x",
            "transpose_weight",
            "weight_format",
            "bx",
            "bw",
            "output",
            "offset",
            "bias",
            "fused_op_type",
        )
    }
    for optional in (
        "scalar_quant",
        "quant_multiplier",
        "quant_embedded_offset",
        "quant_pattern",
        "dynamic_m_only",
    ):
        if optional in original:
            case[optional] = original[optional]
    alternate = dict(
        case,
        name=case["name"] + "_shape_b",
        m=2 if case["m"] == 1 else max(1, case["m"] - 1),
        k=case["k"] + 17,
        n=case["n"] + 3,
    )
    if alternate.get("dynamic_m_only"):
        alternate["k"] = case["k"]
        alternate["n"] = case["n"]
    if alternate.get("quant_pattern"):
        alternate["quant_pattern"] = (
            False  # fixed 1x2x8 boundary pattern belongs to A only
        )
    dynamic_root = path.parent / "dynamic_reuse"
    generate(alternate, dynamic_root)
    second = dynamic_root / alternate["name"] / "manifest.json"
    sequence = [path, second, path]
    prepared = [prepare(item) for item in sequence]
    outputs = [dynamic_root / f"actual_{i}.bin" for i in range(3)]
    command = [str(runner.resolve()), "--dynamic", device]
    for (_, meta), out in zip(prepared, outputs):
        out.unlink(missing_ok=True)
        command += [str(meta), str(out.resolve())]
    plan = {
        "case": case["name"],
        "command": command,
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "manifest_sha256": [
            hashlib.sha256(item.read_bytes()).hexdigest() for item in sequence
        ],
        "reuse": "one AddGraph, RunGraph A/B/A, one RemoveGraph",
        "concrete_shapes": [
            {
                "x": m["inputs"]["x"]["shape"],
                "weight": m["inputs"]["weight"]["shape"],
                "output": m["output_shape"],
            }
            for m, _ in prepared
        ],
    }
    (dynamic_root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if prepare_only:
        return plan
    process = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    (dynamic_root / "ge_run.log").write_text(process.stdout)
    plan.update(returncode=process.returncode, pass_=False, outputs=[])
    if process.returncode == 0:
        for (m, meta), output in zip(prepared, outputs):
            plan["outputs"].append(check_output(m, meta.parent, output))
        plan["pass_"] = all(result["pass"] for result in plan["outputs"])
    (dynamic_root / "result.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument("--runner", type=Path, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--case", action="append")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument(
        "--dynamic",
        action="store_true",
        help="reuse one unknown-dimension graph for A/B/A concrete shapes",
    )
    args = ap.parse_args()
    results = []
    for path in sorted(args.cases.glob("*/manifest.json")):
        if args.case and path.parent.name not in args.case:
            continue
        if args.dynamic:
            row = dynamic_run(path, args.runner, args.device, args.prepare_only)
            results.append(row)
            print(json.dumps(row), flush=True)
            continue
        m, metadata = prepare(path)
        if args.prepare_only:
            continue
        output = path.parent / "actual.bin"
        output.unlink(missing_ok=True)
        command = [
            str(args.runner.resolve()),
            str(metadata),
            str(output.resolve()),
            args.device,
        ]
        p = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        (path.parent / "ge_run.log").write_text(p.stdout)
        row = dict(
            case=m["name"],
            command=command,
            returncode=p.returncode,
            pass_=False,
            runner_sha256=hashlib.sha256(args.runner.read_bytes()).hexdigest(),
            manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        if p.returncode == 0:
            dtype = np.dtype(m["output"])
            expected = np.fromfile(path.parent / "y.bin", dtype).reshape(
                m["output_shape"]
            )
            if output.stat().st_size == expected.nbytes:
                actual = np.fromfile(output, dtype).reshape(expected.shape)
                row.update(compare(actual, expected, **m["comparison"]))
                row["pass_"] = row["pass"]
            else:
                row["reason"] = "output byte count mismatch"
        results.append(row)
        print(json.dumps(row), flush=True)
    if not args.prepare_only:
        (
            args.cases
            / ("ge_dynamic_results.json" if args.dynamic else "ge_results.json")
        ).write_text(json.dumps(results, indent=2) + "\n")
        raise SystemExit(0 if results and all(r["pass_"] for r in results) else 1)
