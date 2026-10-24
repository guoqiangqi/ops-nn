# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""Append deterministic white-box fixtures and CSV bindings to the existing ST.

Expected outputs use the existing enumerated mathematical oracle. No production
kernel expressions or device results are used to generate expected bytes.
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16
from nvfp4_golden import nvfp4_reference

ASSETS = Path(__file__).resolve().parent
ST = ASSETS.parent / "st/arch35"
PREFIX = "WB-"


def inputs(shape, dtype, recipe):
    rows, k = int(np.prod(shape[:-1])), shape[-1]
    dt = np.float16 if dtype == "F16" else bfloat16
    base = np.array(
        [
            6,
            -6,
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            -1.25,
            1.75,
            -1.75,
            2.5,
            -2.5,
            3.5,
            -3.5,
            5,
            -5,
        ],
        np.float32,
    )
    x = np.empty((rows, k), dtype=dt)
    for row in range(rows):
        for start in range(0, k, 16):
            n = min(16, k - start)
            exponent = (row + start // 16) % 8 - 3
            x[row, start : start + n] = np.roll(base, row % 16)[:n] * np.float32(
                2.0**exponent
            )
    bits = x.view(np.uint16)
    nan = (
        [0x7C01, 0xFE00, 0x7FFF, 0xFC01]
        if dtype == "F16"
        else [0x7F81, 0xFFC0, 0x7FFF, 0xFF81]
    )
    inf = 0x7C00 if dtype == "F16" else 0x7F80
    if recipe == "valid-tail-states":
        # The four rows share the same tail length, but exercise all-NaN,
        # NaN + signed zero, NaN + finite, and NaN + infinity reductions.
        start = (k - 1) // 16 * 16
        n = k - start
        for row in range(rows):
            bits[row, start:] = np.resize(np.array(nan, np.uint16), n)
        bits[1, -1] = 0x8000
        x[2, -1] = -6
        bits[3, -1] = inf | 0x8000
        if n >= 4:
            bits[1, -2] = 0
            bits[3, -2] = inf
    elif recipe == "cross-tile-states":
        for row in range(rows):
            for start in range(0, k, 16):
                n = min(16, k - start)
                state = (row + start // 16) % 6
                if state == 0:
                    bits[row, start : start + n] = np.resize(
                        np.array(nan, np.uint16), n
                    )
                elif state == 1:
                    bits[row, start : start + n] = np.resize(
                        np.array([nan[0], 0, 0x8000], np.uint16), n
                    )
                elif state == 2:
                    # Smallest source subnormal, +/-0, original NaN: scale
                    # underflows to zero at LB=0 and is rescued at LB=3.
                    bits[row, start : start + n] = np.resize(
                        np.array([1, 0x8001, 0, 0x8000, nan[1]], np.uint16), n
                    )
                elif state == 3:
                    bits[row, start] = inf
                    bits[row, start + 1] = inf | 0x8000
                    if n > 2:
                        bits[row, start + 2] = nan[2]
                elif state == 4:
                    bits[row, start] = 0x7BFF if dtype == "F16" else 0x7F7F
                    bits[row, start + 1] = 0xFBFF if dtype == "F16" else 0xFF7F
                else:
                    bits[row, start] = nan[3]
    return x.reshape(shape)


def generate(vector_cores):
    cases, blobs = [], {}
    dtype_modes = [
        (dt, mode) for dt in ("F16", "BF16") for mode in ("rint", "round", "floor")
    ]

    def add(name, shape, dtype, mode, recipe="row-block-signatures", low=0.0, **params):
        cid = PREFIX + name
        k = shape[-1]
        blocks = (k + 15) // 16
        p = {
            "axis": -1,
            "roundMode": mode,
            "dstType": 40,
            "blocksize": 16,
            "scaleAlg": 3,
            "dstTypeMax": 0.0,
            "maxLowBound": low,
        }
        p.update(params)
        case = {
            "id": cid,
            "level": "L1",
            "description": name,
            "shape": shape,
            "dtype": dtype,
            "params": p,
            "input_recipe": recipe,
            "formats": ["ND"] * 3,
            "null_tensor": None,
            "input_strides": None,
            "y_shape": shape,
            "scale_shape": [*shape[:-1], (blocks + 1) // 2, 2],
            "y_dtype": "FLOAT4_E2M1",
            "scale_dtype": "FLOAT8_E4M3FN",
            "status": 0,
            "checker": "C3",
            "tags": ["whitebox", "vector_boundary"] if k > 256 else ["whitebox"],
            "run": "ACLNN",
            "guard_bytes": 32,
            "guard_value": 165,
        }
        x = inputs(shape, dtype, recipe)
        outputs = nvfp4_reference(
            x, axis=p["axis"], blocksize=16, round_mode=mode, max_low_bound=low
        )

        def asset(label, array):
            path = f"whitebox/{cid}-{label}.bin"
            raw = array.tobytes()
            blobs[path] = raw
            return {
                "path": path,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

        case["input"] = asset("input", x)
        case["expected"] = {
            key: asset(key, data)
            for key, data in zip(("y", "scale", "exact_mask"), outputs)
        }
        rows = int(np.prod(shape[:-1]))
        dense = int(k % 32 == 0)
        tasks = (rows * blocks + 31) // 32 if dense else rows * ((blocks + 31) // 32)
        cores = min(tasks, vector_cores)
        case["whitebox"] = {
            "expected_tiling": {
                "rows": rows,
                "k": k,
                "blocks": blocks,
                "cores": cores,
                "tasks": tasks,
                "tasksPerCore": tasks // cores,
                "formerCores": tasks % cores,
                "ubBlocks": 3456,
                "dense": dense,
            },
            "tiling_key": 166,
            "vector_cores": vector_cores,
            "recipe": recipe,
            "seed": None,
        }
        if recipe == "valid-tail-states":
            # Independent closed-form checks for the deliberately special tail.
            scale = outputs[1].reshape(shape[0], -1)
            assert list(scale[:, -2]) == [0x7F, 0, 0x38, 0x7E]
            tail = outputs[0].reshape(shape[0], k // 2)[0, (k - 1) // 16 * 8 :]
            assert np.all(tail == 0x77)
        cases.append(case)

    # C-1/C/C+1 and 2C-1/2C/2C+1 include short last cores and
    # launched cores whose row loop has no work when ceil partitioning overshoots.
    for rows in (
        1,
        vector_cores - 1,
        vector_cores,
        vector_cores + 1,
        2 * vector_cores - 1,
        2 * vector_cores,
        2 * vector_cores + 1,
    ):
        for dtype in ("F16", "BF16"):
            add(f"CORE-R{rows}-{dtype}", [rows, 258], dtype, "floor")
    # GM scale parity and four-block UB alignment are independent. Include
    # 15/16/17/18/19/20/32/33 blocks and full/partial final data copies.
    for k in (240, 242, 256, 258, 272, 274, 304, 306, 512, 514):
        for dtype in ("F16", "BF16"):
            add(f"TILE-K{k}-{dtype}", [3, k], dtype, "round")
    for n in range(2, 17, 2):
        for dtype, mode in dtype_modes:
            add(
                f"TAIL-N{n}-{dtype}-{mode}",
                [4, 256 + n],
                dtype,
                mode,
                "valid-tail-states",
            )
    for dtype, mode in dtype_modes:
        for low in (0.0, 3.0):
            add(
                f"STATES-{dtype}-{mode}-LB{int(low)}",
                [vector_cores + 1, 286],
                dtype,
                mode,
                "cross-tile-states",
                low=low,
                axis=1,
            )
    return cases, blobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vector-cores",
        type=int,
        default=56,
        help="Qualified Ascend950PR_957b vector core count; asserted at runtime",
    )
    args = parser.parse_args()
    if args.vector_cores < 2:
        parser.error("This boundary suite requires at least two vector cores")
    cases, blobs = generate(args.vector_cores)
    archive = ASSETS / "nvfp4_whitebox_fixtures.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, raw in sorted(blobs.items()):
            info = zipfile.ZipInfo(name, date_time=(2026, 10, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, raw)
    manifest = {
        "schema": "nvfp4-st-v1",
        "purpose": "v5 source-based white-box boundaries",
        "requirements": "workflow4/需求分析.md v5",
        "fixture_archive": archive.name,
        "vector_cores": args.vector_cores,
        "counts": {"whitebox": len(cases)},
        "cases": cases,
    }
    (ST / "nvfp4_whitebox_cases.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    path = ST / "ttk_kernel_dynamic_mx_quant_st.csv"
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        old = [row for row in reader if not row["testcase_name"].startswith(PREFIX)]
    template = next(r for r in old if r["testcase_name"] == "L0-F16-rint")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    # Keep all existing bytes and rows intact, append only this suite's bindings.
    for c in cases:
        row = dict(template)
        shape = repr((tuple(c["shape"]),))
        out = repr((tuple(c["y_shape"]), tuple(c["scale_shape"])))
        attrs = {
            "axis": c["params"]["axis"],
            "round_mode": c["params"]["roundMode"],
            "dst_type": 40,
            "blocksize": 16,
            "scale_alg": 3,
            "dst_type_max": 0.0,
            "max_low_bound": c["params"]["maxLowBound"],
        }
        row.update(
            testcase_name=c["id"],
            input_dtypes=repr(("float16" if c["dtype"] == "F16" else "bfloat16",)),
            input_ori_shapes=shape,
            input_shapes=shape,
            output_ori_shapes=out,
            output_shapes=out,
            output_dtypes=repr(("float4_e2m1", "float8_e4m3fn")),
            attributes=repr(attrs),
        )
        writer.writerow(row)
    original = b"".join(
        line
        for line in path.read_bytes().splitlines(keepends=True)
        if not line.startswith(PREFIX.encode())
    )
    path.write_bytes(original + stream.getvalue().encode())
    print(
        json.dumps(
            {
                "whitebox_cases": len(cases),
                "fixture_files": len(blobs),
                "archive": str(archive),
            }
        )
    )


if __name__ == "__main__":
    main()
