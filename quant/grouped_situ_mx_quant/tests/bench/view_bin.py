# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Human-readable viewer for the GroupedSituMxQuant bit-compare bench files.

Decodes the raw bitstream files of a case (input side) or a bench run (output
side) into float matrices:

  cases/<id>/x.bin        uint16 bitstream, bf16 or fp16  -> input matrix
  cases/<id>/tokens.bin   int64 expert token counts
  out_*/<id>/y.bin        uint8 e4m3fn bytes              -> output matrix
  out_*/<id>/mxscale.bin  uint8 e8m0 bytes                -> scale values (2^exp)

Usage:
  python3 view_bin.py cases/c01_bf16_e128_full_hp0                  # view input side
  python3 view_bin.py out_opsnn/c01_bf16_e128_full_hp0              # view output side (y + y_scale)
  python3 view_bin.py out_opsnn/c01_bf16_e128_full_hp0 --row 3      # only row 3 of each matrix
  python3 view_bin.py cases/c01_bf16_e128_full_hp0 --head 4         # first 4 rows only
  python3 view_bin.py cases/c01_bf16_e128_full_hp0 --cols 32        # print up to 32 cols per row
  python3 view_bin.py cases/c01_bf16_e128_full_hp0 --raw            # also show hex bit patterns
"""

import argparse
import os
import struct

SENTINEL = 0xA5


def load_meta(path):
    meta = {}
    if not os.path.exists(path):
        return meta
    with open(path) as f:
        for line in f:
            if "=" not in line:
                continue
            k, v = line.strip().split("=", 1)
            meta[k] = v
    return meta


def decode_bf16(bits):
    return struct.unpack("<f", struct.pack("<I", int(bits) << 16))[0]


def decode_fp16(bits):
    return struct.unpack("<e", struct.pack("<H", int(bits) & 0xFFFF))[0]


def decode_e4m3(b):
    sign = -1.0 if b & 0x80 else 1.0
    e = (b >> 3) & 0xF
    m = b & 0x7
    if e == 0:
        v = (m / 8.0) * 2.0**-6
    elif e == 0xF and m == 7:
        return float("nan")
    else:
        v = (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return sign * v


def decode_e8m0(b):
    return 0.0 if b == 0 else 2.0 ** (b - 127)


def read_u16(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 2
    return list(struct.unpack("<%dH" % n, data[: n * 2]))


def read_u8(path):
    with open(path, "rb") as f:
        return list(f.read())


def read_i64(path):
    with open(path, "rb") as f:
        data = f.read()
    n = len(data) // 8
    return list(struct.unpack("<%dq" % n, data[: n * 8]))


def fmt_val(v):
    if v != v:
        return "    nan"
    if v == float("inf"):
        return "   +inf"
    if v == float("-inf"):
        return "   -inf"
    return "%8.4f" % v


def print_matrix(
    title, vals, rows, cols, args, raw_vals=None, raw_bytes=None, valid_rows=None
):
    per_row = min(cols, args.cols)
    print("\n== %s  (%d x %d) ==" % (title, rows, cols))
    row_lo, row_hi = 0, rows
    if args.row is not None:
        row_lo, row_hi = args.row, args.row + 1
    elif args.head is not None:
        row_hi = min(rows, args.head)
    for r in range(row_lo, row_hi):
        if r >= rows:
            break
        chunk = vals[r * cols : (r + 1) * cols]
        line = " ".join(fmt_val(v) for v in chunk[:per_row])
        tail = "  ...(%d more)" % (cols - per_row) if cols > per_row else ""
        extra = ""
        if raw_vals is not None:
            rchunk = raw_vals[r * cols : (r + 1) * cols]
            extra = (
                "   raw["
                + " ".join("%04x" % v for v in rchunk[: min(per_row, 8)])
                + "]"
            )
        tag = ""
        if valid_rows is not None and r >= valid_rows:
            untouched = raw_bytes is not None and all(
                b == SENTINEL for b in raw_bytes[r * cols : (r + 1) * cols]
            )
            tag = "  [padding, 0xA5 untouched]" if untouched else "  [padding WRITTEN!]"
        print("r%-3d|%s%s%s%s" % (r, line, tail, extra, tag))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "dir", help="case dir (cases/<id>) or bench output dir (out_*/<id>)"
    )
    parser.add_argument(
        "--row", type=int, default=None, help="print only this row index"
    )
    parser.add_argument(
        "--head", type=int, default=None, help="print only the first N rows"
    )
    parser.add_argument(
        "--cols", type=int, default=16, help="max columns printed per row (default 16)"
    )
    parser.add_argument(
        "--raw", action="store_true", help="also show the raw hex bit patterns"
    )
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        parser.error("not a directory: %s" % args.dir)
    meta = load_meta(os.path.join(args.dir, "meta.txt"))
    if not meta:
        parser.error("no meta.txt in %s" % args.dir)

    have_input = os.path.exists(os.path.join(args.dir, "x.bin"))
    have_output = os.path.exists(os.path.join(args.dir, "y.bin"))

    print("[case] %s" % args.dir)
    for k in (
        "dtype",
        "dims",
        "tokens",
        "beta",
        "linear_beta",
        "hp",
        "validRows",
        "padTouched",
    ):
        if k in meta:
            print("  %-10s %s" % (k, meta[k]))

    if have_input:
        dims = [int(d) for d in meta["dims"].split(",")]
        rows = 1
        for d in dims[:-1]:
            rows *= d
        cols = dims[-1]
        bits = read_u16(os.path.join(args.dir, "x.bin"))
        if len(bits) < rows * cols:
            parser.error(
                "x.bin too small: %d halfwords, need %d" % (len(bits), rows * cols)
            )
        dec = decode_fp16 if meta["dtype"] == "float16" else decode_bf16
        vals = [dec(b) for b in bits[: rows * cols]]
        print_matrix(
            "x (%s)" % meta["dtype"],
            vals,
            rows,
            cols,
            args,
            raw_vals=bits if args.raw else None,
        )
        tokens = read_i64(os.path.join(args.dir, "tokens.bin"))
        print("\ntokens =", tokens)

    if have_output:
        # driver-written meta: validRows / epr / scaleColNum
        valid = int(meta.get("validRows", 0))
        epr = int(meta["epr"])
        scn = int(meta["scaleColNum"])
        total_rows = None
        if "dims" in meta:
            dims = [int(d) for d in meta["dims"].split(",")]
            total_rows = 1
            for d in dims[:-1]:
                total_rows *= d
        else:
            total_rows = valid

        y = read_u8(os.path.join(args.dir, "y.bin"))
        if len(y) >= total_rows * epr:
            vals = [
                decode_e4m3(b) if b != SENTINEL else None for b in y[: total_rows * epr]
            ]
            print(
                "\n== y (e4m3fn, %d x %d, validRows=%d; None=sentinel row) =="
                % (total_rows, epr, valid)
            )
            row_lo, row_hi = 0, total_rows
            if args.row is not None:
                row_lo, row_hi = args.row, args.row + 1
            elif args.head is not None:
                row_hi = min(total_rows, args.head)
            for r in range(row_lo, row_hi):
                chunk = vals[r * epr : (r + 1) * epr]
                line = " ".join(
                    ("    ---" if v is None else fmt_val(v))
                    for v in chunk[: min(epr, args.cols)]
                )
                tail = (
                    "  ...(%d more)" % (epr - min(epr, args.cols))
                    if epr > args.cols
                    else ""
                )
                tag = (
                    ""
                    if r < valid
                    else "  [padding, 0xA5 untouched]"
                    if all(b == SENTINEL for b in y[r * epr : (r + 1) * epr])
                    else "  [padding WRITTEN!]"
                )
                print("r%-3d|%s%s%s" % (r, line, tail, tag))

        mx = read_u8(os.path.join(args.dir, "mxscale.bin"))
        if len(mx) >= total_rows * scn:
            vals = [decode_e8m0(b) for b in mx[: total_rows * scn]]
            raw = mx[: total_rows * scn] if args.raw else None
            print_matrix(
                "y_scale (e8m0, per row %d bytes)" % scn,
                vals,
                total_rows,
                scn,
                args,
                raw_vals=raw,
                raw_bytes=mx[: total_rows * scn],
                valid_rows=valid,
            )

    if not have_input and not have_output:
        print("[warn] neither x.bin nor y.bin found in %s" % args.dir)


if __name__ == "__main__":
    main()
