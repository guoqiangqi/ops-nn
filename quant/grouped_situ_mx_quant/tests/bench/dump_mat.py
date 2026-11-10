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

"""gdb helper: dump a compressed-bitstream buffer as a float matrix.

Usage inside gdb (after `source dump_mat.py`):

    (gdb) dump_mat xHost 8 256 bf16          # input x, view as bf16 matrix 8x256
    (gdb) dump_mat xHost 8 256 fp16          # input x, fp16 flavor
    (gdb) dump_mat yHost 8 128 e4m3          # output y as e4m3fn floats
    (gdb) dump_mat mxHost 8 4 e8m0           # mxscale as e8m0 (2^exp) values
    (gdb) dump_mat yHost 8 128 e4m3 3        # only row 3

Works on any std::vector<uint8_t> or raw pointer expression; reads process
memory via gdb, decodes bf16/fp16/e4m3fn/e8m0 in pure python (no numpy).
Only HOST-side buffers are readable (device pointers are not CPU memory).
"""

import struct

import gdb

_ITEM = {"bf16": 2, "fp16": 2, "e4m3": 1, "e8m0": 1}


def _dec_bf16(h):
    return struct.unpack("<f", struct.pack("<I", h << 16))[0]


def _dec_fp16(h):
    return struct.unpack("<e", struct.pack("<H", h))[0]


def _dec_e4m3(b):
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


def _dec_e8m0(b):
    return 0.0 if b == 0 else 2.0 ** (b - 127)


def _fmt(v):
    if v != v:
        return " nan"
    if v == float("inf"):
        return " +inf"
    if v == float("-inf"):
        return " -inf"
    return "%9.4f" % v


class DumpMat(gdb.Command):
    """dump_mat <expr> <rows> <cols> <bf16|fp16|e4m3|e8m0> [row]"""

    def __init__(self):
        super(DumpMat, self).__init__("dump_mat", gdb.COMMAND_USER)

    def invoke(self, arg, from_tty):
        argv = gdb.string_to_argv(arg)
        if len(argv) < 4 or argv[3] not in _ITEM:
            print("usage: dump_mat <expr> <rows> <cols> <bf16|fp16|e4m3|e8m0> [row]")
            return
        expr, rows, cols, fmt = argv[0], int(argv[1]), int(argv[2]), argv[3]
        only_row = int(argv[4]) if len(argv) > 4 else None

        val = gdb.parse_and_eval(expr)
        # std::vector<uint8_t>: take _M_impl._M_start; raw pointers pass through
        try:
            start = val["_M_impl"]["_M_start"]
        except Exception:
            start = val
        addr = int(start)

        item = _ITEM[fmt]
        nbytes = rows * cols * item
        raw = bytes(gdb.selected_inferior().read_memory(addr, nbytes))

        dec = {
            "bf16": (_dec_bf16, "H"),
            "fp16": (_dec_fp16, "H"),
            "e4m3": (_dec_e4m3, "B"),
            "e8m0": (_dec_e8m0, "B"),
        }[fmt]
        vals = [dec[0](v) for v in struct.unpack("<%d%s" % (rows * cols, dec[1]), raw)]

        per_row = min(cols, 16)
        print("[%s] %dx%d %s @" % (expr, rows, cols, fmt), hex(addr))
        for r in range(rows):
            if only_row is not None and r != only_row:
                continue
            row = vals[r * cols : (r + 1) * cols]
            head = " ".join(_fmt(v) for v in row[:per_row])
            tail = " ..." if cols > per_row else ""
            print("r%-3d|%s%s" % (r, head, tail))


DumpMat()
