#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Admission control for the float64 reference legs, against the memory that is actually free.

`legs_common.GOLDEN_BYTES_LIMIT` is 16 GiB of *inputs* at float64, measured on the assumption that
this process owns the machine. Both halves of that are wrong on a shared box:

  * it counts inputs only. The CPU LSTM hoists the input projection out of the time loop
    (`params.linear_ih(inputs)` in ATen's FullLayer), so a leg allocates a `[T, B, 4H]` buffer that
    the input budget never sees. At B=16384, H=8192 that single buffer is 16384*32768*8 = 4.29 GB,
    while the row's declared inputs look small;
  * it is a constant. Three tenants each admitting a row that "fits in 16 GiB" is 48 GiB plus
    whatever else is resident, and a 131 GB box then cannot fork -- which is what an unreachable
    sshd with a live kernel looks like.

So admission here asks two questions per row, immediately before the row runs: what is this row's
peak, and how much memory is free *right now*. A row is admitted only if its peak fits inside a
fraction of MemAvailable, leaving the rest for whoever else is on the machine.

Rows that do not fit are deferred, not discarded -- memory frees up -- and a row that still does not
fit at the end of the pass is recorded by name with its estimate, never silently dropped.

Nothing here imports torch, so the estimator can be tested anywhere.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import math
import os

# Bytes per element, by declared dtype name.
WIDTH = {"float64": 8, "float32": 4, "float16": 2, "bfloat16": 2, "int32": 4, "int64": 8}

# A leg keeps roughly this many [B, 4H] buffers live at once beyond the hoisted projection: the
# gate activations, the cell update, and the temporaries ATen builds between them. Measured
# generously on purpose -- underestimating costs the machine, overestimating costs a deferral.
GATE_BUFFERS = 4

# Allocator overhead, fragmentation, and the numpy copies cross_check makes per slot.
SAFETY = 1.5

# Above this, a row is serialised across processes: two shards that each check MemAvailable and
# then both allocate 20 GB have both passed their check and still sunk the box.
BIG_ROW_BYTES = 4 << 30

DEFAULT_FRACTION = 1.0 / 3.0


def mem_available_bytes() -> int:
    """MemAvailable, not MemFree: the kernel's own estimate of what is obtainable without swapping."""
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable")


def leg_bytes(T, B, I, H, L, width):
    """Peak resident bytes for one `torch._VF.lstm` leg at `width` bytes per element.

    Per layer: the hoisted [T, B, 4H] input projection, a few [B, 4H] gate buffers, the layer's
    weights, and the layer's output. Layers after the first read H, not I.
    """
    total = 0
    for layer in range(max(1, L)):
        w_in = I if layer == 0 else H
        projection = T * B * 4 * H * width
        gates = GATE_BUFFERS * B * 4 * H * width
        weights = (4 * H * (w_in + H) + 8 * H) * width
        output = (T * B * H + 2 * B * H) * width
        # Layers run one after another, so the peak is the worst layer, not their sum -- except the
        # outputs, which the next layer consumes and so must coexist with it.
        total = max(total, projection + gates + weights) + output
    return total


def peak_estimate(T, B, I, H, L, row_dtype, n_legs_f64=2, n_legs_f32=1):
    """Bytes this row needs at its peak, with a breakdown for the skip record.

    floor_scan holds, simultaneously: the float64 inputs, one or two float64 reference legs, a
    float32 third leg, and the narrowed copies of the outputs it judges.
    """
    w_row = WIDTH.get(row_dtype, 4)
    inputs_f64 = (T * B * I + 2 * L * B * H
                  + sum(4 * H * (I if l == 0 else H) + 8 * H for l in range(max(1, L)))) * 8
    # Reference legs do not run at the same moment, so the transient peak is one leg's, but their
    # OUTPUTS are all retained for scoring.
    transient = max(leg_bytes(T, B, I, H, L, 8), leg_bytes(T, B, I, H, L, 4))
    out_elems = T * B * H + 2 * B * H
    retained = out_elems * (8 * n_legs_f64 + 4 * n_legs_f32 + 2 * w_row)
    # cross_check promotes each slot to float64 numpy, one slot at a time, for three legs.
    judging = 3 * (T * B * H) * 8
    raw = inputs_f64 + transient + retained + judging
    return {
        "bytes": int(raw * SAFETY),
        "raw_bytes": int(raw),
        "inputs_f64": int(inputs_f64),
        "transient_leg": int(transient),
        "retained_outputs": int(retained),
        "judging": int(judging),
        "safety": SAFETY,
    }


def shape_of(T, B, I, H, L):
    return {"T": T, "B": B, "I": I, "H": H, "L": L}


def admit(est_bytes: int, fraction: float = DEFAULT_FRACTION):
    """(ok, avail, budget). The budget is a fraction of what is free, so other tenants keep room."""
    avail = mem_available_bytes()
    budget = int(avail * fraction)
    return est_bytes <= budget, avail, budget


@contextlib.contextmanager
def big_row_lock(est_bytes: int, path: str):
    """Serialise the rows large enough that two of them together are the whole machine.

    MemAvailable is a reading, not a reservation: N processes can each read 60 GB free and each
    decide their 20 GB row fits. Anything over BIG_ROW_BYTES therefore takes an exclusive file lock
    so that only one such row is resident across all shards at a time.
    """
    if est_bytes < BIG_ROW_BYTES:
        yield False
        return
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield True
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError as e:                                  # the lock is advisory; never fatal
            if e.errno != errno.EBADF:
                raise
        os.close(fd)


def human(n):
    if n is None:
        return "?"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return f"{n:.1f}{unit}" if unit != "B" else f"{int(n)}B"
        n /= 1024.0
    return f"{n:.1f}TiB"
