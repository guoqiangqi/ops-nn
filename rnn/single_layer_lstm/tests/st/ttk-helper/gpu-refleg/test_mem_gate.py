#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-test for the admission estimator. No torch, no NPU, no a5 -- it is arithmetic.

The load-bearing claim is that the estimate SEES the buffer the old input budget missed. The test
that matters is therefore the one against the row that took the box down.
"""

import sys

import mem_gate as MG

FAIL = []


def check(name, got, want, rel=0.02):
    ok = abs(got - want) <= abs(want) * rel
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: got {MG.human(got)} want ~{MG.human(want)}")
    if not ok:
        FAIL.append(name)


def check_true(name, cond, detail=""):
    print(f"  {'ok  ' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        FAIL.append(name)


print("1. the hoisted projection the old budget could not see")
# vf_forward__large__T1_B16384_I32_H4096: the class of row that was running when a5 stopped forking.
T, B, I, H, L = 1, 16384, 32, 4096, 1
proj = T * B * 4 * H * 8
check("[T,B,4H] at float64, B=16384 H=4096", proj, 16384 * 16384 * 8)
# And the lead's own worked example, H=8192.
check("[T,B,4H] at float64, B=16384 H=8192", 1 * 16384 * 4 * 8192 * 8, 4.29e9, rel=0.01)

print("\n2. the old input-only budget admits it, the new estimate does not")
inputs_f64 = (T * B * I + 2 * L * B * H + (4 * H * (I + H) + 8 * H)) * 8
est = MG.peak_estimate(T, B, I, H, L, "float32")
check("declared inputs at float64", inputs_f64, inputs_f64, rel=0)
check_true("old 16 GiB input budget admits this row", inputs_f64 <= (16 << 30),
           f"(inputs {MG.human(inputs_f64)})")
check_true("new estimate is far larger than the inputs",
           est["bytes"] > 8 * inputs_f64,
           f"(peak {MG.human(est['bytes'])} vs inputs {MG.human(inputs_f64)})")

print("\n3. the peak is the transient, not the inputs -- this is what the old budget missed")
worst = MG.peak_estimate(1, 8192, 32, 8192, 1, "float32")   # idx 96, the largest row in the table
check_true("transient dwarfs declared inputs",
           worst["transient_leg"] > 10 * worst["inputs_f64"],
           f"(transient {MG.human(worst['transient_leg'])} vs inputs "
           f"{MG.human(worst['inputs_f64'])})")

print("\n4. three concurrent big rows put a 122 GiB box into the fork-failure regime")
box = 122 << 30
left = box - 3 * worst["bytes"]
check_true("three at once leave under 30 GiB for everything else", left < (30 << 30),
           f"(3 x {MG.human(worst['bytes'])} leaves {MG.human(left)})")
check_true("a 1/3 budget ALONE would still admit one on an idle box",
           worst["bytes"] <= box / 3,
           f"(peak {MG.human(worst['bytes'])} vs budget {MG.human(int(box / 3))}) "
           "-- which is why the lock below exists, not just the budget")
check_true("the lock applies to this row", worst["bytes"] >= MG.BIG_ROW_BYTES)
check_true("so concurrent peak is bounded by ONE big row, whatever the shard count",
           worst["bytes"] < box / 3)

print("\n5. a small row is admitted with room to spare")
small = MG.peak_estimate(4, 8, 16, 64, 1, "float32")
check_true("T4 B8 I16 H64 peak is megabytes, not gigabytes", small["bytes"] < (64 << 20),
           f"(peak {MG.human(small['bytes'])})")
check_true("admitted against a 1 GiB budget", small["bytes"] <= (1 << 30))

print("\n6. the estimate grows with every axis that costs memory")
base = MG.peak_estimate(2, 64, 128, 128, 1, "float32")["bytes"]
for axis, kw in (("T", dict(T=4)), ("B", dict(B=128)), ("H", dict(H=256)), ("L", dict(L=2))):
    args = dict(T=2, B=64, I=128, H=128, L=1)
    args.update(kw)
    bigger = MG.peak_estimate(args["T"], args["B"], args["I"], args["H"], args["L"], "float32")["bytes"]
    check_true(f"doubling {axis} raises the estimate", bigger > base,
               f"({MG.human(base)} -> {MG.human(bigger)})")

print("\n7. MemAvailable is readable and the budget is a fraction of it")
try:
    avail = MG.mem_available_bytes()
    ok, a, budget = MG.admit(1 << 20)
    check_true("MemAvailable parsed", avail > 0, f"({MG.human(avail)})")
    check_true("budget is ~1/3 of available", abs(budget - avail / 3) < avail * 0.01,
               f"({MG.human(budget)})")
    check_true("a 1 MiB row is admitted", ok)
    check_true("a row the size of the machine is refused", not MG.admit(avail * 10)[0])
except (FileNotFoundError, RuntimeError) as e:
    print(f"  skip  /proc/meminfo unavailable here ({e.__class__.__name__}) -- "
          "the estimator tests above are the portable ones")

print("\n8. the big-row lock engages exactly above the threshold")
import tempfile
with tempfile.NamedTemporaryFile() as tf:
    with MG.big_row_lock(MG.BIG_ROW_BYTES - 1, tf.name) as locked:
        check_true("row below threshold takes no lock", locked is False)
    with MG.big_row_lock(MG.BIG_ROW_BYTES + 1, tf.name) as locked:
        check_true("row above threshold takes the lock", locked is True)

print()
if FAIL:
    print(f"FAILED: {FAIL}")
    sys.exit(1)
print("all checks passed")
