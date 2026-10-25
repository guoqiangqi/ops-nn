# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
"""CPU model of the per-group GM ring; NOT an AscendC/NPU precision test.

Checks binary event generations, GM/UB/L0C ownership, ordered reduction,
shared MTE2 input/result traffic, tile tails and workspace address bounds.
"""

import itertools
import random
import unittest
from collections import defaultdict, deque


SLOTS, SLOT_M, SLOT_N = 4, 128, 256
SLOT_ELEMENTS = SLOT_M * SLOT_N


class Pipeline:
    def __init__(self):
        self.queues = defaultdict(deque)

    def emit(self, pipe, *op):
        self.queues[pipe].append(op)

    def signal(self, src, dst, event_id):
        self.emit(src, "set", (src, dst, event_id))

    def wait(self, src, dst, event_id):
        self.emit(dst, "wait", (src, dst, event_id))

    def run(self, seed):
        queues = {p: deque(q) for p, q in self.queues.items()}
        events, memory = set(), {}
        rng = random.Random(seed)
        while any(queues.values()):
            ready = [p for p, q in queues.items()
                     if q and (q[0][0] != "wait" or q[0][1] in events)]
            assert ready, ("deadlock", {p: q[0] for p, q in queues.items() if q})
            pipe = rng.choice(ready)
            op, key, *args = queues[pipe].popleft()
            if op == "set":
                assert key not in events, ("duplicate event", key)
                events.add(key)
            elif op == "wait":
                events.remove(key)
            elif op == "write":
                memory[key] = args[0]
            elif op == "read":
                assert memory.get(key) == args[0], ("overwrite/read-before-ready", key, args, memory.get(key))
        assert not events, ("undrained events", events)


def make_pipeline(groups, tile_ms, l0c_count=2, scale_window=1, async_store=True):
    p = Pipeline()
    for slot in range(SLOTS):
        p.signal("MTE2", "FIX", 2 + slot)
    for slot in range(2):
        p.signal("V", "MTE2", slot)
        p.signal("FIX", "M", slot)
        p.signal("FIX", "MTE2", slot)  # Scale uses 0/1, GM ready uses 2..5.
        p.signal("MTE1", "MTE2", slot)
    sequence, scale_phase, output_pending = 0, 0, False

    for tile, m in enumerate(tile_ms):
        slices = 2 if m > 64 else 1

        def produce(g):
            seq = sequence + g
            c, slot, ab = seq % l0c_count, seq % SLOTS, seq % 2
            scale_slot = (scale_phase + g // scale_window) % 2
            first = g % scale_window == 0
            last = g + 1 == groups or (g + 1) % scale_window == 0
            if first:
                p.wait("FIX", "MTE2", scale_slot)
                for row in range(g, min(g + scale_window, groups)):
                    p.emit("MTE2", "write", ("scale", scale_slot, row), (tile, row))
                p.signal("MTE2", "FIX", scale_slot)
            p.wait("MTE1", "MTE2", ab)
            p.emit("MTE2", "write", ("ab", ab), (tile, g))
            p.signal("MTE2", "MTE1", ab)
            p.wait("MTE2", "MTE1", ab)
            p.emit("MTE1", "read", ("ab", ab), (tile, g))
            p.signal("MTE1", "MTE2", ab)
            p.signal("MTE1", "M", ab)
            p.wait("MTE1", "M", ab)
            p.wait("FIX", "M", c)
            p.emit("M", "write", ("c", c), (tile, g))
            p.signal("M", "FIX", c)
            p.wait("M", "FIX", c)
            if first:
                p.wait("MTE2", "FIX", scale_slot)
            p.wait("MTE2", "FIX", 2 + slot)
            p.emit("FIX", "read", ("c", c), (tile, g))
            p.emit("FIX", "read", ("scale", scale_slot, g), (tile, g))
            p.emit("FIX", "write", ("gm", slot), (tile, g))
            p.signal("FIX", "MTE2", 2 + slot)
            p.signal("FIX", "M", c)
            if last:
                p.signal("FIX", "MTE2", scale_slot)

        def copy(g, s):
            slot = (sequence + g) % SLOTS
            ub = s if slices == 2 else g % 2
            if s == 0:
                p.wait("FIX", "MTE2", 2 + slot)
            p.wait("V", "MTE2", ub)
            p.emit("MTE2", "read", ("gm", slot), (tile, g))
            p.emit("MTE2", "write", ("ub", ub), (tile, g, s))
            if s + 1 == slices:
                p.signal("MTE2", "FIX", 2 + slot)
            p.signal("MTE2", "V", ub)

        def consume(g, s):
            ub = s if slices == 2 else g % 2
            p.wait("MTE2", "V", ub)
            p.emit("V", "read", ("ub", ub), (tile, g, s))
            if g:
                p.emit("V", "read", ("acc", s), (tile, g - 1))
            p.emit("V", "write", ("acc", s), (tile, g))
            p.signal("V", "MTE2", ub)

        produce(0)
        if groups > 1:
            produce(1)
        for s in range(slices):
            copy(0, s)
        for g in range(groups):
            if g + 2 < groups:
                produce(g + 2)
            for s in range(slices):
                consume(g, s)
                if g + 1 < groups:
                    copy(g + 1, s)
        for s in range(slices):
            if output_pending:
                p.wait("MTE3", "V", 0)
            p.emit("V", "read", ("acc", s), (tile, groups - 1))
            output_key = ("output", 0) if async_store else ("ub", 0)
            p.emit("V", "write", output_key, ("output", tile, s))
            p.signal("V", "MTE3", 0)
            p.wait("V", "MTE3", 0)
            p.emit("MTE3", "read", output_key, ("output", tile, s))
            p.signal("MTE3", "V", 0)
            output_pending = True
            if not async_store:
                p.wait("MTE3", "V", 0)
                p.signal("MTE3", "MTE2", 0)
                p.wait("MTE3", "MTE2", 0)
                p.signal("MTE2", "V", 2)  # Acknowledge binary fence consumption.
                p.wait("MTE2", "V", 2)
                output_pending = False
        sequence += groups
        scale_phase += (groups + scale_window - 1) // scale_window

    for slot in range(SLOTS):
        p.wait("MTE2", "FIX", 2 + slot)
    if output_pending:
        p.wait("MTE3", "V", 0)
    for slot in range(2):
        p.wait("V", "MTE2", slot)
        p.wait("FIX", "M", slot)
        p.wait("FIX", "MTE2", slot)
        p.wait("MTE1", "MTE2", slot)
    return p


class GmRingTest(unittest.TestCase):
    def test_random_pipeline_interleavings(self):
        for groups, l0c, window, async_store in itertools.product(
                (1, 2, 3, 4, 5, 8, 16), (1, 2), (1, 2, 4, 16), (False, True)):
            with self.subTest(groups=groups, l0c=l0c, window=window, async_store=async_store):
                model = make_pipeline(groups, (128, 65, 1, 127, 64, 128), l0c, window, async_store)
                for seed in range(12):
                    model.run(seed)

    def test_unused_core_drains_initial_tokens(self):
        for seed in range(20):
            make_pipeline(8, ()).run(seed)

    def test_all_m_n_tail_addresses(self):
        for m, n in itertools.product(range(1, 129), range(1, 257)):
            first = (m + 1) // 2 if m > 64 else m
            slices = [(0, first)] + ([(first, m - first)] if m > 64 else [])
            ub_stride = (n + 15) // 16 * 16
            covered = []
            for start, count in slices:
                self.assertLessEqual(count, 64)
                self.assertLessEqual(count * ub_stride, 64 * SLOT_N)
                self.assertLess((start + count - 1) * SLOT_N + n - 1, SLOT_ELEMENTS)
                self.assertLessEqual((start + count) * ub_stride, SLOT_ELEMENTS)
                covered.extend(range(start, start + count))
            self.assertEqual(covered, list(range(m)))

    def test_workspace_and_selection(self):
        for enabled, only_vector, m, cores in itertools.product(
                (False, True), (False, True), (1, 35, 127, 128, 129, 256, 257, 4096), (1, 8, 16)):
            selected = enabled and not only_vector and m > 128
            extra = cores * SLOTS * SLOT_ELEMENTS * 2 if selected else 0
            self.assertEqual(extra, cores * 256 * 1024 if selected else 0)
            if selected:
                ranges = [(core * SLOTS * SLOT_ELEMENTS + slot * SLOT_ELEMENTS,
                           core * SLOTS * SLOT_ELEMENTS + (slot + 1) * SLOT_ELEMENTS)
                          for core in range(cores) for slot in range(SLOTS)]
                self.assertEqual(ranges[-1][1] * 2, extra)
                self.assertTrue(all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])))


if __name__ == "__main__":
    unittest.main()
