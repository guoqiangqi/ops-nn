# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU ownership/capacity model for the no-bias complete-M UB path.

This is not a compiled AscendC or device test. It checks the one-slot binary
credit protocol under randomized FIX/V interleavings and mirrors the host UB
formula used to select an M tile.
"""

import random
import unittest
from collections import defaultdict, deque


class Pipeline:
    def __init__(self):
        self.queues = defaultdict(deque)

    def emit(self, pipe, *op):
        self.queues[pipe].append(op)

    def run(self, seed):
        queues = {pipe: deque(ops) for pipe, ops in self.queues.items()}
        events, memory = set(), {}
        rng = random.Random(seed)
        while any(queues.values()):
            runnable = [pipe for pipe, ops in queues.items()
                        if ops and (ops[0][0] != "wait" or ops[0][1] in events)]
            assert runnable, "event deadlock"
            pipe = rng.choice(runnable)
            op = queues[pipe].popleft()
            action, key = op[:2]
            if action == "set":
                assert key not in events, ("duplicate binary SetFlag", key)
                events.add(key)
            elif action == "wait":
                events.remove(key)
            elif action == "write":
                memory[key] = op[2]
            elif action == "read":
                assert memory.get(key) == op[2], (
                    "read before ready/overwrite", key, op[2], memory.get(key))
        assert not events, ("undrained events", events)


def make_single_slot_pipeline(group_count, tiles):
    model = Pipeline()
    model.emit("V", "set", "credit")
    for tile in range(tiles):
        for group in range(group_count):
            payload = (tile, group)
            model.emit("FIX", "wait", "credit")
            model.emit("FIX", "write", "slot", payload)
            model.emit("FIX", "set", "ready")
            model.emit("V", "wait", "ready")
            model.emit("V", "read", "slot", payload)
            model.emit("V", "set", "credit")
    model.emit("FIX", "wait", "credit")
    return model


def ub_bytes(base_m, base_n, has_bias, single_enabled=True):
    single = single_enabled and not has_bias and base_m > 64
    vector_m = base_m if single else min(base_m, 64)
    ring_depth = 1 if single else 2
    output_m = min(base_m, 64)
    size = ring_depth * 2 * vector_m * base_n
    size += 4 * base_m * base_n
    size += 2 * output_m * base_n
    if base_m <= 64:
        size += 4 * vector_m * base_n
    if has_bias:
        size += base_n * (4 + 2)
    return size


class TestX2PerGroupSingleUb(unittest.TestCase):
    def test_one_slot_credit_lifecycle(self):
        for groups in (1, 2, 3, 8, 16):
            with self.subTest(groups=groups):
                model = make_single_slot_pipeline(groups, tiles=5)
                for seed in range(20):
                    model.run(seed)

    def test_m128_n256_uses_224_kib(self):
        self.assertEqual(ub_bytes(128, 256, False), 224 * 1024)
        self.assertLessEqual(ub_bytes(128, 256, False), 253952)

    def test_path_selection_and_capacity(self):
        for base_m in range(16, 129, 16):
            for base_n in (64, 128, 256):
                with self.subTest(base_m=base_m, base_n=base_n):
                    self.assertLessEqual(ub_bytes(base_m, base_n, False), 253952)
        self.assertEqual(ub_bytes(128, 256, True), 230912)
        self.assertEqual(ub_bytes(128, 256, False, single_enabled=False), 224 * 1024)


if __name__ == "__main__":
    unittest.main()
