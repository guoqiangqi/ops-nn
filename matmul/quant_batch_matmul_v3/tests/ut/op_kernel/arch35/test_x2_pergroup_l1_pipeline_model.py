# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU protocol/address model, not a compiled AscendC kernel or an NPU test.

Run directly with Python 3. Tests the segmented B destination pitch and binary
event protocol under randomized MTE2/MTE1/FIX interleavings. MMAD and Vector are
abstracted out; hardware legality, precision and latency require device tests.
"""

import itertools
import random
import unittest
from collections import defaultdict, deque


def align(value, unit):
    return (value + unit - 1) // unit * unit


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
                assert memory.get(key) == op[2], ("read before ready/overwrite", key, op[2], memory.get(key))
        assert not events, ("undrained events", events)


def make_pipeline(k, group_k, base_k, groups_in_window, buffers, count, segmented, tile_pingpong,
                  mode, keys=(0, 0, 0, 1, 1, 2), protect_cache=True):
    """Model the window/segment events of BlockMmadA8W8FixpipeQuantPerGroup."""
    model = Pipeline()
    emit = model.emit
    groups = (k + group_k - 1) // group_k
    window_k = group_k * groups_in_window
    windows = (groups + groups_in_window - 1) // groups_in_window
    segment_k = count * base_k
    segmented = segmented and mode != "B" and groups_in_window == groups and k > segment_k
    for slot in range(4):
        emit("MTE1", "set", ("input", slot))
    for slot in range(2):
        emit("FIX", "set", ("scale_free", slot))
        if segmented:
            emit("MTE1", "set", ("segment_free", slot))

    phase, cached_key = 0, None
    for tile, key in enumerate(keys):
        cache_miss = key != cached_key
        if tile_pingpong and mode != "normal" and cache_miss and cached_key is not None and protect_cache:
            phase -= 1
        cached_key = key
        ready_k, segment_index = 0, 0

        def input_id(window):
            return (phase + window) & (buffers - 1)

        def write_operand(operand, slot, start, end, value):
            for chunk in range(start // base_k, (end + base_k - 1) // base_k):
                emit("MTE2", "write", (operand, slot, chunk), value)

        def copy_segment(offset, index):
            slot = index & 1
            emit("MTE2", "wait", ("segment_free", slot))
            write_operand("B", input_id(0), offset, min(k, offset + segment_k), tile)
            emit("MTE2", "set", ("segment_ready", slot))

        def prepare(window):
            slot, scale_slot = input_id(window), (phase + window) & 1
            start, end = window * window_k, min(k, (window + 1) * window_k)
            emit("MTE2", "wait", ("input", slot))
            if mode == "A":
                if cache_miss:
                    write_operand("A", "resident", start, end, key)
            else:
                write_operand("A", slot, 0, end - start, tile)
            if segmented:
                copy_segment(0, 0)
            else:
                if mode == "B":
                    if cache_miss:
                        write_operand("B", "resident", start, end, key)
                else:
                    write_operand("B", slot, 0, end - start, tile)
                emit("MTE2", "set", ("input_ready", slot))
            emit("MTE2", "wait", ("scale_free", scale_slot))
            for group in range(window * groups_in_window, min(groups, (window + 1) * groups_in_window)):
                emit("MTE2", "write", ("scale", scale_slot, group % groups_in_window), (tile, group))
            emit("MTE2", "set", ("scale_ready", scale_slot))

        prepare(0)
        for group in range(groups):
            window, local_group = divmod(group, groups_in_window)
            slot, scale_slot = input_id(window), (phase + window) & 1
            if local_group == 0:
                if window + 1 < windows:
                    prepare(window + 1)
                if not segmented:
                    emit("MTE1", "wait", ("input_ready", slot))
            start, end = group * group_k, min(k, (group + 1) * group_k)
            for offset in range(start, end, base_k):
                required = min(end, offset + base_k)
                while segmented and required > ready_k:
                    current_end = min(k, ready_k + segment_k)
                    if current_end < k:
                        copy_segment(current_end, segment_index + 1)
                    segment_slot = segment_index & 1
                    emit("MTE1", "wait", ("segment_ready", segment_slot))
                    emit("MTE1", "set", ("segment_free", segment_slot))
                    ready_k, segment_index = current_end, segment_index + 1
                for operand in ("A", "B"):
                    resident = mode == operand
                    chunk = (offset if resident else offset - window * window_k) // base_k
                    emit("MTE1", "read", (operand, "resident" if resident else slot, chunk),
                         key if resident else tile)
            last = group + 1 == groups or local_group + 1 == groups_in_window
            if last:
                emit("MTE1", "set", ("input", slot))
            # Abstract the MTE1 -> MMAD -> FixPipe dependency with a unique
            # token per group; the input/Scale events above remain binary IDs.
            emit("MTE1", "set", ("group_done", tile, group))
            emit("FIX", "wait", ("group_done", tile, group))
            if local_group == 0:
                emit("FIX", "wait", ("scale_ready", scale_slot))
            emit("FIX", "read", ("scale", scale_slot, local_group), (tile, group))
            if last:
                emit("FIX", "set", ("scale_free", scale_slot))
        if tile_pingpong:
            phase += windows

    for slot in range(4):
        emit("MTE2", "wait", ("input", slot))
    for slot in range(2):
        emit("MTE2", "wait", ("scale_free", slot))
        if segmented:
            emit("MTE2", "wait", ("segment_free", slot))
    return model


def copy_b_image(k, n, tile_n, n_offset, c0, elements_per_byte, trans_b, segment_k):
    """Apply the actual DataCopyB block-length/stride formulas to byte arrays."""
    gm_size = align(k, c0) * align(n, 16) if trans_b else align(n, c0) * align(k, 16)
    gm_size //= elements_per_byte
    gm = (bytes(range(251)) * ((gm_size + 250) // 251))[:gm_size]
    l1_size = align(k, c0) * align(tile_n, 16 if trans_b else c0) // elements_per_byte
    l1 = bytearray([0xFF]) * l1_size
    for offset in range(0, k, segment_k):
        current_k = min(segment_k, k - offset)
        if trans_b:
            blocks = (current_k + c0 - 1) // c0
            block_len = align(tile_n, 16) * c0 // elements_per_byte
            src_step = align(n, 16) * c0 // elements_per_byte
            dst_step = block_len
            src = (offset // c0 * align(n, 16) * c0 + n_offset * c0) // elements_per_byte
            dst = offset * align(tile_n, 16) // elements_per_byte
        else:
            blocks = align(tile_n, c0) // c0
            block_len = align(current_k, 16) * c0 // elements_per_byte
            src_step = align(k, 16) * c0 // elements_per_byte
            dst_step = align(k, c0) * c0 // elements_per_byte
            src = (n_offset // c0 * align(k, 16) * c0 + offset * c0) // elements_per_byte
            dst = offset * c0 // elements_per_byte
        for block in range(blocks):
            a, b = src + block * src_step, dst + block * dst_step
            assert a + block_len <= len(gm) and b + block_len <= len(l1)
            l1[b:b + block_len] = gm[a:a + block_len]
    return l1, gm


class TestX2PerGroupL1Pipeline(unittest.TestCase):
    @staticmethod
    def make_all_scale_pipeline(group_count, groups_per_window, tiles=6):
        """Model independent A/B-window and all-group Scale credits."""
        model = Pipeline()
        for slot in range(4):
            model.emit("MTE1", "set", ("input_free", slot))
        for slot in range(2):
            model.emit("FIX", "set", ("scale_free", slot))

        input_phase = 0
        for tile in range(tiles):
            scale_slot = tile & 1
            model.emit("MTE2", "wait", ("scale_free", scale_slot))
            for group in range(group_count):
                model.emit("MTE2", "write", ("scale", scale_slot, group), (tile, group))
            model.emit("MTE2", "set", ("scale_ready", scale_slot))

            window_count = (group_count + groups_per_window - 1) // groups_per_window
            for window in range(window_count):
                input_slot = (input_phase + window) & 3
                first_group = window * groups_per_window
                last_group = min(group_count, first_group + groups_per_window)
                model.emit("MTE2", "wait", ("input_free", input_slot))
                model.emit("MTE2", "write", ("input", input_slot), (tile, window))
                model.emit("MTE2", "set", ("input_ready", input_slot))
                model.emit("MTE1", "wait", ("input_ready", input_slot))
                model.emit("MTE1", "read", ("input", input_slot), (tile, window))
                model.emit("MTE1", "set", ("input_free", input_slot))
                for group in range(first_group, last_group):
                    model.emit("MTE1", "set", ("group_done", tile, group))

            for group in range(group_count):
                model.emit("FIX", "wait", ("group_done", tile, group))
                if group == 0:
                    model.emit("FIX", "wait", ("scale_ready", scale_slot))
                model.emit("FIX", "read", ("scale", scale_slot, group), (tile, group))
            model.emit("FIX", "set", ("scale_free", scale_slot))
            input_phase += window_count

        for slot in range(4):
            model.emit("MTE2", "wait", ("input_free", slot))
        for slot in range(2):
            model.emit("MTE2", "wait", ("scale_free", slot))
        return model

    @staticmethod
    def make_l0_pipeline(chunks_per_group, event_ids, initialize=True, physical_slots=(0, 1)):
        model = Pipeline()
        if initialize:
            for event in event_ids:
                model.emit("M", "set", ("M_MTE1", event))
        phase = 0
        for chunks in chunks_per_group:
            for _ in range(chunks):
                slot = phase & 1
                event = event_ids[slot]
                model.emit("MTE1", "wait", ("M_MTE1", event))
                model.emit("MTE1", "write", ("L0", physical_slots[slot]), phase)
                model.emit("MTE1", "set", ("MTE1_M", event))
                model.emit("M", "wait", ("MTE1_M", event))
                model.emit("M", "read", ("L0", physical_slots[slot]), phase)
                model.emit("M", "set", ("M_MTE1", event))
                phase += 1
        # Drain both slots, including a seeded slot that never ran MMAD.
        for event in event_ids:
            model.emit("MTE1", "wait", ("M_MTE1", event))
        return model

    def test_l0_event_lifecycle(self):
        for chunks, event_ids in itertools.product(
                ((0,), (1,), (2,), (3,), (1, 1, 1, 1), (2, 3, 1), (16, 8, 1, 4)),
                ((0, 1), (2, 4), (5, 3))):
            with self.subTest(chunks=chunks, event_ids=event_ids):
                model = self.make_l0_pipeline(chunks, event_ids)
                for seed in range(10):
                    model.run(seed)

    def test_l0_missing_initial_credit_negative_control(self):
        model = self.make_l0_pipeline((1,), (0, 1), initialize=False)
        with self.assertRaisesRegex(AssertionError, "event deadlock"):
            model.run(0)

    def test_l0_aliased_physical_slots_negative_control(self):
        # Correct logical event pairing cannot protect two slots at one address.
        model = self.make_l0_pipeline((1,) * 16, (0, 1), physical_slots=(0, 0))
        failures = 0
        for seed in range(30):
            try:
                model.run(seed)
            except AssertionError as error:
                self.assertIn("read before ready/overwrite", str(error))
                failures += 1
        self.assertGreater(failures, 0)

    def test_l0_independent_byte_regions_for_int8_and_int4(self):
        # Different A/B capacities catch accidental reuse of A's stride for B.
        for a_bytes, b_bytes, epb in itertools.product(
                (32768, 65536), (32768, 65536), (1, 2)):
            a_stride = a_bytes // 2  # INT8 A: one byte per element.
            b_stride = b_bytes // 2 * epb
            self.assertEqual(b_stride // epb, b_bytes // 2)
            for slot in (0, 1):
                self.assertEqual(slot * a_stride, slot * a_bytes // 2)
                self.assertEqual(slot * b_stride // epb, slot * b_bytes // 2)
            self.assertEqual(2 * a_stride, a_bytes)
            self.assertEqual(2 * b_stride, b_bytes * epb)
        # Representative G128/t1 tile: actual M=35, actual N=256.
        a_load, b_load = align(35, 16) * 128, 256 * 128 // 2
        self.assertLessEqual(a_load, 32768)
        self.assertLessEqual(b_load, 32768)
        self.assertEqual((a_load, b_load), (6144, 16384))

    def test_b_segment_layout(self):
        for k, base, (c0, epb), trans, count, tile_n in itertools.product(
                (257, 384, 768, 2048, 2113), (64, 128, 192, 256), ((32, 1), (64, 2)),
                (False, True), (1, 2, 4), (17, 64, 127, 256)):
            with self.subTest(k=k, base=base, c0=c0, trans=trans, count=count, n=tile_n):
                image, gm = copy_b_image(k, 544, tile_n, 256, c0, epb, trans, base * count)
                whole, _ = copy_b_image(k, 544, tile_n, 256, c0, epb, trans, align(k, c0))
                self.assertEqual(image, whole)
                # Check MTE1's complete-K addressing, including tail samples.
                for ki, ni in itertools.product((0, k // 2, k - 1), (0, tile_n // 2, tile_n - 1)):
                    if trans:
                        dst = (ki // c0 * align(tile_n, 16) * c0 + ni * c0 + ki % c0) // epb
                        src = (ki // c0 * align(544, 16) * c0 + (256 + ni) * c0 + ki % c0) // epb
                    else:
                        dst = (ni // c0 * align(k, c0) * c0 + ki * c0 + ni % c0) // epb
                        src = ((256 + ni) // c0 * align(k, 16) * c0 + ki * c0 + ni % c0) // epb
                    self.assertEqual(image[dst], gm[src])

    def test_window_and_segment_events(self):
        shapes = ((2048, 128, 128), (2048, 256, 256), (2048, 384, 192),
                  (2048, 512, 256), (2048, 1024, 256), (768, 192, 192),
                  (257, 128, 128), (8192, 8192, 256))
        for (k, group, base), buffers, count, segmented, pingpong, mode in itertools.product(
                shapes, (2, 4), (1, 2, 4), (False, True), (False, True), ("normal", "A", "B")):
            groups = (k + group - 1) // group
            for groups_in_window in sorted({1, min(3, groups), groups}):
                with self.subTest(k=k, group=group, buffers=buffers, count=count,
                                  segmented=segmented, pingpong=pingpong, mode=mode, window=groups_in_window):
                    model = make_pipeline(k, group, base, groups_in_window, buffers, count,
                                          segmented, pingpong, mode)
                    for seed in range(3):
                        model.run(seed)

    def test_all_group_scale_has_independent_lifetime(self):
        for groups, groups_per_window in ((1, 1), (5, 1), (5, 2), (8, 4), (16, 3)):
            with self.subTest(groups=groups, groups_per_window=groups_per_window):
                model = self.make_all_scale_pipeline(groups, groups_per_window)
                for seed in range(20):
                    model.run(seed)

    def test_cache_miss_fence_negative_control(self):
        # Without the previous-window fence, a free alternate B window can
        # allow MTE2 to overwrite resident A while an old tile still reads it.
        model = make_pipeline(2048, 256, 256, 8, 2, 4, True, True, "A",
                              keys=(0, 1, 2), protect_cache=False)
        errors = 0
        for seed in range(20):
            try:
                model.run(seed)
            except AssertionError:
                errors += 1
        self.assertGreater(errors, 0, "negative control did not expose the resident-A hazard")


if __name__ == "__main__":
    unittest.main()
