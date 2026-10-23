# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.

"""Abstract M_S marker lifecycle, not AscendC compilation or hardware execution."""

import itertools
import unittest


class MarkerModel:
    def __init__(self):
        self.pending = {}
        self.issued = 0
        self.waits = []
        self.set_count = 0

    def record(self, key):
        assert key not in self.pending, "overwrite an unconsumed event"
        self.pending[key] = self.issued
        self.set_count += 1

    def wait_if_pending(self, key):
        if key in self.pending:
            self.waits.append((key, self.pending.pop(key), self.issued))

    def drain(self):
        for key in list(self.pending):
            self.wait_if_pending(key)


def simulate(mask, groups, chunks, tiles, c_slots, limit):
    model = MarkerModel()
    l0_phase = c_phase = 0
    for _ in range(tiles):
        for _ in range(groups):
            c_slot = c_phase % c_slots
            for chunk in range(chunks):
                slot = l0_phase % 2
                if mask & 2:
                    model.wait_if_pending(("ab", slot))
                if mask & 4 and chunk == 0:
                    model.wait_if_pending(("c", c_slot))
                if limit == 0 or model.issued < limit:
                    model.issued += 1
                    if mask & 2:
                        model.record(("ab", slot))
                l0_phase += 1  # Original phase advances even for masked MMADs.
            if mask & 4:
                model.record(("c", c_slot))  # One marker per group, not per K chunk.
            c_phase += 1
    if mask & 1:
        model.record(("exit", 0))
        model.wait_if_pending(("exit", 0))
    model.drain()
    return model


class TestPerGroupDebugWaitModel(unittest.TestCase):
    def test_all_masks_limits_and_tail_lifecycles(self):
        for mask, groups, chunks, tiles, c_slots, limit in itertools.product(
                range(8), (0, 1, 3, 16), (1, 2, 3), (0, 1, 3), (1, 2), (0, 1, 9, 12)):
            model = simulate(mask, groups, chunks, tiles, c_slots, limit)
            attempts = groups * chunks * tiles
            expected_issued = min(attempts, limit) if limit else attempts
            expected_sets = ((expected_issued if mask & 2 else 0) +
                             (groups * tiles if mask & 4 else 0) + bool(mask & 1))
            self.assertEqual(model.issued, expected_issued)
            self.assertEqual(model.set_count, expected_sets)
            self.assertEqual(len(model.waits), expected_sets)
            self.assertFalse(model.pending)

    def test_slot_wait_does_not_wait_for_latest_other_slot(self):
        for mask, name in ((2, "ab"), (4, "c")):
            model = simulate(mask, groups=16, chunks=1, tiles=2, c_slots=2, limit=0)
            self.assertEqual(model.waits[0], ((name, 0), 1, 2))
            self.assertEqual(model.waits[1], ((name, 1), 2, 3))

    def test_group_marker_covers_last_chunk(self):
        model = simulate(4, groups=3, chunks=3, tiles=1, c_slots=2, limit=0)
        self.assertEqual(model.waits[0], (("c", 0), 3, 6))

    def test_duplicate_producer_negative_control(self):
        model = MarkerModel()
        model.record(("ab", 0))
        with self.assertRaisesRegex(AssertionError, "unconsumed"):
            model.record(("ab", 0))

    def test_submission_site_fresh_marker_covers_all_issued_work(self):
        # Shared event is reused only after an immediate Wait, including when
        # no MMAD has run yet or LIMIT has stopped new MMAD submissions.
        for limit in (0, 1, 9, 12):
            model = MarkerModel()
            for attempt in range(32):
                for _ in range(2):  # Both independent probes can be enabled.
                    model.record(("submit", 0))
                    model.wait_if_pending(("submit", 0))
                    self.assertEqual(model.waits[-1][1], model.issued)
                    self.assertFalse(model.pending)
                if limit == 0 or model.issued < limit:
                    model.issued += 1
            self.assertEqual(model.set_count, len(model.waits))


if __name__ == "__main__":
    unittest.main()
