# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""CPU merge regressions; these do not validate target DMA or event execution."""
from pathlib import Path
import unittest

import numpy as np


def schedule(batch, spatial, cores):
    spans = min(batch, (cores + spatial - 1) // spatial)
    for core in range(cores):
        for work in range(core, spatial * spans, cores):
            tile, span = divmod(work, spans)
            length, extra = divmod(batch, spans)
            begin = span * length + min(span, extra)
            for b in range(begin, begin + length + (span < extra)):
                yield core, tile, b


class BroadcastMergeTests(unittest.TestCase):
    def test_batch_spans_cover_each_output_once(self):
        for batch in (2, 5, 6, 32, 65):
            for spatial in (1, 2, 7, 17):
                for cores in (1, 8, 16):
                    actual = [(tile, b) for _, tile, b in schedule(batch, spatial, cores)]
                    expected = {(tile, b) for tile in range(spatial) for b in range(batch)}
                    self.assertEqual(len(actual), len(expected))
                    self.assertEqual(set(actual), expected)

    def test_independent_cache_hits_preserve_group_sum_and_scale(self):
        rng = np.random.default_rng(31)
        for ad, bd in (((1, 1), (2, 3)), ((2, 3), (1, 1)), ((2, 1), (1, 3))):
            cd = np.broadcast_shapes(ad, bd)
            ai = np.broadcast_to(np.arange(np.prod(ad)).reshape(ad), cd).ravel()
            bi = np.broadcast_to(np.arange(np.prod(bd)).reshape(bd), cd).ravel()
            a = rng.integers(-16, 17, (len(set(ai)), 3, 9), dtype=np.int32)
            b = rng.integers(-8, 8, (len(set(bi)), 9, 10), dtype=np.int32)
            scales = rng.uniform(0.1, 1, (len(b), 3, 10)).astype(np.float32)
            states = {}
            hits = [0, 0]
            for core, tile, batch in schedule(len(ai), 2, 2):
                ak, bk = (int(ai[batch]), tile), (int(bi[batch]), tile)
                prev = states.get(core)
                ah, bh = prev is not None and prev[0] == ak, prev is not None and prev[1] == bk
                hits[0] += ah
                hits[1] += bh
                av = prev[2] if ah else a[ai[batch]].copy()
                bv = prev[3] if bh else b[bi[batch], :, tile * 5:(tile + 1) * 5].copy()
                sv = prev[4] if bh else scales[bi[batch], :, tile * 5:(tile + 1) * 5].copy()
                actual, expected = np.zeros((3, 5), np.float32), np.zeros((3, 5), np.float32)
                for group, begin in enumerate(range(0, 9, 4)):
                    end = min(begin + 4, 9)
                    actual += ((av[:, begin:end] @ bv[begin:end]) * sv[group]).astype(np.float16)
                    expected += ((a[ai[batch], :, begin:end] @
                                  b[bi[batch], begin:end, tile * 5:(tile + 1) * 5]) *
                                 scales[bi[batch], group, tile * 5:(tile + 1) * 5]).astype(np.float16)
                np.testing.assert_array_equal(actual.astype(np.float16), expected.astype(np.float16))
                states[core] = ak, bk, av, bv, sv
            self.assertGreater(sum(hits), 0)

    def test_merge_retains_broadcast_and_fixed_pipeline_interfaces(self):
        root = Path(__file__).resolve().parents[4]
        cmct = root / "common/cmct"
        block = (cmct / "block/block_mmad_x2_pergroup.h").read_text(encoding="utf-8")
        kernel = (cmct / "kernel/kernel_qbmm_x2_pergroup.h").read_text(encoding="utf-8")
        self.assertIn("mmadOp_.IsBroadcastReuse()", kernel)
        self.assertIn("aiv.Process(tile);", kernel)
        self.assertIn("if (!broadcastACacheHit_)", block)
        self.assertIn("if (!broadcastBCacheHit_)", block)
        self.assertIn("if (broadcastBCacheHit_)", block)
        self.assertNotIn("<<<<<<<", block)
        self.assertNotRegex(block, r"#\s*if.*QBMM_X2_PERGROUP_")


if __name__ == "__main__":
    unittest.main()
