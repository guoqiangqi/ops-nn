#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Compile the ACTUAL scalar host resplit functions without CANN/gtest.

This does not compile the host registration/DTO path or any NPU kernel.
"""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


class ActualResplitPolicy(unittest.TestCase):
    def test_actual_resplit_functions_and_baseline_width(self):
        path = Path(__file__).resolve().parents[2] / "op_host/op_tiling/grouped_matmul_situ_quant_tiling.cpp"
        source = path.read_text(encoding="utf-8")
        constants = "\n".join(re.findall(
            r"^constexpr uint32_t GMSQ_MX_(?:MAIN_N|MIN_N|C0) = .*?;$", source, re.MULTILINE))
        functions = source[source.index("uint64_t CeilDiv("):source.index("ge::graphStatus ParseInputShapes(")]
        checks = r'''
int main() {
    MxNResplit old{};
    assert(BuildA5MxNResplit(3072, 28, 32, old));
    assert(old.mainBlockCount == 0 && old.firstTailBlockCount == 32 && old.firstTailBlockSize == 96);
    MxNResplit baseline{};
    assert(BuildA5MxNResplit(6144, 28, 32, baseline, 256, 128));
    assert(baseline.firstTailBlockSize == 192 && baseline.firstTailBlockCount == 32);
    assert(GetAlignedBaselineN(6144, 28, 32) == 192);
    assert(GetAlignedBaselineN(6144, 14, 32) == 192);
    assert(GetAlignedBaselineN(6144, 28, 0) == 0);
    for (uint64_t e : {1UL, 2UL, 14UL, 28UL, 32UL, 64UL}) {
        for (uint64_t n = 64; n <= 65536; n += 64) {
            for (uint32_t maxN : {128U, 256U}) {
                MxNResplit r{};
                assert(BuildA5MxNResplit(n, e, 32, r, maxN, maxN / 2));
                // AlignUp may pad the final tile: validate the scheduler's
                // REAL clipped intervals, not sum(reserved block widths).
                const uint64_t counts[] = {r.mainBlockCount, r.firstTailBlockCount, r.secondTailBlockCount};
                const uint64_t sizes[] = {r.mainBlockSize, r.firstTailBlockSize, r.secondTailBlockSize};
                uint64_t offset = 0, copied = 0;
                for (unsigned segment = 0; segment < 3; ++segment) {
                    for (uint64_t i = 0; i < counts[segment]; ++i) {
                        assert(offset < n && sizes[segment] > 0);
                        copied += std::min(sizes[segment], n - offset);
                        offset += sizes[segment];
                    }
                }
                assert(copied == n);
            }
            auto aligned = GetAlignedBaselineN(n, e, 32);
            assert(aligned == 0 || (aligned <= 256 && aligned % 64 == 0 && (n / 2) % aligned == 0));
        }
    }
}
'''
        with tempfile.TemporaryDirectory(prefix="gmsq_resplit_") as directory:
            cpp = Path(directory) / "actual_resplit.cpp"
            binary = Path(directory) / "test"
            cpp.write_text("#include <cstdint>\n#include <cassert>\n#include <initializer_list>\n#include <algorithm>\n" +
                           constants + "\n" + functions + checks, encoding="utf-8")
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", str(cpp), "-o", str(binary)],
                           check=True, capture_output=True, text=True)
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
