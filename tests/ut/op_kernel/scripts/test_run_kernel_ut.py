# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
"""Run with python3 test_run_kernel_ut.py and GoogleTest on the compiler's search path."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


RUNNER = Path(__file__).with_name("run_kernel_ut.sh").resolve()
SOURCE = """
#include <gtest/gtest.h>

class ValueParam : public testing::TestWithParam<int> {};
TEST_P(ValueParam, Check) { EXPECT_EQ(GetParam(), 42); }
INSTANTIATE_TEST_SUITE_P(Values, ValueParam, testing::Values(7));

template <typename T> class Typed : public testing::Test {};
using Types = testing::Types<int>;
TYPED_TEST_SUITE(Typed, Types);
TYPED_TEST(Typed, Pass) {}
TEST(Plain, Pass) {}
TEST(Plain, DISABLED_Example) {}
"""


class KernelUtRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary_dir.cleanup)
        cls.binary = Path(temporary_dir.name) / "kernel ut"
        subprocess.run(
            ["c++", "-std=c++17", "-x", "c++", "-", "-o", cls.binary,
             "-lgtest_main", "-lgtest", "-pthread"],
            input=SOURCE, text=True, check=True,
        )

    def check_run(self, test_filter, returncode, summary, **flags):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GTEST_")}
        env.update(GTEST_FILTER=test_filter, **flags)
        result = subprocess.run(["bash", RUNNER, self.binary], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(result.returncode, returncode, result.stdout)
        self.assertIn(summary, result.stdout)
        return result.stdout

    def test_failing_value_parameter(self):
        output = self.check_run("Values/*", 1, "total=1, pass=0, fail=1, timeout=0")
        self.assertIn("[  FAILED  ] Values/ValueParam.Check/0", output)

    def test_typed_and_plain(self):
        self.check_run("Typed/*:Plain.*", 0, "total=2, pass=2, fail=0, timeout=0")

    def test_two_shards_partition_runnable_tests(self):
        for index, expected in enumerate(("Typed/0.Pass", "Plain.Pass")):
            with self.subTest(index=index):
                output = self.check_run("Typed/*:Plain.*", 0, "total=1, pass=1, fail=0",
                                        GTEST_TOTAL_SHARDS="2", GTEST_SHARD_INDEX=str(index))
                executed = [line for line in output.splitlines() if line.startswith("[ RUN      ]")]
                self.assertEqual(executed, ["[ RUN      ] " + expected])

    def test_empty_shard(self):
        self.check_run("Plain.Pass", 0, "total=0, pass=0, fail=0",
                       GTEST_TOTAL_SHARDS="2", GTEST_SHARD_INDEX="1")

    def test_disabled_requested(self):
        self.check_run("Plain.DISABLED_*", 0, "total=1, pass=1, fail=0, timeout=0",
                       GTEST_ALSO_RUN_DISABLED_TESTS="1")

    def test_empty_list(self):
        self.check_run("Missing.*", 1, "No runnable test cases found")

    def test_listed_but_zero_executed(self):
        self.check_run("Plain.Pass", 1, "total=1, pass=0, fail=1, timeout=0",
                       GTEST_REPEAT="0")


if __name__ == "__main__":
    unittest.main()
