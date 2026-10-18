# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise CSV serialization and the production shell consumers on the Host."""

import builtins
import csv
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(os.environ.get("OPSTEST_SOURCE_ROOT", Path(__file__).resolve().parents[2]))
BASH = shutil.which("bash")


class PrecisionSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.framework = self.path / "framework"
        helper_path = self.framework / "scripts/ci/ops_test_util.py"
        helper_path.parent.mkdir(parents=True)
        shutil.copyfile(ROOT / "scripts/ci/ops_test_util.py", helper_path)
        spec = importlib.util.spec_from_file_location(
            "summary_helper", ROOT / "scripts/ci/ops_test_util.py"
        )
        self.helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.helper)

    def make_report(self, rows, name='case,"quoted"_result.csv'):
        report = self.path / name
        with report.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case", "precision_status"])
            writer.writerows(rows)
        input_name = report.name.removesuffix("_result.csv") + ".csv"
        (self.framework / input_name).write_text("case\nfixture\n")
        return report

    def summarize(self, report, summary=None):
        summary = summary or self.path / "kernel_summary.csv"
        self.helper.summarize(str(report), "Demo", "kernel", str(summary))
        return summary

    def shell_functions(self):
        source = (ROOT / "scripts/ci/ops_st_test.sh").read_text()
        return "\n".join(
            re.search(r"^" + name + r"\(\) \{.*?^\}", source, re.M | re.S).group()
            for name in ("summarize_op_results", "print_reproduction_commands")
        )

    def run_shell(self, body, report=None):
        result = subprocess.run(
            [
                BASH,
                "-c",
                self.shell_functions()
                + '\nlog_path="$1"; framework_path="$2"; ttk_path="$1"\n'
                + 'print_msg() { printf "%s\\n" "$*"; }\n'
                + 'find_op_code_path() { printf "%s\\n" "$framework_path"; }\n'
                + 'get_op_type() { printf "%s\\n" Demo; }\n'
                + 'get_ops_test_path() { printf "%s\\n" "$framework_path"; }\n'
                + "is_op_in_kernel_dyn_whitelist() { return 1; }\n"
                + body,
                "bash",
                str(self.path),
                str(self.framework),
                str(report or ""),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_summary_quotes_paths_case_names_and_embedded_newlines(self):
        case = 'case,with "quotes"\nand a second line'
        report = self.make_report([[case, "PASS"]])
        summary = self.summarize(report)
        with summary.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["testcase_name"], case)
        self.assertEqual(rows[0]["result_csv"], str(report))
        self.assertEqual(rows[0]["status"], "PASS")
        self.assertEqual(len(rows[0]), 5)

    def test_missing_precision_column_never_counts_as_pass(self):
        report = self.make_report([["unchecked", "PASS"]], "missing_result.csv")
        with report.open("w", newline="") as stream:
            csv.writer(stream).writerows([["case", "notes"], ["unchecked", "PASS"]])
        self.assertEqual(self.helper.check_precision(str(report)), 1)
        with self.summarize(report).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["status"], "FAIL")
        if BASH:
            (self.path / "kernel_summary.csv").unlink()
            result = self.run_shell('summarize_op_results Demo kernel "$3"', report)
            self.assertIn("Demo kernel: 0/1 passed", result.stdout)

    def test_simple_case_remains_five_columns(self):
        report = self.make_report([["normal", "FAIL"]], "result.csv")
        with self.summarize(report).open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["status"], "FAIL")
        self.assertEqual(len(rows[0]), 5)

    def test_header_and_data_disable_windows_newline_translation(self):
        report = self.make_report([["normal", "PASS"]], "result.csv")

        def windows_open(path, mode="r", **kwargs):
            if ("w" in mode or "a" in mode) and "newline" not in kwargs:
                kwargs["newline"] = "\r\n"
            return builtins.open(path, mode, **kwargs)

        with mock.patch.object(self.helper, "open", windows_open, create=True):
            summary = self.summarize(report)
        self.assertNotIn(b"\r", summary.read_bytes())
        self.assertEqual(summary.read_bytes().count(b"\n"), 2)

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_shell_pass_count_reads_quoted_fields(self):
        report = self.make_report(
            [
                ['pass,with "quotes"', "PASS"],
                ["pass\nmultiline", "PASS"],
                ["bad", "FAIL"],
            ]
        )
        result = self.run_shell('summarize_op_results Demo kernel "$3"', report)
        self.assertIn("Demo kernel: 2/3 passed", result.stdout)
        self.assertTrue(report.exists())

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_reproduction_omits_quoted_pass_rows(self):
        report = self.make_report(
            [['pass,with "quotes"', "PASS"], ["pass\nmultiline", "PASS"]]
        )
        self.summarize(report)
        result = self.run_shell("print_reproduction_commands")
        self.assertIn("no failed test cases found", result.stderr)
        self.assertEqual((self.path / "repro_commands.txt").read_text(), "")

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_reproduction_retains_complete_failed_fields(self):
        case = 'failed,with "quotes"'
        report = self.make_report([[case, "FAIL"]])
        self.summarize(report)
        self.run_shell("print_reproduction_commands")
        lines = (self.path / "repro_commands.txt").read_text().splitlines()
        self.assertEqual(lines[0], "[kernel] Demo / " + case)
        command = lines[1].replace("python3 -m ttk", "printf '%s\\n'")
        parsed = subprocess.run(
            [BASH, "-c", command], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(parsed.returncode, 0, parsed.stderr)
        self.assertIn(str(report), parsed.stdout.splitlines())
        self.assertIn(
            str(self.framework / 'case,"quoted".csv'), parsed.stdout.splitlines()
        )
        self.assertEqual(parsed.stdout.splitlines()[-1], case)


if __name__ == "__main__":
    unittest.main()
