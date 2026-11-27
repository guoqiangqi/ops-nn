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
import sys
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
            for name in (
                "read_summary_to_file",
                "summarize_op_results",
                "print_reproduction_commands",
                "run_single_op_test",
            )
        )

    def run_shell(self, body, report=None, expected_returncode=0, strict=False):
        result = subprocess.run(
            [
                BASH,
                "-c",
                ("set -euo pipefail\n" if strict else "")
                + self.shell_functions()
                + '\nlog_path="$1"; framework_path="$2"; ttk_path="$1"\n'
                + "dotted_line=---\n"
                + 'print_error() { printf "%s\\n" "$*" >&2; }\n'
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
        self.assertEqual(
            result.returncode, expected_returncode, result.stdout + result.stderr
        )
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

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_reproduction_rejects_malformed_summary_without_clean_result(self):
        for valid_first in (False, True):
            with self.subTest(valid_first=valid_first):
                summary = self.path / "kernel_summary.csv"
                good = ["Demo", "failed", "kernel", "missing_result.csv", "FAIL"]
                bad = ["truncated", "row"]
                with summary.open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(self.helper.SUMMARY_HEADER.split(","))
                    writer.writerows([good, bad] if valid_first else [bad, good])
                result = self.run_shell(
                    "print_reproduction_commands",
                    "run_single_op_test",
                    expected_returncode=1,
                    strict=True,
                )
                self.assertIn("Failed to read summary", result.stderr)
                self.assertNotIn("no failed test cases found", result.stderr)
                self.assertEqual((self.path / "repro_commands.txt").read_text(), "")
                self.assertFalse(list(self.path.glob(".parsed_summary.*")))

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_pass_count_rejects_malformed_summary_without_partial_totals(self):
        report = self.make_report([["valid", "PASS"]], "valid_result.csv")
        summary = self.path / "kernel_summary.csv"
        with summary.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.helper.SUMMARY_HEADER.split(","))
            writer.writerow(["Demo", "valid", "kernel", str(report), "PASS"])
            writer.writerow(["truncated", "row"])
        result = self.run_shell(
            'summarize_op_results Demo kernel "$3"',
            report,
            expected_returncode=1,
            strict=True,
        )
        self.assertIn("Failed to read summary", result.stderr)
        self.assertNotIn("passed", result.stdout)
        self.assertFalse(list(self.path.glob(".parsed_summary.*")))

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_valid_consumers_preserve_fields_with_strict_shell_options(self):
        report = self.make_report(
            [['pass,with "quotes"\nand newline', "PASS"], ["failed", "FAIL"]]
        )
        result = self.run_shell(
            'summarize_op_results Demo kernel "$3"; print_reproduction_commands',
            report,
            strict=True,
        )
        self.assertIn("Demo kernel: 1/2 passed", result.stdout)
        commands = (self.path / "repro_commands.txt").read_text()
        self.assertIn("[kernel] Demo / failed", commands)
        self.assertNotIn("pass,with", commands)
        self.assertFalse(list(self.path.glob(".parsed_summary.*")))

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_guarded_op_runner_preserves_summary_failure(self):
        report = self.make_report([["valid", "PASS"]], "valid_result.csv")
        summary = self.path / "kernel_summary.csv"
        summary.write_text(self.helper.SUMMARY_HEADER + "\ntruncated,row\n")
        body = """
soc_version=Ascend910B
declare -A SOC_TO_ST_ARCH=([Ascend910B]=arch35)
find_test_cases() { printf '%s\n' kernel:fixture; }
run_kernel_test() { printf '%s\n' "$fixture_report"; }
fixture_report="$3"
result_flag=0
op_results=$(run_single_op_test Demo) || result_flag=1
printf 'RESULT_FLAG=%s\n' "$result_flag"
[[ "$result_flag" -eq 1 ]]
"""
        result = self.run_shell(body, report, strict=True)
        self.assertIn("Failed to read summary", result.stderr)
        self.assertIn("RESULT_FLAG=1", result.stdout)
        self.assertNotIn("passed", result.stdout)
        self.assertFalse(list(self.path.glob(".parsed_summary.*")))

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_unclosed_quote_rejects_count_and_reproduction(self):
        summary = self.path / "kernel_summary.csv"
        for valid_first in (False, True):
            for action in ("count", "reproduce"):
                with self.subTest(valid_first=valid_first, action=action):
                    good = (
                        "Demo,valid,kernel,valid_result.csv,PASS\n"
                        if valid_first
                        else ""
                    )
                    summary.write_text(
                        self.helper.SUMMARY_HEADER
                        + "\n"
                        + good
                        + 'Demo,cut,kernel,table.csv,"PASS'
                    )
                    body = (
                        'summarize_op_results Demo kernel "$3"'
                        if action == "count"
                        else "print_reproduction_commands"
                    )
                    result = self.run_shell(
                        body,
                        self.path / "not-present.csv",
                        expected_returncode=1,
                        strict=True,
                    )
                    self.assertIn("Failed to read summary", result.stderr)
                    self.assertNotIn("passed", result.stdout)
                    self.assertNotIn("no failed test cases found", result.stderr)
                    self.assertFalse(list(self.path.glob(".parsed_summary.*")))

    @unittest.skipUnless(BASH, "Bash is required for the production shell consumers")
    def test_empty_source_among_valid_results_fails_without_totals(self):
        good = self.make_report([["valid", "PASS"]], "valid_result.csv")
        bad = self.path / "empty_result.csv"
        bad.write_bytes(b"")
        for sources in ((good, bad), (bad, good)):
            with self.subTest(sources=sources):
                summary = self.path / "kernel_summary.csv"
                summary.unlink(missing_ok=True)
                result = self.run_shell(
                    'summarize_op_results Demo kernel "$3"',
                    " ".join(str(source) for source in sources),
                    expected_returncode=1,
                    strict=True,
                )
                self.assertIn(str(bad), result.stderr)
                self.assertNotIn("passed", result.stdout)
                self.assertFalse(list(self.path.glob(".parsed_summary.*")))

    def test_summary_cli_returns_nonzero_for_real_source_read_errors(self):
        empty = self.path / "empty.csv"
        empty.write_bytes(b"")
        directory = self.path / "directory.csv"
        directory.mkdir()
        for report in (empty, directory):
            with self.subTest(report=report):
                summary = self.path / "kernel_summary.csv"
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "scripts/ci/ops_test_util.py"),
                        "--action=summarize",
                        "--result_csv",
                        str(report),
                        "--op_name=Demo",
                        "--test_type=kernel",
                        "--summary_file",
                        str(summary),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(str(report), result.stderr)
                self.assertFalse(summary.exists())

    @unittest.skipUnless(BASH, "Bash is required for production reproduction commands")
    def test_merged_graph_reproduction_preserves_upstream_options(self):
        classifier = re.search(
            r"^classify_e2e_item\(\) \{.*?^\}",
            (ROOT / "scripts/ci/ops_st_test.sh").read_text(),
            re.M | re.S,
        ).group()
        profiles = (
            ("kernel", "normal", "", ["-d=false", "-b=release"], ["--pc=16"]),
            ("aclnn", "normal", "", [], ["--pc=16"]),
            ("e2e", "normal", "", [], ["--pc=16"]),
            ("e2e", "table_graph", "", ["-c"], []),
            ("e2e", "table_dyngraph", "", ["-d"], []),
            ("e2e", "override_graph", "2", ["-c"], ["--pc=2"]),
        )
        for test_type, suffix, pc, mode_flags, pc_flags in profiles:
            with self.subTest(test_type=test_type, suffix=suffix, pc=pc):
                self._assert_merged_reproduction_profile(
                    classifier, test_type, suffix, pc, mode_flags, pc_flags
                )

    def _prepare_merged_reproduction_case(self, test_type, suffix):
        for summary in self.path.glob("*_summary.csv"):
            summary.unlink()
        case = 'failed, case "quoted"'
        report = self.make_report([[case, "FAIL"]], f"quoted,{suffix}_result.csv")
        input_name = report.name.removesuffix("_result.csv") + ".csv"
        external = self.path / "external cases"
        external.mkdir(exist_ok=True)
        input_csv = external / input_name
        (self.framework / input_name).replace(input_csv)
        summary = self.path / f"{test_type}_summary.csv"
        self.helper.summarize(str(report), "Demo", test_type, str(summary))
        return report, input_csv, case

    def _assert_merged_reproduction_profile(
        self, classifier, test_type, suffix, pc, mode_flags, pc_flags
    ):
        report, input_csv, case = self._prepare_merged_reproduction_case(
            test_type, suffix
        )
        body = (
            classifier
            + '\ncase_path="$1/external cases"\n'
            + f'E2E_GRAPH_PC="{pc}"\n'
            + "print_reproduction_commands\n"
        )
        self.run_shell(body, report, strict=True)
        lines = (self.path / "repro_commands.txt").read_text().splitlines()
        self.assertEqual(lines[0], f"[{test_type}] Demo / {case}")
        command = lines[1].replace("python3 -m ttk", "printf '%s\\0'", 1)
        result = subprocess.run([BASH, "-c", command], capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = [value.decode() for value in result.stdout.split(b"\0")[:-1]]
        expected = self._expected_merged_reproduction_arguments(
            test_type, input_csv, report, mode_flags, pc_flags, case
        )
        self.assertEqual(actual, expected)
        self.assertFalse(list(self.path.glob(".parsed_summary.*")))

    def _expected_merged_reproduction_arguments(
        self, test_type, input_csv, report, mode_flags, pc_flags, case
    ):
        return [
            test_type,
            "-i",
            str(input_csv),
            "-o",
            str(report),
            "--plugin",
            str(self.framework),
            *mode_flags,
            *pc_flags,
            "--run",
            "1",
            "--compare",
            "close",
            "--task-prof",
            "false",
            "--no-memory-check",
            "-t",
            case,
        ]


if __name__ == "__main__":
    unittest.main()
