# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise precision exit codes, diagnostics, and summaries through the real CLI."""

import csv
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(
    os.environ.get("PRECISION_SOURCE_ROOT", Path(__file__).resolve().parents[2])
)
SCRIPT = ROOT / "scripts/ci/ops_test_util.py"


class PrecisionCompletenessTest(unittest.TestCase):
    def cli(self, action, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--action", action, *args],
            capture_output=True,
            text=True,
            timeout=10,
        )

    def check(self, path):
        return self.cli(
            "check_precision",
            "--result_csv",
            str(path),
            "--op_name",
            "Demo",
            "--testcase_name",
            "case_short",
        )

    def test_precision_statuses_and_missing_column(self):
        for content, expected in (
            ("case,precision_status\none,PASS\n", 0),
            ("case,precision_status\none,FAIL\n", 1),
            ("case,precision_status\none,\n", 1),
            ("case,other\none,PASS\n", 1),
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "results.csv"
                path.write_text(content)
                result = self.check(path)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_blank_rows_do_not_invalidate_actual_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            path.write_text("case,precision_status\n\n , \none,PASS\n\n")
            self.assertEqual(self.check(path).returncode, 0)

    def test_nonempty_short_row_reports_file_line_operator_and_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.csv"
            path.write_text("case,precision_status\none\n")
            result = self.check(path)
            self.assertEqual(result.returncode, 1)
            for text in (str(path), "2", "Demo", "case_short", "one"):
                self.assertIn(text, result.stderr)

    def test_empty_results_create_visible_failure_summary(self):
        for content in (
            "",
            "case,precision_status\n",
            "case,precision_status\n\n , \n",
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / "empty.csv"
                path.write_text(content)
                self.assertEqual(self.check(path).returncode, 1)
                summary = root / "kernel_summary.csv"
                result = self.cli(
                    "summarize",
                    "--result_csv",
                    str(path),
                    "--op_name",
                    "Demo",
                    "--test_type",
                    "kernel",
                    "--summary_file",
                    str(summary),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                with summary.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["status"], "FAIL")
                self.assertEqual(rows[0]["testcase_name"], "Demo")
                self.assertEqual(rows[0]["result_csv"], str(path))
                table = self.cli("print_table", "--log_path", str(root))
                self.assertEqual(table.returncode, 0, table.stderr)
                self.assertIn("Demo", table.stdout)
                self.assertIn("FAILED:   1", table.stdout)
                self.assertIn("PASS RATE: 0.00%", table.stdout)

    def test_missing_precision_values_remain_failure_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "short.csv"
            path.write_text("case,precision_status\none\n")
            summary = root / "kernel_summary.csv"
            result = self.cli(
                "summarize",
                "--result_csv",
                str(path),
                "--op_name",
                "Demo",
                "--test_type",
                "kernel",
                "--summary_file",
                str(summary),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with summary.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["status"], "FAIL")
            self.assertEqual(rows[0]["testcase_name"], "one")

    def summarize_report(self, path, summary, op_name="Demo", test_type="kernel"):
        return self.cli(
            "summarize",
            "--result_csv",
            str(path),
            "--op_name",
            op_name,
            "--test_type",
            test_type,
            "--summary_file",
            str(summary),
        )

    def test_commas_in_empty_report_path_stay_visible_failures(self):
        for content in (
            "",
            "case,precision_status\n",
            "case,precision_status\n\n , \n",
        ):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / "case,PASS,phase" / "empty.csv"
                path.parent.mkdir()
                path.write_text(content)
                self.assertEqual(self.check(path).returncode, 1)
                summary = root / "kernel_summary.csv"
                result = self.summarize_report(path, summary)
                self.assertEqual(result.returncode, 0, result.stderr)
                with summary.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                expected = dict(
                    op_name="Demo",
                    testcase_name="Demo",
                    test_type="kernel",
                    result_csv=str(path),
                    status="FAIL",
                )
                self.assertEqual(rows, [expected])
                table = self.cli("print_table", "--log_path", str(root))
                self.assertEqual(table.returncode, 0, table.stderr)
                self.assertIn("FAILED:   1", table.stdout)
                self.assertIn("PASS RATE: 0.00%", table.stdout)

    def test_commas_in_regular_report_path_preserve_status(self):
        for status in ("FAIL", "PASS"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root / "case,PASS,phase" / "results.csv"
                path.parent.mkdir()
                path.write_text(f"case,precision_status\none,{status}\n")
                self.assertEqual(self.check(path).returncode, int(status == "FAIL"))
                summary = root / "kernel_summary.csv"
                result = self.summarize_report(path, summary)
                self.assertEqual(result.returncode, 0, result.stderr)
                with summary.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                expected = dict(
                    op_name="Demo",
                    testcase_name="one",
                    test_type="kernel",
                    result_csv=str(path),
                    status=status,
                )
                self.assertEqual(rows, [expected])
                table = self.cli("print_table", "--log_path", str(root))
                self.assertEqual(table.returncode, 0, table.stderr)
                failed = int(status == "FAIL")
                self.assertIn(f"FAILED: {failed:>3}", table.stdout)
                rate = "0.00%" if failed else "100.00%"
                self.assertIn(f"PASS RATE: {rate}", table.stdout)

    def test_summary_append_round_trips_quoted_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'case,"PASS",phase\nnext' / "results.csv"
            path.parent.mkdir()
            summary = root / "kernel_summary.csv"
            op_name = 'Demo,"quoted"'
            test_type = 'kernel,"quoted"'
            testcase = 'case,"quoted"\nnext'
            expected = []
            for status in ("FAIL", "PASS"):
                with path.open("w", newline="") as stream:
                    csv.writer(stream).writerows(
                        [("case", "precision_status"), (testcase, status)]
                    )
                result = self.summarize_report(path, summary, op_name, test_type)
                self.assertEqual(result.returncode, 0, result.stderr)
                expected.append(
                    dict(
                        op_name=op_name,
                        testcase_name=testcase,
                        test_type=test_type,
                        result_csv=str(path),
                        status=status,
                    )
                )
            with summary.open(newline="") as stream:
                self.assertEqual(list(csv.DictReader(stream)), expected)
            table = self.cli("print_table", "--log_path", str(root))
            self.assertEqual(table.returncode, 0, table.stderr)
            self.assertIn("TOTAL:   2", table.stdout)
            self.assertIn("PASSED:   1", table.stdout)
            self.assertIn("FAILED:   1", table.stdout)
            self.assertIn("PASS RATE: 50.00%", table.stdout)

    def test_carriage_returns_in_summary_fields_preserve_records(self):
        fields = (
            ("case\rPASS\rphase", "Demo", "kernel"),
            ("case", "Demo\rPASS", "kernel"),
            ("case", "Demo", "kernel\rPASS"),
            ("case\rPASS", "Demo\rPASS", "kernel\rPASS"),
        )
        for directory, op_name, test_type in fields:
            for data, status in (
                ("", "FAIL"),
                ("one,FAIL\n", "FAIL"),
                ("one,PASS\n", "PASS"),
            ):
                with (
                    self.subTest(fields=(directory, op_name, test_type), data=data),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    path = root / directory / "results.csv"
                    path.parent.mkdir()
                    path.write_text("case,precision_status\n" + data)
                    summary = root / "kernel_summary.csv"
                    result = self.summarize_report(path, summary, op_name, test_type)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    with summary.open(newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    expected = dict(
                        op_name=op_name,
                        testcase_name="one" if data else op_name,
                        test_type=test_type,
                        result_csv=str(path),
                        status=status,
                    )
                    self.assertEqual(rows, [expected])
                    table = self.cli("print_table", "--log_path", str(root))
                    self.assertEqual(table.returncode, 0, table.stderr)
                    failed = int(status == "FAIL")
                    self.assertIn(f"FAILED: {failed:>3}", table.stdout)
                    rate = "0.00%" if failed else "100.00%"
                    self.assertIn(f"PASS RATE: {rate}", table.stdout)

    def bash_driver(self):
        return r"""
framework_path="$1"; log_path="$2"; ttk_path="$2/ttk"; dotted_line=---
case_path="${CASE_PATH:-}"
print_msg() { printf '%s\n' "$1"; }
print_error() { printf '%s\n' "$1" >&2; }
find_op_code_path() { printf '%s\0' "$1" >> "$log_path/queried_ops"; return 1; }
is_op_in_kernel_dyn_whitelist() { return 1; }
if [[ "$5" == caller-* ]]; then
    declare -A SOC_TO_ST_ARCH=()
    soc_version=Ascend910B
    fixture_type="${5#caller-}"; fixture_result="$4"
    find_op_code_path() { printf '%s\n' /fixture; }
    get_op_type() { printf '%s\n' fixture; }
    get_ops_test_path() { printf '%s\n' /fixture/tests; }
    find_test_cases() { printf '%s:%s\n' "$fixture_type" "$fixture_result"; }
    run_kernel_test() { printf '%s\n' "$fixture_result"; }
    run_aclnn_test() { run_kernel_test; }
    run_e2e_test() { run_kernel_test; }
    run_single_op_test "$3"
    exit $?
fi
if [[ "$5" == both ]]; then
    summarize_op_results "$3" kernel "$4" || exit 1
fi
print_reproduction_commands || exit 1
python3() { printf '%s\0' "$@" >> "$log_path/repro_argv"; }
while IFS= read -r line; do
    if [[ "$line" == cd\ * ]]; then
        eval "$line" || exit 1
    fi
done < "$log_path/repro_commands.txt"
"""

    def bash_consumers(
        self, root, op_name, report, action="both", graph_pc="", case_path=""
    ):
        shell = (ROOT / "scripts/ci/ops_st_test.sh").read_text()
        names = (
            "read_summary_to_file",
            "summarize_op_results",
            "print_reproduction_commands",
            "run_single_op_test",
            "classify_e2e_item",
        )
        definitions = []
        for name in names:
            match = re.search(r"^" + name + r"\(\) \{\n.*?^\}\n", shell, re.M | re.S)
            if match is not None:
                definitions.append(match.group())
        driver = "\n".join(definitions) + self.bash_driver()
        return subprocess.run(
            [
                "bash",
                "-c",
                driver,
                "bash",
                str(ROOT),
                str(root),
                op_name,
                str(report),
                action,
            ],
            capture_output=True,
            timeout=10,
            env={**os.environ, "E2E_GRAPH_PC": graph_pc, "CASE_PATH": str(case_path)},
        )

    def test_actual_writer_to_bash_counts_and_reproduction(self):
        cases = ("Demo", 'Demo,"quoted"\nnext', "Demo\rnext")
        for op_name in cases:
            with self.subTest(op_name=op_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "ttk").mkdir()
                report = root / "input.csv"
                report.write_text(
                    "case,precision_status\npassed_case,PASS\nfailed_case,FAIL\n"
                )
                result = self.bash_consumers(root, op_name, report)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn((op_name + " kernel: 1/2 passed").encode(), result.stdout)
                self.assertEqual(
                    (root / "queried_ops").read_bytes(), op_name.encode() + b"\0"
                )
                args = (root / "repro_argv").read_bytes().split(b"\0")[:-1]
                self.assertEqual(args.count(b"-m"), 1)
                self.assertEqual(args[args.index(b"-o") + 1], str(report).encode())
                self.assertEqual(args[args.index(b"-t") + 1], b"failed_case")
                self.assertNotIn(b"passed_case", args)

    def test_actual_writer_to_bash_preserves_quoted_path_and_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ttk").mkdir()
            report = root / 'case,"quoted"\nnext\rpart' / "results.csv"
            report.parent.mkdir()
            testcase = 'failed,"quoted"\nnext'
            with report.open("w", newline="") as stream:
                csv.writer(stream).writerows(
                    [("case", "precision_status"), (testcase, "FAIL"), ("pass", "PASS")]
                )
            summary = root / "kernel_summary.csv"
            result = self.summarize_report(report, summary)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = self.bash_consumers(root, "Demo", report, action="reproduction")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "queried_ops").read_bytes(), b"Demo\0")
            args = (root / "repro_argv").read_bytes().split(b"\0")[:-1]
            self.assertEqual(args.count(b"-m"), 1)
            self.assertEqual(args[args.index(b"-o") + 1], str(report).encode())
            self.assertEqual(args[args.index(b"-t") + 1], testcase.encode())

    def test_actual_writer_to_nul_protocol_preserves_all_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / 'path,"quoted"\nnext\rpart' / "results.csv"
            report.parent.mkdir()
            testcase = 'case,"quoted"\nnext'
            with report.open("w", newline="") as stream:
                csv.writer(stream).writerows(
                    [("case", "precision_status"), (testcase, "PASS")]
                )
            summary = root / "kernel_summary.csv"
            op_name, test_type = 'Demo,"quoted"\rnext', "kernel\rnext"
            result = self.summarize_report(report, summary, op_name, test_type)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--action",
                    "read_summary",
                    "--summary_file",
                    str(summary),
                ],
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            expected = [op_name, testcase, test_type, str(report), "PASS"]
            self.assertEqual(
                result.stdout, b"\0".join(x.encode() for x in expected) + b"\0"
            )

    def test_real_bash_consumer_rejects_invalid_summary_and_cleans_temp(self):
        invalid = (
            "",
            "wrong,header\n",
            'op_name,testcase_name,test_type,result_csv,status\n"open',
            "op_name,testcase_name,test_type,result_csv,status\nDemo,one,kernel,file,PASS\0\n",
        )
        for content in invalid:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / "ttk").mkdir()
                (root / "kernel_summary.csv").write_text(content)
                result = self.bash_consumers(
                    root, "Demo", root / "unused.csv", action="reproduction"
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b"Failed to read summary", result.stderr)
                self.assertFalse(list(root.glob(".parsed_summary.*")))
                self.assertFalse((root / "repro_argv").exists())

    def test_csv_reader_failure_reaches_actual_single_op_caller(self):
        for kind in ("kernel", "aclnn", "e2e"):
            for invalid in (False, True):
                with (
                    self.subTest(kind=kind, invalid=invalid),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    (root / "ttk").mkdir()
                    report = root / "input.csv"
                    report.write_text("case,precision_status\none,PASS\n")
                    if invalid:
                        (root / (kind + "_summary.csv")).write_text("wrong,header\n")
                    result = self.bash_consumers(
                        root, "Demo", report, action="caller-" + kind
                    )
                    self.assertEqual(result.returncode, int(invalid), result.stderr)
                    self.assertFalse(list(root.glob(".parsed_summary.*")))

    def test_reproduction_preserves_master_graph_mode_and_case_path(self):
        for suffix, flag in (("graph", b"-c"), ("dyngraph", b"-d"), ("eager", None)):
            for graph_pc in ("", "3"):
                with (
                    self.subTest(suffix=suffix, graph_pc=graph_pc),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    (root / "ttk").mkdir()
                    cases = root / "cases"
                    cases.mkdir()
                    input_csv = cases / ("table_" + suffix + ".csv")
                    input_csv.write_text("fixture\n")
                    report = root / ("table_" + suffix + "_result.csv")
                    report.write_text("case,precision_status\none,FAIL\n")
                    result = self.summarize_report(
                        report, root / "e2e_summary.csv", test_type="e2e"
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    result = self.bash_consumers(
                        root,
                        "Demo",
                        report,
                        action="reproduction",
                        graph_pc=graph_pc,
                        case_path=cases,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    args = (root / "repro_argv").read_bytes().split(b"\0")[:-1]
                    self.assertEqual(
                        args[args.index(b"-i") + 1], str(input_csv).encode()
                    )
                    self.assertEqual(
                        [x for x in args if x in (b"-c", b"-d")], [flag] if flag else []
                    )
                    expected = (
                        [b"--pc=16"]
                        if flag is None
                        else ([b"--pc=3"] if graph_pc else [])
                    )
                    self.assertEqual(
                        [x for x in args if x.startswith(b"--pc=")], expected
                    )


if __name__ == "__main__":
    unittest.main()
