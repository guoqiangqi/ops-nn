#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""No NPU required: execute failure-classification and runner stop contracts."""
import ast
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

TESTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TESTS))
from device_health import (DEVICE_FAILURE_EXIT, DevicePreflightError, is_device_failure,
                           preflight_device, report_device_failure)


class DeviceHealthTests(unittest.TestCase):
    def test_device_codes_not_numerical_or_frontend_errors(self):
        for text in ("error code is 507015", "status=507033", "E39004", "aicore exception"):
            self.assertTrue(is_device_failure(RuntimeError(text)))
        for text in ("FP8 bad=32", "status=161002", "shape mismatch", "no torch_npu"):
            self.assertFalse(is_device_failure(RuntimeError(text)))

    def test_probe_really_allocates_copies_and_synchronizes(self):
        calls = []
        class Probe:
            def to(self, device):
                calls.append(("to", device))
                return self
            def cpu(self):
                calls.append("cpu")
                return self
            def tolist(self):
                return [17, 93]
        def tensor(data, dtype):
            calls.append(("tensor", data, dtype))
            return Probe()
        fake = SimpleNamespace(int32="i32", tensor=tensor, npu=SimpleNamespace(
            set_device=lambda device: calls.append(("set_device", device)),
            synchronize=lambda: calls.append("sync")))
        with redirect_stdout(io.StringIO()):
            preflight_device(fake, 3)
        self.assertEqual(calls, [("set_device", 3), ("tensor", [17, 93], "i32"),
                                 ("to", "npu:3"), "sync", "cpu"])

    def test_failed_init_never_allocates_or_launches(self):
        def fail(device):
            raise RuntimeError("507033 AICPU_Scheduler_Init_Failed")
        fake = SimpleNamespace(npu=SimpleNamespace(set_device=fail))
        with redirect_stdout(io.StringIO()), self.assertRaises(DevicePreflightError) as error:
            preflight_device(fake)
        self.assertIn("BEFORE custom operators", str(error.exception))
        self.assertTrue(is_device_failure(error.exception))

    def run_isolated(self, statuses):
        path = TESTS / "st/test_grouped_matmul_situ_quant_precision.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_isolated_cases")
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=statuses[len(calls) - 1])
        ns = {"sys": sys, "Path": Path, "__file__": str(path),
              "subprocess": SimpleNamespace(run=run), "DEVICE_FAILURE_EXIT": DEVICE_FAILURE_EXIT,
              "report_device_failure": report_device_failure}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
        with redirect_stdout(io.StringIO()):
            code = ns["run_isolated_cases"]([("first",), ("second",)], False, 1, 1)
        return code, calls

    def test_parent_stops_after_device_failure(self):
        for status in (DEVICE_FAILURE_EXIT, -11, 139):
            code, calls = self.run_isolated([status])
            self.assertEqual(code, DEVICE_FAILURE_EXIT)
            self.assertEqual(len(calls), 1)

    def test_parent_can_continue_after_numerical_failure(self):
        code, calls = self.run_isolated([1, 0])
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 2)

    def run_wrapper(self, example_marker, suite_status):
        with tempfile.TemporaryDirectory(prefix="gmsq_runner_") as directory:
            temp = Path(directory)
            env_file = temp / "vendor/vendors/custom_nn/bin/set_env.bash"
            env_file.parent.mkdir(parents=True)
            env_file.write_text("# test vendor environment\n", encoding="utf-8")
            bin_dir = temp / "bin"
            bin_dir.mkdir()
            fake_bash = bin_dir / "bash"
            fake_bash.write_text(
                '#!/bin/bash\necho "BUILD $*" >> "$GMSQ_TEST_LOG"\n'
                'if [[ "$*" == *"--run_example"* ]]; then\n'
                + ("echo '[EXAMPLE] fused stream synchronized successfully'\n" if example_marker else
                   "echo 'Run example Options: (usage only)'\n") + 'fi\nexit 0\n', encoding="utf-8")
            fake_python = bin_dir / "python3"
            fake_python.write_text(
                '#!/bin/bash\necho "PYTHON $*" >> "$GMSQ_TEST_LOG"\n'
                'if [[ "$*" == *"--suite all"* ]]; then\n'
                f'exit {suite_status}\nfi\nexit 0\n', encoding="utf-8")
            fake_bash.chmod(0o700)
            fake_python.chmod(0o700)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", GMSQ_TEST_LOG=str(temp / "calls"))
            result = subprocess.run(["/bin/bash", str(TESTS / "st/verify_installed_arch35.sh"),
                                     str(temp / "vendor"), str(temp / "logs")],
                                    env=env, capture_output=True, text=True, check=False)
            return result, (temp / "calls").read_text(encoding="utf-8")

    def test_usage_exit_zero_is_not_a_pass(self):
        result, calls = self.run_wrapper(False, 0)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no successful example stream synchronization", result.stderr)
        self.assertNotIn("--suite all", calls)
        self.assertNotIn("benchmark_cann92", calls)

    def test_suite_device_fault_prevents_perf(self):
        result, calls = self.run_wrapper(True, DEVICE_FAILURE_EXIT)
        self.assertEqual(result.returncode, DEVICE_FAILURE_EXIT)
        self.assertNotIn("benchmark_cann92", calls)
        self.assertNotIn("PASS: host UT", result.stdout)

    def test_all_success_reaches_perf_and_pass(self):
        result, calls = self.run_wrapper(True, 0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls.count("benchmark_cann92"), 2)
        self.assertIn("PASS: host UT", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
