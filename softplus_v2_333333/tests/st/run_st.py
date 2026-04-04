#!/usr/bin/env python3
"""
SoftplusV2 ST Test Runner

Usage:
    # Iteration 1: CPU golden self-test (fp32 basic shapes)
    python run_st.py --iteration 1 --run-mode cpu

    # Iteration 1: NPU execution
    python run_st.py --iteration 1 --run-mode npu

    # Full L0 test (all dtypes)
    python run_st.py --iteration 3 --run-mode cpu --case-level L0

    # Verbose mode with detailed output
    python run_st.py --iteration 1 --run-mode cpu -v
"""
import argparse
import os
import sys
import subprocess


def main():
    parser = argparse.ArgumentParser(description="SoftplusV2 ST Test Runner")
    parser.add_argument(
        "--iteration",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="Iteration number (default: 1)",
    )
    parser.add_argument(
        "--run-mode",
        type=str,
        default="cpu",
        choices=["cpu", "npu"],
        help="Run mode (default: cpu)",
    )
    parser.add_argument(
        "--case-level",
        type=str,
        default="L0",
        choices=["L0", "L1", "ALL"],
        help="Test case level (default: L0)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default=None,
        help="Directory for test reports",
    )

    args = parser.parse_args()

    # Build pytest command
    test_dir = os.path.dirname(os.path.abspath(__file__))
    test_file = os.path.join(test_dir, "test_softplus_v2_st.py")

    cmd = [
        sys.executable, "-m", "pytest",
        test_file,
        f"--iteration={args.iteration}",
        f"--run-mode={args.run_mode}",
        f"--case-level={args.case_level}",
    ]

    if args.verbose:
        cmd.append("-v")

    # Add JUnit XML report
    if args.report_dir:
        os.makedirs(args.report_dir, exist_ok=True)
        report_path = os.path.join(
            args.report_dir,
            f"st_iter{args.iteration}_{args.run_mode}_report.xml"
        )
        cmd.append(f"--junitxml={report_path}")

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=test_dir)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
