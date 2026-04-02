"""
SoftplusV2 ST Test Configuration
Provides fixtures and common utilities for ST testing.
"""
import pytest


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--iteration",
        action="store",
        default="1",
        choices=["1", "2", "3"],
        help="Iteration number: 1=skeleton(fp32), 2=multi-shape, 3=full coverage",
    )
    parser.addoption(
        "--run-mode",
        action="store",
        default="cpu",
        choices=["cpu", "npu"],
        help="Run mode: cpu for golden-only self-test, npu for on-device testing",
    )
    parser.addoption(
        "--case-level",
        action="store",
        default="L0",
        choices=["L0", "L1", "ALL"],
        help="Test case level: L0=gate cases, L1=functional cases, ALL=both",
    )


@pytest.fixture
def iteration(request):
    return int(request.config.getoption("--iteration"))


@pytest.fixture
def run_mode(request):
    return request.config.getoption("--run-mode")


@pytest.fixture
def case_level(request):
    return request.config.getoption("--case-level")
