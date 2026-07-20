"""conftest.py — pytest 插件入口（注册命令行选项）

`pytest_addoption` 是 conftest 级别 hook，必须在 pytest 解析命令行参数之前注册，
因此只能放在 conftest.py，不能放在测试模块中。
"""
import pytest


def pytest_addoption(parser):
    parser.addoption("--cases-file", default="S5_mapped_cases_low.json")
