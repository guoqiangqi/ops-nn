"""conftest.py — pytest 插件入口（注册命令行选项）"""
import pytest


def pytest_addoption(parser):
    parser.addoption("--cases-file", default="S5_mapped_cases_low.json")
