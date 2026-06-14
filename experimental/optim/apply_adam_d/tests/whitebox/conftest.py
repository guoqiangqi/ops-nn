#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
"""pytest 配置：--cases-file 切换数据源；session 级一次性 kernel 直调真机执行；
落盘 results/pytest_collect.json + results/pytest_result.json（来自真实 pytest 执行结果）。"""
import json
import os

import pytest

import wb_runtime as wb

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
DEFAULT_CASES = os.path.join(HERE, "S5_mapped_cases_high.json")

_OUTCOMES = {}  # case_id -> status (passed/failed/xfailed/skipped/error)
_COLLECTED = []  # collected case ids（顺序）


def pytest_addoption(parser):
    parser.addoption("--cases-file", action="store", default=DEFAULT_CASES,
                     help="S5_mapped_cases_low.json / S5_mapped_cases_high.json")


def _cases_file(config):
    cf = config.getoption("--cases-file")
    if not os.path.isabs(cf):
        cf = os.path.join(HERE, cf)
    return cf


def _load(config):
    return wb.load_cases(_cases_file(config))


def pytest_generate_tests(metafunc):
    if "case" in metafunc.fixturenames:
        cases = _load(metafunc.config)
        metafunc.parametrize("case", cases, ids=[c["id"] for c in cases])


@pytest.fixture(scope="session", autouse=True)
def _npu_execute(request):
    """session 级：逐 case 生成输入+golden，并经 kernel 直调 <<<>>> 在真实 NPU 执行一次。"""
    cases = _load(request.config)
    wb.gen_all(cases)
    rc, log = wb.run_npu()
    tail = log.strip().splitlines()[-1] if log.strip() else ""
    print(f"\n[conftest] NPU kernel-direct-call rc={rc} :: {tail}")
    if rc != 0:
        pytest.skip("NPU kernel-direct-call runner returncode != 0", allow_module_level=True)
    yield


def _cid_from_nodeid(nodeid):
    if "[" in nodeid and nodeid.endswith("]"):
        return nodeid[nodeid.index("[") + 1:-1]
    return nodeid


def pytest_runtest_logreport(report):
    if report.when != "call":
        # setup 阶段 skip/error 也记录
        if report.when == "setup" and report.outcome in ("skipped", "failed"):
            _OUTCOMES.setdefault(_cid_from_nodeid(report.nodeid), report.outcome)
        return
    cid = _cid_from_nodeid(report.nodeid)
    if hasattr(report, "wasxfail"):
        _OUTCOMES[cid] = "xfailed"
    else:
        _OUTCOMES[cid] = report.outcome


def pytest_collection_modifyitems(session, config, items):
    for it in items:
        _COLLECTED.append(_cid_from_nodeid(it.nodeid))


def pytest_sessionfinish(session, exitstatus):
    os.makedirs(RESULTS, exist_ok=True)
    cases_file = os.path.basename(_cases_file(session.config))
    # pytest_collect.json
    with open(os.path.join(RESULTS, "pytest_collect.json"), "w") as f:
        json.dump({"cases_file": cases_file, "count": len(_COLLECTED),
                   "collected": _COLLECTED}, f, ensure_ascii=False, indent=2)
    # pytest_result.json（仅在实际执行了用例时落盘，避免 --collect-only 覆盖）
    if _OUTCOMES:
        results = [{"case_id": cid, "status": st} for cid, st in _OUTCOMES.items()]
        passed = sum(1 for r in results if r["status"] in ("passed", "xfailed"))
        failed = sum(1 for r in results if r["status"] in ("failed", "error"))
        skipped = sum(1 for r in results if r["status"] == "skipped")
        with open(os.path.join(RESULTS, "pytest_result.json"), "w") as f:
            json.dump({
                "status": "passed" if failed == 0 and skipped == 0 else "failed",
                "operator": "ApplyAdamD",
                "run_env": "NPU (Atlas 910B3)",
                "route": "st_real (kernel direct-call <<<>>>)",
                "cases_file": cases_file,
                "tolerance_source": "spec.yaml numerical_tolerance.per_dtype (max_relative)",
                "summary": {"total": len(results), "passed": passed,
                            "failed": failed, "skipped": skipped},
                "results": results,
            }, f, ensure_ascii=False, indent=2)
