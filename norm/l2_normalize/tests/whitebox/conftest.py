#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


from __future__ import annotations

import json
import time
from pathlib import Path

WHITEBOX_DIR = Path(__file__).resolve().parent
RESULTS_DIR = WHITEBOX_DIR / "results"
OPERATOR_DIR = WHITEBOX_DIR.parents[1]
REPORTS_DIR = OPERATOR_DIR / "tests" / "reports"

_ROUTE = (
    "st_cpp"  # 结构层（host tiling 判定复刻）+ kernel 级抽样（cannsim 直调 C++ 通路）
)

_collected_ids: list[str] = []
_nodeid_to_case: dict[str, str] = {}
_results: dict[str, dict] = {}


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def pytest_sessionstart(session):
    # 每次会话重置抽样/域分类留痕文件（本会话将重新真实执行并追加）
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("kernel_sample_results.jsonl", "domain_classification.jsonl"):
        p = RESULTS_DIR / name
        if p.is_file():
            p.unlink()


def pytest_collection_finish(session):
    for item in session.items:
        callspec = getattr(item, "callspec", None)
        if callspec is None or "case_id" not in callspec.params:
            continue
        case_id = str(callspec.params["case_id"])
        _collected_ids.append(case_id)
        _nodeid_to_case[item.nodeid] = case_id


def pytest_runtest_logreport(report):
    case_id = _nodeid_to_case.get(report.nodeid)
    if case_id is None:
        return
    if report.when == "setup":
        if report.failed:
            _results[case_id] = {"status": "failed", "phase": "setup"}
        elif report.skipped:
            _results[case_id] = {"status": "skipped", "phase": "setup"}
        return
    if report.when == "call":
        _results[case_id] = {
            "status": str(report.outcome),
            "phase": "call",
            "duration_s": round(float(report.duration), 6),
        }
        return
    if report.when == "teardown" and report.failed:
        _results[case_id] = {"status": "failed", "phase": "teardown"}


def pytest_sessionfinish(session, exitstatus):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
    collected = list(_collected_ids)

    _write_json(
        RESULTS_DIR / "pytest_collect.json",
        {
            "operator": "l2_normalize",
            "generated_by": "conftest.py pytest_collection_finish（真实 pytest 收集转写）",
            "generated_at": stamp,
            "count": len(collected),
            "collected_case_ids": collected,
        },
    )

    pytest_entries = [
        {
            "case_id": case_id,
            "status": entry["status"],
            "route": _ROUTE,
            "duration_s": entry.get("duration_s"),
        }
        for case_id, entry in _results.items()
    ]
    pytest_passed = sum(1 for e in pytest_entries if e["status"] == "passed")
    _write_json(
        RESULTS_DIR / "pytest_result.json",
        {
            "operator": "l2_normalize",
            "generated_by": "conftest.py pytest_runtest_logreport（真实 pytest 执行结果转写）",
            "generated_at": stamp,
            "results": pytest_entries,
            "summary": {
                "total": len(pytest_entries),
                "passed": pytest_passed,
                "failed": len(pytest_entries) - pytest_passed,
            },
        },
    )

    st_entries = [
        {
            "case_id": case_id,
            "route": _ROUTE,
            "status": entry["status"],
            "evidence": (
                "结构层（host tiling 判定复刻 + 值域构造 + FP64 golden 域分类）"
                "+ kernel 级抽样（tests/st/direct_invoke cannsim，见 kernel_sample_results.jsonl）"
            ),
        }
        for case_id, entry in _results.items()
    ]
    _write_json(
        RESULTS_DIR / "st_result.json",
        {
            "operator": "l2_normalize",
            "generated_by": "conftest.py pytest_sessionfinish（真实 pytest 执行结果转写，禁止无执行直写 passed）",
            "generated_at": stamp,
            "results": st_entries,
            "summary": {
                "total": len(st_entries),
                "passed": pytest_passed,
                "failed": len(st_entries) - pytest_passed,
            },
        },
    )

    # ---- 证据索引：status 由真实结果推导 ----
    try:
        mapped = json.loads(
            (WHITEBOX_DIR / "S5_mapped_cases_high.json").read_text(encoding="utf-8")
        )
        enabled = {
            c["case_id"] for c in mapped["cases"] if c.get("enabled", True) is not False
        }
    except (OSError, json.JSONDecodeError):
        enabled = set()
    collected_set = set(collected)
    result_set = set(_results)
    all_passed = bool(_results) and all(
        e["status"] == "passed" for e in _results.values()
    )
    status = (
        "passed"
        if (
            int(exitstatus) == 0
            and all_passed
            and enabled
            and collected_set == enabled
            and result_set == enabled
        )
        else "failed"
    )

    whitebox_summary = {
        "enabled": len(enabled),
        "passed": len(
            [c for c in enabled if _results.get(c, {}).get("status") == "passed"]
        ),
        "failed": len(
            [c for c in enabled if c in _results and _results[c]["status"] != "passed"]
        ),
        "missing": len([c for c in enabled if c not in _results]),
        "st_passed": len(
            [c for c in enabled if _results.get(c, {}).get("status") == "passed"]
        ),
        "st_failed": len(
            [c for c in enabled if c in _results and _results[c]["status"] != "passed"]
        ),
        "st_missing": len([c for c in enabled if c not in _results]),
        "collected": len(collected_set),
        "pytest_passed": len(
            [c for c in enabled if _results.get(c, {}).get("status") == "passed"]
        ),
        "pytest_failed": len(
            [c for c in enabled if c in _results and _results[c]["status"] != "passed"]
        ),
        "pytest_missing": len([c for c in enabled if c not in _results]),
    }

    evidence_paths = [
        {"path": "tests/st/case_manifest.json", "kind": "blackbox-case-manifest"},
        {
            "path": "tests/st/results/st_real_result.json",
            "kind": "blackbox-real-result",
            "note": "C 任务（黑盒 real）交付物，路径占位登记",
        },
        {
            "path": "tests/whitebox/WORKFLOW_PROVENANCE.json",
            "kind": "whitebox-provenance",
        },
        {"path": "tests/whitebox/S2P2_param_def.json", "kind": "whitebox-param-def"},
        {
            "path": "tests/whitebox/S5_mapped_cases_low.json",
            "kind": "whitebox-mapped-low",
        },
        {
            "path": "tests/whitebox/S5_mapped_cases_high.json",
            "kind": "whitebox-mapped-high",
        },
        {
            "path": "tests/whitebox/S6_tilingkey_coverage.json",
            "kind": "whitebox-tilingkey-coverage",
        },
        {
            "path": "tests/whitebox/results/pytest_collect.json",
            "kind": "whitebox-pytest-collect",
        },
        {
            "path": "tests/whitebox/results/pytest_result.json",
            "kind": "whitebox-pytest-result",
        },
        {"path": "tests/whitebox/results/st_result.json", "kind": "whitebox-st-result"},
        {
            "path": "tests/whitebox/results/kernel_sample_results.jsonl",
            "kind": "whitebox-kernel-sample",
        },
        {
            "path": "tests/whitebox/results/domain_classification.jsonl",
            "kind": "whitebox-domain-classification",
        },
        {
            "path": "tests/whitebox/S6_test_l2_normalize.py",
            "kind": "whitebox-pytest-suite",
        },
        {"path": "tests/whitebox/S6_cannsim_sampler.py", "kind": "whitebox-sampler"},
        {
            "path": "tests/whitebox/S6_pytest_execution.log",
            "kind": "whitebox-execution-log",
        },
        {
            "path": "tests/whitebox/S6_contract_builder.py",
            "kind": "whitebox-contract-builder",
        },
        {"path": "tests/ut/test-report.json", "kind": "ut-report"},
    ]
    _write_json(
        REPORTS_DIR / "evidence_index.json",
        {
            "operator": "l2_normalize",
            "status": status,
            "generated_by": "tests/whitebox/conftest.py pytest_sessionfinish（真实 pytest 执行结果转写）",
            "generated_at": stamp,
            "pytest_exitstatus": int(exitstatus),
            "evidence_paths": evidence_paths,
            "summary": {
                "whitebox": whitebox_summary,
                "blackbox": {},
            },
        },
    )
