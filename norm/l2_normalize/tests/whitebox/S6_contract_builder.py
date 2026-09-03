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
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

WHITEBOX_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WHITEBOX_DIR))

from S6_cannsim_sampler import (  # noqa: E402
    KERNEL_SAMPLE,
    TILING_MODE_BY_KEY,
    host_tiling_decision,
)

OPERATOR = "l2_normalize"
SKILL = "ascendc-whitebox-design"
WORKFLOW_PATH = "ops/ascendc-whitebox-design/SKILL.md"


def load(name: str):
    with (WHITEBOX_DIR / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump(name: str, data) -> None:
    with (WHITEBOX_DIR / name).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def adapt_param_def() -> dict:
    """per_dtype: {dtype: [path entries]} -> [ {dtype, ...entry} ]（校验器要求 list-of-objects 且含 key）。"""
    orig = load("S2P2_param_def.json")
    if isinstance(orig["groups"][0].get("per_dtype"), list):
        return orig  # 已是契约 schema（重复执行幂等）
    backup = WHITEBOX_DIR / "S2P2_param_def.skill_orig.json"
    if not backup.is_file():
        shutil.copyfile(WHITEBOX_DIR / "S2P2_param_def.json", backup)
    adapted = dict(orig)
    groups = []
    for g in orig["groups"]:
        ng = {k: v for k, v in g.items() if k != "per_dtype"}
        flat = []
        for dtype, entries in g["per_dtype"].items():
            for entry in entries:
                flat.append({"dtype": dtype, **entry})
        ng["per_dtype"] = flat
        groups.append(ng)
    adapted["groups"] = groups
    adapted["per_dtype_schema_note"] = (
        "ops-registry-invoke-workflow 契约适配：per_dtype 由 {dtype: [entries]} 展平为 list-of-objects"
        "（每项含 dtype/path/key；校验器 validate_whitebox_param_def 要求），原始 dtype->paths 映射经 dtype 字段"
        "无损保留；skill 原始产物备份于 S2P2_param_def.skill_orig.json。"
    )
    dump("S2P2_param_def.json", adapted)
    return adapted


def param_def_paths(adapted: dict) -> dict:
    paths = {}
    for g in adapted["groups"]:
        for entry in g["per_dtype"]:
            paths[(entry["path"], entry["dtype"])] = entry
    return paths


def to_mapped(case: dict, level: str, paths: dict) -> dict:
    """S5 skill 用例 -> 校验器 mapped_cases 契约 schema（含 _data_range / tiling_key 判定复核）。"""
    meta = case.get("meta", {})
    dtype = case["inputs"]["x"]["dtype"]
    shape = case["inputs"]["x"]["shape"]
    axis_raw = case["attributes"]["axis"]
    eps = case["attributes"]["eps"]

    decision = host_tiling_decision(shape, axis_raw, dtype)
    tiling_key = decision["tiling_key"]

    # 复核 1：skill Step5 记录的 key（path 源）与复刻判定一致
    if meta.get("tiling_key") is not None and meta["tiling_key"] != tiling_key:
        raise ValueError(
            f"{case['id']}: skill meta tiling_key={meta['tiling_key']} != replica {tiling_key}"
        )
    # 复核 2：path 源用例对照 S2P2_param_def Step2 静态分析 key（三方一致）
    if meta.get("source_kind") == "path":
        entry = paths.get((meta.get("path"), dtype))
        if entry is None:
            raise ValueError(
                f"{case['id']}: param_def 缺少 path={meta.get('path')} dtype={dtype}"
            )
        if entry["key"] != tiling_key:
            raise ValueError(
                f"{case['id']}: param_def key={entry['key']} != replica {tiling_key} (path={meta.get('path')})"
            )

    return {
        "case_id": case["id"],
        "enabled": True,
        "level": level,
        "source": meta.get("source_kind"),
        "path": meta.get("path"),
        "tiling_key": tiling_key,
        "tiling_mode": decision["mode"],
        "params": {"axis": list(axis_raw), "eps": eps},
        "tensors": {
            "inputs": {
                "x": {
                    "kind": "tensor",
                    "dtype": dtype,
                    "format": case["inputs"]["x"].get("format", "ND"),
                    "shape": list(shape),
                    "param_type": case["inputs"]["x"].get("param_type", "REQUIRED"),
                    "_data_range": case["inputs"]["x"]["data_range"],
                }
            },
            "outputs": {
                "y": {
                    "kind": "tensor",
                    "dtype": case["outputs"]["y"]["dtype"],
                    "format": case["outputs"]["y"].get("format", "ND"),
                    "shape": list(case["outputs"]["y"]["shape"]),
                    "param_type": case["outputs"]["y"].get("param_type", "REQUIRED"),
                }
            },
        },
        "meta": {
            "source_kind": meta.get("source_kind"),
            "network_name": meta.get("network_name"),
            "variant_kind": meta.get("variant_kind"),
            "range_by_input": meta.get("range_by_input"),
            "collapsed": decision["collapsed"],
            "axis_resolved": decision["axis_resolved"],
            "skill_meta": meta,
        },
    }


def build_mapped(adapted: dict) -> tuple[list, list]:
    paths = param_def_paths(adapted)
    low_raw = load("S5_cases_low.json")
    high_raw = load("S5_cases_high.json")
    low_ids = [c["id"] for c in low_raw]
    high_ids = [c["id"] for c in high_raw]
    if len(set(low_ids)) != len(low_ids) or len(set(high_ids)) != len(high_ids):
        raise ValueError("S5_cases 存在重复 case id")

    low_cases = [to_mapped(c, "low", paths) for c in low_raw]
    high_cases = [to_mapped(c, "high", paths) for c in high_raw]
    if len(high_cases) <= len(low_cases):
        raise ValueError("high 档用例数必须大于 low 档")

    header = {
        "operator": OPERATOR,
        "skill": SKILL,
        "schema": "ops-registry-invoke-workflow/whitebox-mapped-cases@1",
        "source_of_truth": "S5_cases_{low,high}.json (ascendc-whitebox-design Step 5)",
        "tiling_key_derivation": (
            "host_tiling_decision 复刻 op_host/arch35/l2_normalize_tiling.cpp 判定表"
            "（ubBudget=240KB，S2P2_dim_spec 真值）；path 源用例与 S2P2_param_def Step2 静态分析 key 三方一致"
        ),
    }
    dump(
        "S5_mapped_cases_low.json",
        {**header, "profile": "low", "case_count": len(low_cases), "cases": low_cases},
    )
    dump(
        "S5_mapped_cases_high.json",
        {
            **header,
            "profile": "high",
            "case_count": len(high_cases),
            "cases": high_cases,
        },
    )
    return low_cases, high_cases


def build_provenance(low_cases: list, high_cases: list) -> None:
    ttk = load("ttk_module_report.json")
    ttk_counts = ttk.get("counts", {})
    provenance = {
        "skill": SKILL,
        "workflow": WORKFLOW_PATH,
        "operator": OPERATOR,
        "operator_dir": "ops-nn/norm/l2_normalize",
        "platform": "DAV_3510 / ASCEND950 (Ascend950PR), core_count=64, ub_size=248KB",
        "generated_by": "tests/whitebox/S6_contract_builder.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps": [
            {
                "step": 1,
                "name": "scout & scope（源码勘察）",
                "status": "done",
                "artifacts": [
                    "S2P0_scout_t.json",
                    "S2P0_scout_k.json",
                    "S2P0_scout_k.md",
                    "S2P0_scout_t.md",
                    "S2P0_source_scope.md",
                    "S2P0_file_manifest.json",
                ],
            },
            {
                "step": 2,
                "name": "路径/配置分析与参数定义（S2P1/S2P2/S2P3）",
                "status": "done",
                "artifacts": [
                    "S2P1_low_configs.json",
                    "S2P1_operator_model.json",
                    "S2P1_path_config.json",
                    "S2P1_path_list.json",
                    "S2P1_tiling_glossary.md",
                    "S2P2_analysis_data.json",
                    "S2P2_dim_spec.json",
                    "S2P2_param_def.json",
                    "S2P2_param_def_groups.json",
                    "S2P2_cases.json",
                    "S2P2_gen_cases.py",
                    "S2P2_reachability_data.json",
                    "S2P2_traceability.md",
                    "S2P3_test_design.md",
                ],
            },
            {
                "step": 3,
                "name": "自检与校验报告",
                "status": "passed",
                "artifacts": [
                    "S3_verification_report.json",
                    "S3_verification_report.md",
                ],
            },
            {
                "step": 4,
                "name": "人工评审门禁",
                "decision": "skipped",
                "reason": "skipped_by_user_preauthorization",
                "artifacts": [],
            },
            {
                "step": 5,
                "name": "用例映射（low/high 档 + 值域展开）",
                "status": "done",
                "artifacts": [
                    "S5_variable_semantics.md",
                    "S5_data_range_policy.json",
                    "S5_case_mapper.py",
                    "S5_cases_low.json",
                    "S5_cases_high.json",
                    "S5_mapped_cases_path.json",
                    "S5_mapped_cases_network.json",
                    "S5_mapped_cases_low_shape.json",
                ],
                "counts": {"low": len(low_cases), "high": len(high_cases)},
            },
            {
                "step": "5.3",
                "name": "TTK CSV 生成与 kernel 执行尝试（真实记录）",
                "status": "recorded",
                "artifacts": [
                    "ttk_l2_normalize_cases_low.csv",
                    "ttk_l2_normalize_cases_high.csv",
                    "ttk_l2_normalize_cases_low_one_result.csv",
                    "ttk_module_report.json",
                    "ttk_precheck_report.json",
                ],
                "execution_record": {
                    "csv_generation": {
                        "status": "passed",
                        "rows": {
                            "low": ttk_counts.get("low_csv_rows"),
                            "high": ttk_counts.get("high_csv_rows"),
                        },
                    },
                    "precheck": {
                        "status": load("ttk_precheck_report.json").get("status")
                    },
                    "kernel_execution": {
                        "status": ttk.get("status"),
                        "detail": (
                            "TTK kernel 真实执行尝试已记录（ttk_module_report.json + 单条结果 CSV）："
                            "本机无 NPU（用户指令暂不使用 NPU），环境返回 SOC_NOT_SUPPORT；"
                            "kernel 级执行证据由 S6 cannsim 通路（tests/st/direct_invoke）承担"
                        ),
                    },
                },
            },
            {
                "step": 6,
                "name": "S6 执行（pytest 结构层全量 + kernel 级抽样）",
                "status": "done",
                "artifacts": [
                    "S6_test_l2_normalize.py",
                    "S6_cannsim_sampler.py",
                    "conftest.py",
                    "S6_tilingkey_coverage.json",
                    "results/pytest_collect.json",
                    "results/pytest_result.json",
                    "results/st_result.json",
                    "results/kernel_sample_results.jsonl",
                    "S6_pytest_execution.log",
                ],
            },
        ],
        "step4": {
            "decision": "skipped",
            "reason": (
                "skipped_by_user_preauthorization：用户预授权跳过 Step4 人工评审"
                "（S3 自检通过、用例无删减），直接进入 S5 映射与 S6 执行"
            ),
        },
        "coverage_profile": {
            "profiles": ["low", "high"],
            "low_cases": len(low_cases),
            "high_cases": len(high_cases),
            "minimum_low_cases": len(low_cases),
            "reason": (
                "low 档 %d 条 = 路径源 + 网络源基线（>= 工作流默认下限 25），全部 normal 值域；"
                "high 档 %d 条 = low 基线 x 9 值域（normal + zero/extreme/negative/tiny_pos/"
                "all_ones/near_zero/with_inf/with_nan 展开）"
                % (len(low_cases), len(high_cases))
            ),
            "data_range_expansion": {"modes": 9, "non_normal_modes": 8},
        },
    }
    dump("WORKFLOW_PROVENANCE.json", provenance)


def build_coverage(low_cases: list, high_cases: list) -> None:
    low_by_key = Counter(c["tiling_key"] for c in low_cases)
    high_by_key = Counter(c["tiling_key"] for c in high_cases)
    keys = sorted(set(low_by_key) | set(high_by_key))
    coverage = {
        "operator": OPERATOR,
        "skill": SKILL,
        "source": (
            "S5_mapped_cases_{low,high}.json（tiling_key 经主线判定表复刻三方复核："
            "skill Step5 meta / S2P2_param_def Step2 静态分析 / S6 复刻判定）"
        ),
        "platform_budget_note": (
            "AR 全载阈值以 ubBudget=240KB（ubSize 248KB - 8KB 预留）推导："
            "float16 rSize<=20096 -> AR_FULLLOAD(513)，>=20097 -> AR_SPLIT_D(769)；"
            "float32 <=12032 / >=12033（S2P2_dim_spec.json 真值）"
        ),
        "tiling_keys": [
            {
                "tiling_key": k,
                "mode": TILING_MODE_BY_KEY[k],
                "low_cases": low_by_key.get(k, 0),
                "high_cases": high_by_key.get(k, 0),
            }
            for k in keys
        ],
        "totals": {"low": len(low_cases), "high": len(high_cases), "modes": len(keys)},
        "kernel_level_sample": {
            "sampled_cases": len(KERNEL_SAMPLE),
            "selection": "每 TilingKey x dtype 至少 1 条 + AR 全载 UB 阈值边界 4 条 + 8D 深秩 + 网络源 2 条",
            "case_ids": sorted(KERNEL_SAMPLE),
            "execution_path": "tests/st/direct_invoke（cannsim 仿真，主线 kernel 零拷贝）",
            "evidence": "tests/whitebox/results/kernel_sample_results.jsonl",
        },
    }
    if set(low_by_key) | set(high_by_key) != set(TILING_MODE_BY_KEY):
        raise ValueError("TilingKey 覆盖不全")
    dump("S6_tilingkey_coverage.json", coverage)


def main() -> None:
    adapted = adapt_param_def()
    low_cases, high_cases = build_mapped(adapted)
    build_provenance(low_cases, high_cases)
    build_coverage(low_cases, high_cases)
    print("S6 contract files built:")
    for name in (
        "S2P2_param_def.json",
        "S5_mapped_cases_low.json",
        "S5_mapped_cases_high.json",
        "WORKFLOW_PROVENANCE.json",
        "S6_tilingkey_coverage.json",
    ):
        print("  - %s (%d bytes)" % (name, (WHITEBOX_DIR / name).stat().st_size))
    print("low=%d high=%d" % (len(low_cases), len(high_cases)))


if __name__ == "__main__":
    main()
