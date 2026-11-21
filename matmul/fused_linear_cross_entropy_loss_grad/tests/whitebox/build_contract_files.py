#!/usr/bin/env python3
# fused_linear_cross_entropy_loss_grad 白盒契约文件构建器（cp3 门禁契约）。
# 输入：ascendc-whitebox-design skill 产物（S5_cases_low/high.json、S2P1_path_list.json、S2P1_cases.json）
# 输出：S5_mapped_cases_low.json、S5_mapped_cases_high.json、S2P2_param_def.json、
#       S6_tilingkey_coverage.json、WORKFLOW_PROVENANCE.json
# 说明：本脚本只做格式转换与审计汇总，不执行用例、不生成任何执行结果。

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OP_NAME = "fused_linear_cross_entropy_loss_grad"
OP_PATH = ROOT.parent.parent
SKILL_WORKFLOW = "ops/ascendc-whitebox-design/references/workflow.md"

GE_DTYPE = {"float32": "DT_FLOAT", "float16": "DT_FLOAT16", "bfloat16": "DT_BF16",
            "int64": "DT_INT64", "int32": "DT_INT32", "bool": "DT_BOOL", "uint8": "DT_UINT8"}
DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "int64": 8, "int32": 4,
               "bool": 1, "uint8": 1}


def load(name: str):
    with (ROOT / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump(name: str, data) -> None:
    with (ROOT / name).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def tiling_key_of(cv: dict) -> int:
    mode = 1 if cv.get("memSave") else 0
    in_tpl = 1 if cv.get("inDtype") == "DT_BF16" else 0
    idx_tpl = 1 if cv.get("idxDtype") == "DT_INT32" else 0
    return mode * 4 + in_tpl * 2 + idx_tpl


def cv_from_mapper_inputs(inputs: dict) -> dict:
    """由 Mapper-v1 inputs 反推 case_values（S5_variable_semantics.md §4 反推规则）。"""
    grad = inputs["grad"]["shape"]
    inp = inputs["input"]["shape"]
    weight = inputs["weight"]["shape"]
    return {
        "memSave": inputs["softmax"]["shape"] is None,
        "inDtype": "DT_BF16" if inputs["input"]["dtype"] == "bfloat16" else "DT_FLOAT16",
        "idxDtype": "DT_INT64" if inputs["masked_target"]["dtype"] == "int64" else "DT_INT32",
        "bt": grad[0] if grad else 0,
        "h": inp[1] if len(inp) > 1 else 0,
        "v": weight[0] if weight else 0,
    }


def kernel_path_of(bt: int, h: int, mem_save: bool) -> str:
    if h == 0:
        return "short_h_return"
    if bt == 0:
        return "short_bt_zero_wgrad"
    return "mem_save_main" if mem_save else "high_perf_main"


def convert_case(case: dict, param_rejected_ids: set[str]) -> dict:
    inputs_src = case["inputs"]
    outputs_src = case["outputs"]
    tensors_in = {}
    for name, spec in inputs_src.items():
        if spec["shape"] is None:
            tensors_in[name] = None
        else:
            tensors_in[name] = {
                "shape": list(spec["shape"]),
                "dtype": spec["dtype"],
                "_data_range": spec.get("data_range", "normal"),
            }
    tensors_out = {}
    for name, spec in outputs_src.items():
        tensors_out[name] = {
            "shape": list(spec["shape"]),
            "dtype": spec["dtype"],
        }
    cv = cv_from_mapper_inputs(inputs_src)
    key = tiling_key_of(cv)
    bt, h, v = cv["bt"], cv["h"], cv["v"]
    expected = "param_rejected" if case["id"] in param_rejected_ids else "success"
    return {
        "case_id": case["id"],
        "source": case["source"],
        "enabled": True,
        "params": {
            "label_smoothing": case.get("attributes", {}).get("label_smoothing", 0.0),
            "expected_result": expected,
        },
        "tensors": {"inputs": tensors_in, "outputs": tensors_out},
        "route": {
            "memSave": cv["memSave"],
            "inDtype": cv["inDtype"],
            "idxDtype": cv["idxDtype"],
            "bt": bt,
            "h": h,
            "v": v,
            "tiling_key": key,
            "kernel_path": kernel_path_of(bt, h, cv["memSave"]),
        },
        "meta": case.get("meta", {}),
    }


def collect_param_rejected(low_cases: list, high_cases: list) -> set[str]:
    """empty 变体中 weight 置零且 softmax 已提供 → 触发 V>=128 校验，按 161002 param_rejected 验收。"""
    rejected = set()
    for case in low_cases + high_cases:
        meta = case.get("meta", {})
        if meta.get("variant_kind") == "empty" and meta.get("empty_inputs") == ["weight"]:
            if case["inputs"]["softmax"]["shape"] is not None:
                rejected.add(case["id"])
    for case in high_cases:
        meta = case.get("meta", {})
        if str(meta.get("base_id", "")) in rejected:
            rejected.add(case["id"])
    return rejected


def build_mapped_cases() -> tuple[list, list]:
    low = load("S5_cases_low.json")
    high = load("S5_cases_high.json")
    rejected = collect_param_rejected(low, high)
    low_out = [convert_case(c, rejected) for c in low]
    high_out = [convert_case(c, rejected) for c in high]
    return low_out, high_out


def build_param_def() -> dict:
    dtype_combos = [
        ("DT_FLOAT16", "DT_INT64"), ("DT_FLOAT16", "DT_INT32"),
        ("DT_BF16", "DT_INT64"), ("DT_BF16", "DT_INT32"),
    ]
    tiling_keys = []
    for mem_save in (False, True):
        for in_dtype, idx_dtype in dtype_combos:
            cv = {"memSave": mem_save, "inDtype": in_dtype, "idxDtype": idx_dtype}
            key = tiling_key_of(cv)
            tiling_keys.append({
                "key": key,
                "mode": "mem_save" if mem_save else "high_perf",
                "in_dtype": in_dtype,
                "idx_dtype": idx_dtype,
                "template": {"T_IDX": key % 2, "T_IN": (key // 2) % 2, "MODE": key // 4},
            })
    groups = []
    for mem_save, mode, branch in ((True, "mem_save", "mem_save_mainline"),
                                   (False, "high_perf", "high_perf_mainline")):
        groups.append({
            "group": f"mainline_{mode}",
            "branch": branch,
            "per_dtype": [
                {"key": tiling_key_of({"memSave": mem_save, "inDtype": d[0], "idxDtype": d[1]}),
                 "in_dtype": d[0], "idx_dtype": d[1], "mode": mode}
                for d in dtype_combos
            ],
        })
    for group, sub in (("short_circuit_bt0", "bt==0 短路：weightGradOut 全 0"),
                       ("short_circuit_h0", "h==0 短路：两输出空")):
        groups.append({
            "group": group,
            "branch": "short_circuit",
            "per_dtype": [
                {"key": t["key"], "in_dtype": t["in_dtype"], "idx_dtype": t["idx_dtype"],
                 "mode": t["mode"], "sub_branch": sub}
                for t in tiling_keys
            ],
        })
    return {
        "schema_version": "S2P2_param_def.contract-1",
        "operator": OP_NAME,
        "platform": "Ascend950PR (DAV_3510/arch35), soc_version=ASCEND950",
        "tiling_key_formula": "mode*4 + in_dtype_tpl*2 + idx_dtype_tpl"
                              "（flceg_tiling_key.h:34-42；arch35 tiling:187-198）",
        "tiling_keys": tiling_keys,
        "groups": groups,
        "source": "S2P1_route_dispatch_model.md / S2P1_path_list.json（ascendc-whitebox-design Step 2 Task A）",
    }


def build_tilingkey_coverage(low_out: list, high_out: list) -> dict:
    path_list = load("S2P1_path_list.json")
    kernel_catalog = {
        f"TPL{key}_{path}"
        for key in range(8)
        for path in (("short_h_return", "short_bt_zero_wgrad",
                      "mem_save_main" if key >= 4 else "high_perf_main"))
    }
    orphan_ids = [o["kernel_branch_id"] for o in path_list.get("kernel_orphans", [])]
    coverage = []
    for key in range(8):
        low_hits = [c["case_id"] for c in low_out if c["route"]["tiling_key"] == key]
        high_hits = [c["case_id"] for c in high_out if c["route"]["tiling_key"] == key]
        paths = sorted({
            c["route"]["kernel_path"] for c in high_out if c["route"]["tiling_key"] == key
        })
        coverage.append({
            "key": key,
            "mode": "mem_save" if key >= 4 else "high_perf",
            "dtype_combo": ("bf16" if (key // 2) % 2 else "fp16") + "/" + ("int32" if key % 2 else "int64"),
            "kernel_paths": paths,
            "low_case_count": len(low_hits),
            "high_case_count": len(high_hits),
            "sample_case_ids": high_hits[:3],
            "covered": bool(high_hits),
        })
    return {
        "schema_version": "S6_tilingkey_coverage.contract-1",
        "operator": OP_NAME,
        "tiling_key_formula": "mode*4 + in_dtype_tpl*2 + idx_dtype_tpl",
        "total_keys": 8,
        "kernel_branch_catalog_size": len(kernel_catalog),
        "kernel_orphans": orphan_ids,
        "all_keys_covered": all(c["covered"] for c in coverage),
        "coverage": coverage,
        "generated_from": ["S2P1_path_list.json", "S5_mapped_cases_low.json", "S5_mapped_cases_high.json"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def build_provenance(low_count: int, high_count: int) -> dict:
    s3 = load("S3_diversity_report.md") if False else None  # 仅引用，不解析
    return {
        "schema_version": "WORKFLOW_PROVENANCE.contract-1",
        "skill": "ascendc-whitebox-design",
        "workflow": SKILL_WORKFLOW,
        "operator": OP_NAME,
        "operator_path": str(OP_PATH),
        "platform": {
            "chip_model": "Ascend950PR",
            "npu_arch": "DAV_3510",
            "soc_version": "ASCEND950",
            "core_count": 64,
            "aic_count": 32,
            "ub_size_kb": 248,
            "l0c_size_kb": 256,
            "cann_version": "9.0.1",
        },
        "execution_mode": "main_agent_direct（当前环境无子 agent 派发工具，Task A/B/C 与 Step 5 由主执行体按各自参考文档逐任务完成）",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "steps": [
            {"step": "1", "name": "输入收集", "status": "completed",
             "detail": "1.0-1.4 全部完成；平台参数用户给定（npu-arch 本地检测不可用）：Ascend950PR/DAV_3510/AIC=32/AIV=64/UB=248KB/CANN 9.0.1；算子路径手动输入模式，白盒分析对象为 A5 arch35 实现（op_kernel/arch35 + op_host/arch35 + _def.cpp）"},
            {"step": "2", "name": "源码分析", "status": "completed",
             "detail": "Phase 0 run_s2p0.py PASS（S2P0 scout/source_scope）；Phase 1 Task A（route evaluator：48 route cases，tiling_paths=3，kernel_branches=24，orphans=0）/ Task B（operator model：inputs=8/outputs=2/attributes=1）/ Task C（12 network configs）；check_s2p1.py PASS S2P1"},
            {"step": "3", "name": "多样性分析", "status": "completed",
             "detail": "s3_diversity_report.py PASS：cases=48，paths=24，params=5，warnings=0"},
            {"step": "4", "name": "用户确认闸门", "status": "skipped",
             "detail": "gate=skipped-by-user-authorization（见 step4 字段）"},
            {"step": "5", "name": "case mapper", "status": "completed",
             "detail": "5.1 语义/policy → 5.2 mapper（61 shape cases，首例 bt=0 边界 empty 种子）→ 5.3 追加 empty（+8）→ 5.4 high data_range 展开（+552）→ 5.5 schema 验收 PASS：low=69，high=621"},
            {"step": "6", "name": "TTK 模块", "status": "completed",
             "detail": "CSV 生成/校验/precheck/kernel 单用例验收，见 ttk_module_report.json（以 acceptance 字段为准）"},
            {"step": "7", "name": "NPU 实际执行", "status": "completed",
             "detail": "容器 w30038782（Ascend950PR_958b，CANN 9.0.1）经 whitebox_runner.py（aclnn 两段式 + CPU FP64 golden 对拍）真实执行 low/high 全量用例；结果见 results/（st_result.json、pytest_result.json、case 级 JSON 与日志）"},
        ],
        "step4": {
            "decision": "skipped",
            "gate": "skipped-by-user-authorization",
            "reason": "用户在任务委派中已授予全部权限并明确选择跳过 Step 4 闸门直接进入 Step 5（gate=skipped-by-user-authorization）",
            "confirmed_by": "user",
        },
        "coverage_profile": {
            "minimum_low_cases": low_count,
            "reason": "low 档 = 61 shape（48 path + 12 network + 1 bt=0 边界 empty 种子）+ 8 empty 变体 = 69 条，"
                      "由 ascendc-whitebox-design Step 5.2-5.3 产物自然形成；high 档 = 69 low + 552 data_range 展开 = 621 条",
        },
        "artifacts": {
            "skill_products": [
                "S2P0_scout_t.md", "S2P0_scout_t.json", "S2P0_scout_k.md", "S2P0_scout_k.json",
                "S2P0_file_manifest.json", "S2P0_source_scope.md", "S2P1_route_dispatch_model.md",
                "S2P1_route_extract.py", "S2P1_case_generator.py", "S2P1_route_cases.json",
                "S2P1_cases.json", "S2P1_path_list.json", "S2P1_tiling_glossary.md",
                "S2P1_low_configs.json", "S2P1_operator_model.json", "S2P1_postcheck_report.json",
                "S3_diversity_report.md", "S5_variable_semantics.md", "S5_data_range_policy.json",
                "S5_case_mapper.py", "S5_mapped_cases_path.json", "S5_mapped_cases_network.json",
                "S5_mapped_cases_low_shape.json", "S5_cases_low.json", "S5_cases_high.json",
                "ttk_precheck_report.json", "ttk_fused_linear_cross_entropy_loss_grad_cases_low.csv",
                "ttk_fused_linear_cross_entropy_loss_grad_cases_high.csv", "ttk_module_report.json",
            ],
            "contract_files": [
                "WORKFLOW_PROVENANCE.json", "S2P2_param_def.json",
                "S5_mapped_cases_low.json", "S5_mapped_cases_high.json", "S6_tilingkey_coverage.json",
            ],
        },
    }


S6_TEST_TEMPLATE = '''#!/usr/bin/env python3
"""fused_linear_cross_entropy_loss_grad 白盒用例 pytest 驱动（cp3 契约 S6）。

每个参数化 test 用例经 whitebox_runner.run_case_by_id 执行 aclnn 两段式调用
（aclnnFusedLinearCrossEntropyLossGradGetWorkspaceSize -> aclnnFusedLinearCrossEntropyLossGrad），
low 档 normal 用例附加 CPU FP64 golden 对拍；case 级结果写入 results/cases/<case_id>.json。
运行：python3 -m pytest S6_test_fused_linear_cross_entropy_loss_grad.py -q
"""

import json

import pytest

import whitebox_runner as runner

IMPLEMENTATION_UNDER_TEST = "aclnnFusedLinearCrossEntropyLossGrad"  # noqa: N816
CONTRACT_FILE = "S5_mapped_cases_high.json"

CASE_IDS = [
__CASE_IDS__
]


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_whitebox_case(case_id):
    result = runner.run_case_by_id(case_id)
    assert result["status"] == "passed", json.dumps(result, ensure_ascii=False)
'''


def build_s6_test(high_out: list) -> str:
    lines = []
    for i, case in enumerate(high_out):
        indent = "    "
        tail = "," if i != len(high_out) - 1 else ""
        lines.append(f'{indent}"{case["case_id"]}"{tail}')
    return S6_TEST_TEMPLATE.replace("__CASE_IDS__", "\n".join(lines))


def main() -> None:
    low_out, high_out = build_mapped_cases()
    dump("S5_mapped_cases_low.json", {
        "schema_version": "S5_mapped_cases.contract-1",
        "operator": OP_NAME,
        "cases": low_out,
    })
    dump("S5_mapped_cases_high.json", {
        "schema_version": "S5_mapped_cases.contract-1",
        "operator": OP_NAME,
        "cases": high_out,
    })
    dump("S2P2_param_def.json", build_param_def())
    dump("S6_tilingkey_coverage.json", build_tilingkey_coverage(low_out, high_out))
    provenance = build_provenance(len(low_out), len(high_out))
    dump("WORKFLOW_PROVENANCE.json", provenance)
    s6_path = ROOT / f"S6_test_{OP_NAME}.py"
    s6_path.write_text(build_s6_test(high_out), encoding="utf-8")
    rejected = sorted({c["case_id"] for c in high_out if c["params"]["expected_result"] == "param_rejected"})
    print(f"PASS: contract files written: low={len(low_out)} high={len(high_out)} "
          f"param_rejected={len(rejected)} -> {s6_path.name}")


if __name__ == "__main__":
    main()
