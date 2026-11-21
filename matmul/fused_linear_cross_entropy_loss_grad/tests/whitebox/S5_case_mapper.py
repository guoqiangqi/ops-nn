#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""Generate Step 5.2 shape-only low mapped cases.

Copy this file to an operator whitebox directory as S5_case_mapper.py.
Only implement the dynamic region at the end of this file.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

_logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parent


# =========================
# Static region: do not rewrite
# =========================


def load_json(path: str) -> Any:
    with (ROOT / path).open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: str, data: Any) -> None:
    with (ROOT / path).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def input_tensor(
    dtype: str,
    shape: list[int] | None,
    param_type: str = "REQUIRED",
    data_range: str = "normal",
    format_: str = "ND",
    **extra: Any,
) -> dict[str, Any]:
    tensor = {
        "kind": "tensor",
        "dtype": dtype,
        "format": format_,
        "shape": None if shape is None else list(shape),
        "param_type": param_type,
        "data_range": data_range,
    }
    tensor.update(extra)
    return tensor


def dynamic_input_tensor(
    dtype: str,
    tensors: list[dict[str, Any]],
    data_range: str = "normal",
    format_: str = "ND",
    **extra: Any,
) -> dict[str, Any]:
    tensor = {
        "kind": "tensor_list",
        "dtype": dtype,
        "format": format_,
        "param_type": "DYNAMIC",
        "tensor_count": len(tensors),
        "data_range": data_range,
        "tensors": tensors,
    }
    tensor.update(extra)
    return tensor


def output_tensor(
    dtype: str,
    shape: list[int] | None,
    param_type: str = "REQUIRED",
    format_: str = "ND",
    **extra: Any,
) -> dict[str, Any]:
    tensor = {
        "kind": "tensor",
        "dtype": dtype,
        "format": format_,
        "shape": None if shape is None else list(shape),
        "param_type": param_type,
    }
    tensor.update(extra)
    return tensor


def output_tensor_list(
    dtype: str,
    tensors: list[dict[str, Any]],
    format_: str = "ND",
    **extra: Any,
) -> dict[str, Any]:
    tensor = {
        "kind": "tensor_list",
        "dtype": dtype,
        "format": format_,
        "param_type": "DYNAMIC",
        "tensor_count": len(tensors),
        "tensors": tensors,
    }
    tensor.update(extra)
    return tensor


def clone_case(case: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(case)


def path_case_id(index: int, case: dict[str, Any]) -> str:
    return str(case.get("id") or f"case{index:05d}")


def network_case_id(index: int, config: dict[str, Any]) -> str:
    return str(config.get("id") or f"network{index:05d}")


def network_record(config: dict[str, Any], index: int) -> dict[str, Any]:
    record = dict(config)
    record.setdefault("id", network_case_id(index, config))
    return record


def mapped_inputs(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    inputs = case.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError(f"{case.get('id', '<unknown>')}: inputs must be an object")
    return inputs


def _reset_tensor_range(tensor: dict[str, Any]) -> None:
    tensor["data_range"] = "normal"
    if tensor.get("kind") == "tensor_list":
        for child in tensor.get("tensors", []):
            if isinstance(child, dict) and "data_range" in child:
                child["data_range"] = "normal"


def normalize_input_ranges(case: dict[str, Any]) -> dict[str, Any]:
    normalized = clone_case(case)
    for tensor in mapped_inputs(normalized).values():
        _reset_tensor_range(tensor)
    return normalized


def _require_exact_keys(obj: dict[str, Any], expected: set[str], label: str) -> None:
    actual = set(obj.keys())
    if actual != expected:
        raise ValueError(f"{label}: expected keys {sorted(expected)}, got {sorted(actual)}")


def _validate_tensor_shape(shape: Any, label: str) -> None:
    if shape is None:
        return
    if not isinstance(shape, list) or not all(isinstance(dim, int) for dim in shape):
        raise ValueError(f"{label}: shape must be a list[int] or null")
    if not shape:
        raise ValueError(f"{label}: shape must not be an empty list; empty tensor uses [0] (TL3)")


def _validate_tensor_descriptor(
    tensor: dict[str, Any], label: str, *, allow_data_range: bool, kind: str
) -> None:
    if tensor.get("kind") != kind:
        raise ValueError(f"{label}: kind must be {kind}")
    if not isinstance(tensor.get("dtype"), str) or not tensor["dtype"]:
        raise ValueError(f"{label}: dtype must be a non-empty string")
    if not isinstance(tensor.get("format"), str) or not tensor["format"]:
        raise ValueError(f"{label}: format must be a non-empty string")

    if kind == "tensor":
        expected = {"kind", "dtype", "format", "shape", "param_type"}
        if allow_data_range:
            expected.add("data_range")
        _require_exact_keys(tensor, expected, label)
        _validate_tensor_shape(tensor.get("shape"), label)
        if not isinstance(tensor.get("param_type"), str) or not tensor["param_type"]:
            raise ValueError(f"{label}: param_type must be a non-empty string")
        if tensor.get("param_type") == "REQUIRED" and tensor.get("shape") is None:
            raise ValueError(
                f"{label}: REQUIRED parameter must not use shape=null; "
                "use [0] for empty output/tensor (schema §6)"
            )
        if allow_data_range:
            if not isinstance(tensor.get("data_range"), str) or not tensor["data_range"]:
                raise ValueError(f"{label}: data_range must be a non-empty string")
        elif "data_range" in tensor:
            raise ValueError(f"{label}: data_range is not allowed")
        return

    expected = {"kind", "dtype", "format", "param_type", "tensor_count", "tensors"}
    if allow_data_range:
        expected.add("data_range")
    _require_exact_keys(tensor, expected, label)
    if tensor.get("param_type") != "DYNAMIC":
        raise ValueError(f"{label}: param_type must be DYNAMIC")
    if not isinstance(tensor.get("tensor_count"), int):
        raise ValueError(f"{label}: tensor_count must be an int")
    if not 1 <= tensor["tensor_count"] <= 50:
        raise ValueError(f"{label}: tensor_count must satisfy 1 <= tensor_count <= 50 (TL1)")
    if not isinstance(tensor.get("tensors"), list):
        raise ValueError(f"{label}: tensors must be a list")
    if not tensor["tensors"]:
        raise ValueError(f"{label}: tensors must contain at least one child (TL2)")
    if tensor["tensor_count"] != len(tensor["tensors"]):
        raise ValueError(f"{label}: tensor_count must equal len(tensors)")
    if allow_data_range:
        if not isinstance(tensor.get("data_range"), str) or not tensor["data_range"]:
            raise ValueError(f"{label}: data_range must be a non-empty string")
    elif "data_range" in tensor:
        raise ValueError(f"{label}: data_range is not allowed")

    child_expected = {"kind", "dtype", "format", "shape"}
    if allow_data_range:
        child_expected.add("data_range")
    for child_index, child in enumerate(tensor["tensors"]):
        if not isinstance(child, dict):
            raise ValueError(f"{label}: child {child_index} must be an object")
        _require_exact_keys(child, child_expected, f"{label}: child {child_index}")
        _validate_tensor_shape(child.get("shape"), f"{label}: child {child_index}")
        if child.get("kind") != "tensor":
            raise ValueError(f"{label}: child {child_index} kind must be tensor")
        if not isinstance(child.get("dtype"), str) or not child["dtype"]:
            raise ValueError(f"{label}: child {child_index} dtype must be a non-empty string")
        if not isinstance(child.get("format"), str) or not child["format"]:
            raise ValueError(f"{label}: child {child_index} format must be a non-empty string")
        if allow_data_range:
            if not isinstance(child.get("data_range"), str) or not child["data_range"]:
                raise ValueError(f"{label}: child {child_index} data_range must be a non-empty string")
        elif "data_range" in child:
            raise ValueError(f"{label}: child {child_index} data_range is not allowed")


def _validate_mapped_case_fields(case: dict[str, Any], label: str) -> None:
    if not isinstance(case, dict):
        raise ValueError(f"{label}: case must be an object")
    expected = {"id", "source", "attributes", "const_inputs", "inputs", "outputs", "meta"}
    _require_exact_keys(case, expected, label)
    if not isinstance(case["id"], str):
        raise ValueError(f"{label}: id must be a string")
    if not isinstance(case["source"], str):
        raise ValueError(f"{label}: source must be a string")
    if not isinstance(case["attributes"], dict) or not isinstance(case["const_inputs"], dict):
        raise ValueError(f"{label}: attributes and const_inputs must be objects")
    if not isinstance(case["inputs"], dict) or not isinstance(case["outputs"], dict):
        raise ValueError(f"{label}: inputs and outputs must be objects")
    if not isinstance(case["meta"], dict):
        raise ValueError(f"{label}: meta must be an object")
    if "supported_data_ranges" in case["meta"]:
        raise ValueError(f"{label}: meta.supported_data_ranges is not allowed")


def _validate_mapped_input(name: str, tensor: dict[str, Any], label: str) -> None:
    if not isinstance(tensor, dict):
        raise ValueError(f"{label}: input {name} must be an object")
    kind = tensor.get("kind")
    if kind == "tensor_list" or tensor.get("param_type") == "DYNAMIC":
        _validate_tensor_descriptor(tensor, f"{label}: input {name}", allow_data_range=True, kind="tensor_list")
    else:
        _validate_tensor_descriptor(tensor, f"{label}: input {name}", allow_data_range=True, kind="tensor")


def _validate_mapped_outputs(outputs: dict[str, Any], label: str) -> None:
    for name, tensor in outputs.items():
        if not isinstance(tensor, dict):
            raise ValueError(f"{label}: output {name} must be an object")
        kind = tensor.get("kind")
        if kind == "tensor_list" or tensor.get("param_type") == "DYNAMIC":
            _validate_tensor_descriptor(tensor, f"{label}: output {name}", allow_data_range=False, kind="tensor_list")
        else:
            _validate_tensor_descriptor(tensor, f"{label}: output {name}", allow_data_range=False, kind="tensor")


def validate_mapped_case(case: Any, label: str) -> dict[str, Any]:
    _validate_mapped_case_fields(case, label)
    for name, tensor in case["inputs"].items():
        _validate_mapped_input(name, tensor, label)
    _validate_mapped_outputs(case["outputs"], label)
    return normalize_input_ranges(case)


def map_path_case(case: dict[str, Any], index: int) -> dict[str, Any]:
    mapped = build_low_base_case(case, "path", index)
    mapped.setdefault("id", path_case_id(index, case))
    mapped.setdefault("source", "path")
    mapped["id"] = str(mapped["id"])
    mapped["source"] = "path"
    return validate_mapped_case(mapped, mapped["id"])


def map_network_case(record: dict[str, Any], index: int) -> dict[str, Any]:
    mapped = build_low_base_case(record, "network", index)
    mapped.setdefault("id", network_case_id(index, record))
    mapped.setdefault("source", "network")
    mapped["id"] = str(mapped["id"])
    mapped["source"] = "network"
    return validate_mapped_case(mapped, mapped["id"])


def make_shape_variants(case: dict[str, Any]) -> list[dict[str, Any]]:
    source = case.get("source")
    if source == "path":
        return make_path_shape_cases(case)
    if source == "network":
        return make_network_shape_cases(case)
    raise ValueError(f"{case.get('id', '<unknown>')}: unsupported source {source!r}")


def assert_unique_ids(cases: list[dict[str, Any]], label: str) -> None:
    seen: set[str] = set()
    for case in cases:
        case_id = case["id"]
        if case_id in seen:
            raise ValueError(f"duplicate id in {label}: {case_id}")
        seen.add(case_id)


def build_low_shape_cases(
    path_cases: list[dict[str, Any]], network_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    base_cases = path_cases + network_cases
    shape_cases: list[dict[str, Any]] = []

    for case in base_cases:
        shape_variants = make_shape_variants(case)
        if not shape_variants:
            raise ValueError(f"{case['id']}: make_shape_variants must return at least one shape low case")
        for variant in shape_variants:
            if not isinstance(variant, dict):
                raise ValueError(f"{case['id']}: shape variant must be an object")
            variant.setdefault("source", "shape")
            variant.setdefault("meta", {})
            if not isinstance(variant["meta"], dict):
                raise ValueError(f"{case['id']}: shape variant meta must be an object")
            variant["source"] = "shape"
            variant["id"] = f"low_case_{len(shape_cases):02d}"
            variant["meta"].setdefault("base_id", case["id"])
            variant["meta"].setdefault("variant_kind", "shape")
            shape_cases.append(validate_mapped_case(variant, variant["id"]))

    assert_unique_ids(shape_cases, "S5_mapped_cases_low_shape.json")
    return shape_cases


def adapt_s2p1_case(case: dict[str, Any]) -> dict[str, Any]:
    record = dict(case.get("case_values", {}))
    record["id"] = case.get("id", "")
    record["path"] = case.get("path_id", "")
    record["key"] = case.get("tiling_key")
    return record


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raw_cases = load_json("S2P1_cases.json")
    path_cases = [adapt_s2p1_case(c) for c in raw_cases]
    network_configs = load_json("S2P1_low_configs.json")
    mapped_path = [map_path_case(case, index) for index, case in enumerate(path_cases)]
    mapped_network = [
        map_network_case(network_record(config, index), index)
        for index, config in enumerate(network_configs)
    ]
    low_shape_cases = build_low_shape_cases(mapped_path, mapped_network)

    dump_json("S5_mapped_cases_path.json", mapped_path)
    dump_json("S5_mapped_cases_network.json", mapped_network)
    dump_json("S5_mapped_cases_low_shape.json", low_shape_cases)
    _logger.info(
        f"wrote {len(mapped_path)} path cases, {len(mapped_network)} mapped network cases,"
        f" {len(low_shape_cases)} low shape cases"
    )


# =========================
# Dynamic region: operator-specific — fused_linear_cross_entropy_loss_grad
# =========================

# 执行预算（S5_variable_semantics.md §4）：shape 变体维度上限与字节预算
_BT_CAP = 256
_V_CAP = 2048
_H_CAP = 1024
_H_MIN_NETWORK = 16
_BYTE_BUDGET = 8 * 1024 * 1024  # 8MiB 全输入元素字节
_V_POOL = [128, 256, 384, 512, 1024, 2048]  # v 轮转池（全部 >= 128，符合 op_api 约束）
_INPUT_ORDER = [
    "grad", "input", "weight", "target_mask", "masked_target",
    "logits_max", "sum_expLogits", "softmax",
]
_OUTPUT_ORDER = ["input_grad_out", "weight_grad_out"]

DTYPE_MAP_IN = {"DT_FLOAT16": "float16", "DT_BF16": "bfloat16"}
DTYPE_MAP_IDX = {"DT_INT64": "int64", "DT_INT32": "int32"}
_GE_DTYPE = {"float32": "DT_FLOAT", "float16": "DT_FLOAT16", "bfloat16": "DT_BF16",
             "int64": "DT_INT64", "int32": "DT_INT32", "bool": "DT_BOOL", "uint8": "DT_UINT8"}


def _est_input_bytes(bt: int, h: int, v: int, mem_save: bool, *, tm_len: int) -> int:
    total = bt * 4  # grad FP32
    total += bt * h * 2  # input fp16/bf16
    total += v * h * 2  # weight
    total += tm_len  # target_mask 1B/元素
    total += bt * 8  # masked_target int64 宽度计
    if mem_save:
        total += bt * 4 * 2  # logits_max + sum_expLogits FP32
    else:
        total += bt * v * 4  # softmax FP32
    return total


def _apply_budget(bt: int, h: int, v: int, mem_save: bool, *, proportional: bool) -> tuple[int, int, int]:
    """执行预算收缩（S5_variable_semantics.md §4）：min-cap / 比例收缩 + 字节预算迭代。"""
    if proportional:
        scale = min(1.0, _BT_CAP / max(bt, 1), _V_CAP / max(v, 1), _H_CAP / max(h, 1))
        bt = max(1, int(bt * scale)) if bt > 0 else 0
        h = max(_H_MIN_NETWORK, int(h * scale)) if h > 0 else 0
        v = max(128, int(v * scale))
    else:
        bt = min(bt, _BT_CAP)
        h = min(h, _H_CAP)
        v = min(v, _V_CAP)
    for _ in range(16):
        tm_len = bt if bt > 0 else 1  # bool 形态估宽（uint8 bitpack 更窄，按宽估保守）
        if _est_input_bytes(bt, h, v, mem_save, tm_len=tm_len) <= _BYTE_BUDGET:
            return bt, h, v
        v = max(128, v // 2)
        if _est_input_bytes(bt, h, v, mem_save, tm_len=tm_len) <= _BYTE_BUDGET:
            return bt, h, v
        h = max(_H_MIN_NETWORK if proportional else 1, h // 2)
        bt = max(1, bt // 2) if bt > 1 else bt
    return bt, h, max(128, v)


def _target_mask_shape(bt: int, form: str) -> list[int]:
    # spec.yaml targetMask dtype_set=[uint8]（位图 LSB-first，docs/spec.yaml:79-88/197）——
    # BOOL 注册为 def.cpp 残留形态，spec 域外，白盒用例统一 uint8 位图
    return [(bt + 7) // 8]


def _build_inputs(bt: int, h: int, v: int, mem_save: bool, in_dtype: str, idx_dtype: str,
                  tm_form: str, data_range: str = "normal") -> dict[str, dict[str, Any]]:
    tm_dtype = "bool" if tm_form == "bool" else "uint8"
    in_dtype_str = DTYPE_MAP_IN[in_dtype]
    specs: dict[str, dict[str, Any]] = {}
    specs["grad"] = input_tensor("float32", [bt], "REQUIRED", data_range)
    specs["input"] = input_tensor(in_dtype_str, [bt, h], "REQUIRED", data_range)
    specs["weight"] = input_tensor(in_dtype_str, [v, h], "REQUIRED", data_range)
    specs["target_mask"] = input_tensor(tm_dtype, _target_mask_shape(bt, tm_form), "REQUIRED", data_range)
    specs["masked_target"] = input_tensor(DTYPE_MAP_IDX[idx_dtype], [bt], "REQUIRED", data_range)
    if mem_save:
        specs["logits_max"] = input_tensor("float32", [bt], "OPTIONAL", data_range)
        specs["sum_expLogits"] = input_tensor("float32", [bt], "OPTIONAL", data_range)
        specs["softmax"] = input_tensor("float32", None, "OPTIONAL", data_range)
    else:
        specs["logits_max"] = input_tensor("float32", None, "OPTIONAL", data_range)
        specs["sum_expLogits"] = input_tensor("float32", None, "OPTIONAL", data_range)
        specs["softmax"] = input_tensor("float32", [bt, v], "OPTIONAL", data_range)
    return specs


def _build_outputs(bt: int, h: int, v: int, in_dtype: str) -> dict[str, dict[str, Any]]:
    in_dtype_str = DTYPE_MAP_IN[in_dtype]
    return {
        "input_grad_out": output_tensor(in_dtype_str, [bt, h], "REQUIRED"),
        "weight_grad_out": output_tensor(in_dtype_str, [v, h], "REQUIRED"),
    }


def _case_values_meta(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "route": {
            "memSave": record.get("memSave"),
            "inDtype": record.get("inDtype"),
            "idxDtype": record.get("idxDtype"),
            "bt": record.get("bt"),
            "h": record.get("h"),
            "tiling_key": record.get("key"),
            "path": record.get("path"),
        }
    }


def build_low_base_case(record: dict[str, Any], source: str, index: int) -> dict[str, Any]:
    """构造一个完整 base mapped case（path seed 或 network config）。"""
    if source == "path":
        mem_save = bool(record["memSave"])
        in_dtype = str(record["inDtype"])
        idx_dtype = str(record["idxDtype"])
        bt = int(record["bt"])
        h = int(record["h"])
        v = _V_POOL[index % len(_V_POOL)]
        tm_form = "uint8"  # spec.yaml targetMask dtype_set=[uint8]（位图）；BOOL 为 def.cpp 注册残留，spec 域外
        bt, h, v = _apply_budget(bt, h, v, mem_save, proportional=False)
        meta = _case_values_meta(record)
        meta["v"] = v
        meta["target_mask_form"] = tm_form
        if bt != int(record["bt"]) or h != int(record["h"]):
            meta["budget_shrink"] = {"bt": int(record["bt"]), "h": int(record["h"]), "v_pool": v}
    else:
        shapes = record["shapes"]
        grad_shape = shapes["grad_shape"]
        weight_shape = shapes["weight_shape"]
        bt = int(grad_shape[0])
        v = int(weight_shape[0])
        h = int(weight_shape[1])
        mem_save = shapes["softmaxOptional_shape"] is None
        dtypes = str(record["dtypes"])
        in_dtype = "DT_BF16" if "bfloat16" in dtypes else "DT_FLOAT16"
        context = str(record.get("layer_context", ""))
        idx_dtype = "DT_INT32" if "maskedTarget int32" in context or "maskedTarget，int32" in context else "DT_INT64"
        tm_form = "uint8"  # spec.yaml targetMask dtype_set=[uint8] 位图；网络配置原形态仅作审计
        config_tm_form = "uint8" if "targetMask UINT8" in context else "bool"
        bt_o, h_o, v_o = bt, h, v
        bt, h, v = _apply_budget(bt, h, v, mem_save, proportional=True)
        meta = {
            "network_name": record.get("network_name", ""),
            "original_shapes": {"bt": bt_o, "h": h_o, "v": v_o},
            "v": v,
            "target_mask_form": tm_form,
            "config_target_mask_form": config_tm_form,
            "route": {
                "memSave": mem_save, "inDtype": in_dtype, "idxDtype": idx_dtype,
                "bt": bt, "h": h, "tiling_key": None, "path": None,
            },
        }
        if (bt, h, v) != (bt_o, h_o, v_o):
            meta["budget_shrink"] = {"bt": bt_o, "h": h_o, "v": v_o}
        assert shapes["logitsMaxOptional_shape"] is None or shapes["logitsMaxOptional_shape"] == [bt_o], \
            f"{record.get('id')}: logitsMax shape 与 bt 不一致"
    case = {
        "id": str(record.get("id") or f"{source}{index:05d}"),
        "source": source,
        "attributes": {"label_smoothing": 0.0},
        "const_inputs": {},
        "inputs": _build_inputs(bt, h, v, mem_save, in_dtype, idx_dtype, tm_form),
        "outputs": _build_outputs(bt, h, v, in_dtype),
        "meta": meta,
    }
    return case


def _shape_variant(base: dict[str, Any], *, bt: int | None = None, v: int | None = None,
                  tm_form: str | None = None, variant_kind: str = "shape") -> dict[str, Any]:
    variant = clone_case(base)
    inputs = variant["inputs"]
    outputs = variant["outputs"]
    mem_save = inputs["softmax"]["shape"] is None
    cur_bt = inputs["input"]["shape"][0]
    h = inputs["input"]["shape"][1]
    cur_v = inputs["weight"]["shape"][0]
    in_dtype = "DT_BF16" if inputs["input"]["dtype"] == "bfloat16" else "DT_FLOAT16"
    idx_dtype = "DT_INT64" if inputs["masked_target"]["dtype"] == "int64" else "DT_INT32"
    new_bt = cur_bt if bt is None else bt
    new_v = cur_v if v is None else v
    new_tm = tm_form if tm_form is not None else ("bool" if inputs["target_mask"]["dtype"] == "bool" else "uint8")
    variant["inputs"] = _build_inputs(new_bt, h, new_v, mem_save, in_dtype, idx_dtype, new_tm)
    variant["outputs"] = _build_outputs(new_bt, h, new_v, in_dtype)
    meta = variant.setdefault("meta", {})
    meta["variant_kind"] = variant_kind
    meta["v"] = new_v
    meta["target_mask_form"] = new_tm
    if bt is not None and bt != cur_bt:
        meta["boundary_bt"] = {"seed_bt": cur_bt, "variant_bt": new_bt}
    if v is not None and v != cur_v:
        meta["v_variant"] = {"seed_v": cur_v, "variant_v": new_v}
    return variant


def make_path_shape_cases(case: dict[str, Any]) -> list[dict[str, Any]]:
    """path base case → shape low cases。首个 base case 额外产出 bt=0 边界变体（empty 种子，
    S5_variable_semantics.md §4），置于首位。"""
    variants: list[dict[str, Any]] = []
    first_case = case.get("id") == "RC0"
    if first_case:
        boundary = _shape_variant(case, bt=0, v=128, variant_kind="shape_boundary")
        variants.append(boundary)
    variants.append(_shape_variant(case))
    return variants


def make_network_shape_cases(case: dict[str, Any]) -> list[dict[str, Any]]:
    """network base case（已按预算收缩）→ 1 个 shape low case。"""
    return [_shape_variant(case)]


def derive_outputs(
    inputs: dict[str, Any],
    attributes: dict[str, Any],
    const_inputs: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """由 inputs 反推并派生完整 V1 输出 descriptor（保持与 _build_outputs 一致）。"""
    bt = inputs["input"]["shape"][0]
    h = inputs["input"]["shape"][1]
    v = inputs["weight"]["shape"][0]
    in_dtype = inputs["input"]["dtype"]
    return _build_outputs(bt, h, v, in_dtype)


if __name__ == "__main__":
    main()
