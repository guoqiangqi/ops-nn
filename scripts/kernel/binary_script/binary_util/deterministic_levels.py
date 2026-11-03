# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Validate new level metadata before separating it from legacy indexes."""

import re


import json
import os


def index_list_name(support_info, legacy_name):
    levels = support_info.get("deterministicLevels")
    keys = support_info.get("simplifiedKey", [])
    has_dt = any(
        ",dt=" in key.split("/", 2)[1]
        for key in keys
        if isinstance(key, str) and "/" in key
    )
    if levels is None:
        if has_dt:
            raise ValueError("dt keys require deterministicLevels metadata")
        return legacy_name
    if (
        not isinstance(levels, list)
        or not levels
        or any(type(level) is not int or level not in range(4) for level in levels)
        or len(set(levels)) != len(levels)
    ):
        raise ValueError("deterministicLevels must contain unique integers in 0..3")
    if 0 in levels and len(levels) != 1:
        raise ValueError("level 0 cannot share a group with deterministic levels")
    if not keys:
        raise ValueError("level binaries require simplifiedKey")
    observed = set()
    for key in keys:
        fields = key.split("/", 2)
        if len(fields) < 3:
            raise ValueError("invalid simplifiedKey")
        match = re.fullmatch(r"d=([01]),p=([0-9]+),dt=([0-3])", fields[1])
        if not match:
            raise ValueError("level key must use d=...,p=...,dt=N")
        deterministic, _, level = map(int, match.groups())
        if deterministic != int(level != 0) or level not in levels:
            raise ValueError("conflicting d/dt/metadata")
        observed.add(level)
    if observed != set(levels):
        raise ValueError("not all supported levels have a matching key")
    return {"binList": "levelBinList", "binaryList": "levelBinaryList"}[legacy_name]


def validate_legacy_compatibility(kernel_output, names):
    """Fail packaging if a compiler-declared legacy fallback is incomplete."""
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(name, str) for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("legacyCompatibilityOutputs must be a nonempty unique list")
    covered = set()
    for name in names:
        if not isinstance(name, str) or not name or os.path.basename(name) != name:
            raise ValueError("Invalid legacy compatibility basename")
        path = os.path.join(kernel_output, name)
        for suffix in (".json", ".o"):
            if not os.path.isfile(path + suffix):
                raise FileNotFoundError(
                    f"Missing legacy compatibility output: {path + suffix}"
                )
        with open(path + ".json", encoding="utf-8") as stream:
            info = json.load(stream).get("supportInfo", {})
        if "deterministicLevels" in info:
            raise ValueError(
                "Legacy compatibility descriptor contains deterministicLevels"
            )
        keys = info.get("simplifiedKey", [])
        if (
            not isinstance(keys, list)
            or not keys
            or any(not isinstance(key, str) for key in keys)
        ):
            raise ValueError("Legacy compatibility keys must be a nonempty string list")
        for key in keys:
            head = key.split("/", 2)[1] if "/" in key else ""
            if (head.startswith("d=0,") or head.startswith("d=1,")) and ",dt=" in head:
                raise ValueError("Legacy compatibility key contains dt")
        flag = info.get("deterministic")
        if flag == "ignore":
            covered.update((False, True))
        elif flag in ("false", "true"):
            covered.add(flag == "true")
        else:
            raise ValueError(
                "Legacy compatibility descriptor has invalid deterministic flag"
            )
    if covered != {False, True}:
        raise ValueError("Legacy compatibility outputs must cover both boolean modes")
