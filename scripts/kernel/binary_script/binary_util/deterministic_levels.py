# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Classify deterministic level entries and keep legacy entries first."""

import re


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
    # Split level entries into binListWithLoadPriority only for the binList schema;
    # other list names keep a single combined list.
    return "binListWithLoadPriority" if legacy_name == "binList" else legacy_name


def is_level_entry(entry):
    """A level entry declares deterministicLevels or a dt field in the compile segment."""
    if "deterministicLevels" in entry:
        return True
    for key in entry.get("simplifiedKey", []):
        if not isinstance(key, str):
            continue
        parts = key.split("/", 2)
        if (
            len(parts) > 1
            and parts[1].startswith(("d=0,", "d=1,"))
            and ",dt=" in parts[1]
        ):
            return True
    return False


def finalize_binary_list(entries):
    """Stable-partition so legacy entries precede level entries.

    Level entries must stay canonical: every simplifiedKey uses the
    d,p,dt compile segment, d agrees with dt, and deterministicLevels
    agrees with the declared keys. Lists without level entries are
    returned unchanged.
    """
    if not isinstance(entries, list):
        raise ValueError("binary list must be an array")
    if not any(is_level_entry(entry) for entry in entries):
        return entries
    legacy_entries = [entry for entry in entries if not is_level_entry(entry)]
    level_entries = [entry for entry in entries if is_level_entry(entry)]
    for entry in level_entries:
        keys = entry.get("simplifiedKey", [])
        if not isinstance(keys, list) or not keys:
            raise ValueError("Unified level entries require simplifiedKey")
        levels = set()
        for key in keys:
            if not isinstance(key, str):
                raise ValueError("Level simplifiedKey must be a string")
            parts = key.split("/", 2)
            match = (
                re.fullmatch(r"d=([01]),p=([0-7]),dt=([0-3])", parts[1])
                if len(parts) == 3
                else None
            )
            if match is None:
                raise ValueError("Level key must use canonical d,p,dt fields")
            boolean, _, level = map(int, match.groups())
            if boolean != int(level != 0):
                raise ValueError("Conflicting boolean and deterministic level")
            levels.add(level)
        declared = entry.get("deterministicLevels")
        if declared is not None:
            if (
                not isinstance(declared, list)
                or any(
                    type(level) is not int or level not in range(4)
                    for level in declared
                )
                or len(set(declared)) != len(declared)
                or set(declared) != levels
            ):
                raise ValueError(
                    "deterministicLevels must agree with unified index keys"
                )
    return legacy_entries + level_entries


def validate_operator_index(config):
    """Keep the local binList and binListWithLoadPriority separate.

    The two lists keep their separation and order: binList only carries
    legacy entries so old composite consumers never see level entries,
    binListWithLoadPriority only carries level entries. No nested publication is
    performed on the local index.
    """
    legacy = config.get("binList", [])
    if not isinstance(legacy, list):
        raise ValueError("Local binList must be an array")
    if any(is_level_entry(entry) for entry in legacy):
        raise ValueError("Local binList must not expose level entries to old composite")
    levels = config.get("binListWithLoadPriority")
    if levels is None:
        return
    if not isinstance(levels, list):
        raise ValueError("Local binListWithLoadPriority must be an array")
    if any(not is_level_entry(entry) for entry in levels):
        raise ValueError(
            "Local binListWithLoadPriority must contain only level entries"
        )


def strip_compilation_metadata(value, keep_levels=False):
    """Omit bookkeeping; local indexes retain levels for composite registration."""
    if isinstance(value, dict):
        return {
            key: strip_compilation_metadata(item, keep_levels)
            for key, item in value.items()
            if key
            not in {
                "deterministicLevelGroups",
                "legacyCompatibilityOutputs",
            }
            and (keep_levels or key != "deterministicLevels")
        }
    if isinstance(value, list):
        return [strip_compilation_metadata(item, keep_levels) for item in value]
    return value
