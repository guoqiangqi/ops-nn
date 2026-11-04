# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Validate unified indexes and preserve legacy-first lookup on old runtimes."""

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
    # Global GE/individual indexes use one binaryList. Composite keeps its
    # existing schema isolation because old debug consumers replace duplicate keys.
    return "levelBinList" if legacy_name == "binList" else legacy_name


def is_level_entry(entry):
    """Only the standard compile segment is a level field, never a custom tail."""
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
    """Close over legacy companions, then stable-partition before serialization.

    Old individual collectors keep the first matching binary and can erase dt=3
    when converting compile arguments. Every level key must therefore have a
    compatible legacy key before it, including after filtering or embedding.
    Pure historical lists retain their original order and validation behavior.
    """
    if not isinstance(entries, list):
        raise ValueError("binary list must be an array")
    if not any(is_level_entry(entry) for entry in entries):
        return entries
    legacy_entries = [entry for entry in entries if not is_level_entry(entry)]
    level_entries = [entry for entry in entries if is_level_entry(entry)]

    def platform(entry):
        return (
            entry.get("coreType"),
            entry.get("multiKernelType"),
            entry.get("opMode"),
        )

    legacy_keys = {
        (key, platform(entry))
        for entry in legacy_entries
        for key in entry.get("simplifiedKey", [])
        if isinstance(key, str)
    }
    for entry in level_entries:
        if entry.get("opMode") not in (None, "dynamic"):
            raise ValueError(
                "Unified level packaging only supports ordinary dynamic binaries"
            )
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
            legacy_key = "/".join((parts[0], parts[1].rsplit(",dt=", 1)[0], parts[2]))
            if (legacy_key, platform(entry)) not in legacy_keys:
                raise ValueError(
                    f"Missing matching legacy companion for level key: {key}"
                )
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
    """Validate local companion closure without merging the consumer lists.

    Old composite readers must only see legacy entries in binList. Validate the
    combined view, but retain the serialized isolation and original order.
    This is a package-output check, not a restriction on single-level compilation.
    """
    legacy = config.get("binList", [])
    if "levelBinList" not in config:
        # Preserve historical authored indexes and their existing validation.
        if "binList" in config:
            config["binList"] = finalize_binary_list(legacy)
        return
    levels = config["levelBinList"]
    if not isinstance(legacy, list) or not isinstance(levels, list):
        raise ValueError("Local binList and levelBinList must be arrays")
    if any(is_level_entry(entry) for entry in legacy):
        raise ValueError("Local binList must not expose level entries to old composite")
    if any(not is_level_entry(entry) for entry in levels):
        raise ValueError("Local levelBinList must contain only level entries")
    # Reuse exact legacy-key and platform matching; discard its unified layout.
    finalize_binary_list(legacy + levels)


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
