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


def _mix_covers_vector(legacy, grade, load_descriptor):
    """Prove the container exception from compiler metadata, not index labels."""
    if load_descriptor is None:
        return False
    parent = load_descriptor(legacy)
    child = load_descriptor(grade)
    if (
        parent.get("coreType") != "MIX"
        or parent.get("taskRation") != "tilingKey"
        or child.get("coreType") != "VectorCore"
        or parent.get("binFileName") not in child.get("legacyCompatibilityOutputs", [])
    ):
        return False

    def instances(description):
        result = {}
        for instance in description.get("kernelList", []):
            key = instance.get("tilingKey")
            if key is None:
                # Pure-vector descriptions use the generated symbol suffix.
                key = instance.get("kernelName", "").rsplit("_", 1)[-1]
            try:
                key = int(key)
            except (TypeError, ValueError):
                return {}
            if key in result:
                return {}
            result[key] = instance
        return result

    parent_instances, child_instances = instances(parent), instances(child)
    return bool(child_instances) and all(
        key in parent_instances
        and parent_instances[key].get("kernelType") == "MIX_AIC"
        and parent_instances[key].get("taskRation") == "0:1"
        for key in child_instances
    )


def finalize_binary_list(entries, load_descriptor=None):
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

    def companion(legacy_key, entry):
        if (legacy_key, platform(entry)) in legacy_keys:
            return True
        if entry.get("coreType") != 2 or entry.get("multiKernelType") is not None:
            return False
        # Only a proven vector-only per-key subset of a MIX container is an
        # exception. Ordinary MIX, cube work, missing metadata and reverse
        # coverage stay invalid. Nothing is added to the serialized schema.
        return any(
            platform(legacy) == (0, 1, entry.get("opMode"))
            and legacy_key in legacy.get("simplifiedKey", [])
            and _mix_covers_vector(legacy, entry, load_descriptor)
            for legacy in legacy_entries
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
            if not companion(legacy_key, entry):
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


def _local_support_identity(entry):
    # Paths, grade metadata and compile-request tiling filters are not support
    # domains. Keep all fields that affect composite tensor/attribute matching.
    names = (
        "inputs",
        "outputs",
        "attrs",
        "implMode",
        "simplifiedKeyMode",
        "optionalInputMode",
        "optionalOutputMode",
        "dynamicParamMode",
        "int64Mode",
        "coreType",
        "multiKernelType",
        "opMode",
    )
    return json.dumps({name: entry.get(name) for name in names}, sort_keys=True)


def _local_boolean(entry):
    value = entry.get("deterministic", "ignore")
    if value is True or value == "true":
        return True
    if value is False or value == "false":
        return False
    return None


def _local_path(entry):
    path = entry.get("binInfo", {}).get("jsonFilePath")
    if not isinstance(path, str) or ".json" not in path:
        raise ValueError(
            "Local parent/grade requires binInfo.jsonFilePath containing .json"
        )
    return path


def _validate_nested_operator_index(config):
    entries = config.get("binList", [])
    if not isinstance(entries, list):
        raise ValueError("Local binList must be an array")
    nested = [entry for entry in entries if "deterministicLevelBinInfo" in entry]
    if not nested:
        return
    if config.get("simplifiedKeyMode") == 2 or any(
        entry.get("simplifiedKeyMode") == 2 for entry in entries
    ):
        raise ValueError(
            "Nested deterministic levels do not support customized key mode 2"
        )
    for entry in nested:
        parent_flag = _local_boolean(entry)
        if parent_flag is None:
            raise ValueError(
                "deterministicLevelBinInfo requires an explicit boolean parent"
            )
        _local_path(entry)
        children = entry["deterministicLevelBinInfo"]
        if not isinstance(children, list) or not children:
            raise ValueError("deterministicLevelBinInfo must be a nonempty array")
        covered = set()
        for child in children:
            if not isinstance(child, dict):
                raise ValueError("Nested deterministic level child must be an object")
            levels = child.get("levels")
            if (
                not isinstance(levels, list)
                or not levels
                or any(
                    type(level) is not int or level not in range(4) for level in levels
                )
                or len(set(levels)) != len(levels)
                or covered.intersection(levels)
            ):
                raise ValueError(
                    "Nested levels must be unique non-overlapping integers in 0..3"
                )
            if any((level != 0) != parent_flag for level in levels):
                raise ValueError(
                    "Nested levels conflict with parent deterministic flag"
                )
            covered.update(levels)
            path = child.get("jsonFilePath")
            if not isinstance(path, str) or ".json" not in path:
                raise ValueError("Nested child requires jsonFilePath containing .json")


def finalize_operator_index(config):
    """Publish legacy boolean parents with nested deterministic-level children.

    levelBinList is an internal collection format only. Old composite sees the
    boolean parents; new composite can select children without duplicate keys.
    False parents expose level zero; true parents expose positive levels. Old
    readers keep using each parent's complete legacy object.
    """
    import copy

    if "levelBinList" not in config:
        _validate_nested_operator_index(config)
        return
    # Validate the full staged closure before changing the caller's output.
    _validate_nested_operator_index(config)
    validate_operator_index(config)
    parents = copy.deepcopy(config.get("binList", []))
    grades = config["levelBinList"]
    by_parent = {}
    for grade in grades:
        index_list_name(grade, "binList")
        _local_path(grade)
        identity = _local_support_identity(grade)
        stripped = set()
        for key in grade["simplifiedKey"]:
            parts = key.split("/", 2)
            stripped.add("/".join((parts[0], parts[1].rsplit(",dt=", 1)[0], parts[2])))
        matches = [
            (idx, parent)
            for idx, parent in enumerate(parents)
            if _local_support_identity(parent) == identity
            and stripped.issubset(set(parent.get("simplifiedKey", [])))
        ]
        paths = {_local_path(parent) for _, parent in matches}
        if len(paths) != 1:
            raise ValueError(
                "Missing or ambiguous local legacy companion support domain"
            )
        levels = grade["deterministicLevels"]
        for idx, parent in matches:
            parent_flag = _local_boolean(parent)
            if parent_flag is not None and parent_flag != (levels[0] != 0):
                raise ValueError(
                    "Level group conflicts with legacy parent deterministic flag"
                )
            by_parent.setdefault(idx, []).append(
                {
                    "levels": list(levels),
                    "jsonFilePath": _local_path(grade),
                }
            )

    output = []
    for idx, parent in enumerate(parents):
        children = by_parent.get(idx, [])
        if not children:
            output.append(parent)
            continue
        existing = parent.get("deterministicLevelBinInfo", [])
        # Incremental producers may read a previously finalized index before
        # collecting the same task again. Identical children are idempotent;
        # conflicting paths/overlaps remain invalid in the final validator.
        combined = []
        for child in existing + children:
            if child not in combined:
                combined.append(child)
        children = combined
        parent_flag = _local_boolean(parent)
        flags = (False, True) if parent_flag is None else (parent_flag,)
        for flag in flags:
            entry = copy.deepcopy(parent)
            entry["deterministic"] = "true" if flag else "false"
            if parent_flag is None:
                entry["simplifiedKey"] = [
                    key
                    for key in parent["simplifiedKey"]
                    if key.split("/", 2)[1].startswith(f"d={int(flag)},")
                ]
            entry.pop("deterministicLevelBinInfo", None)
            selected = [
                child for child in children if (child["levels"][0] != 0) == flag
            ]
            if selected:
                entry["deterministicLevelBinInfo"] = selected
            output.append(entry)
    unique = {}
    for parent in output:
        identity = json.dumps(
            {
                key: value
                for key, value in parent.items()
                if key != "deterministicLevelBinInfo"
            },
            sort_keys=True,
        )
        if identity not in unique:
            unique[identity] = parent
            continue
        target = unique[identity]
        for child in parent.get("deterministicLevelBinInfo", []):
            children = target.setdefault("deterministicLevelBinInfo", [])
            if child not in children:
                children.append(child)
    published = {key: value for key, value in config.items() if key != "levelBinList"}
    published["binList"] = list(unique.values())
    _validate_nested_operator_index(published)
    config.clear()
    config.update(published)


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
