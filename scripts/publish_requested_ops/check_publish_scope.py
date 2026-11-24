# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Audit requested-op build inputs and an extracted custom RUN package."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

from prepare_private_source import mask_comments, remove_registrations
from check_dependency_contracts import sha256


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_lines(path):
    return set(filter(None, path.read_text(encoding="utf-8").splitlines()))


def require_subset(actual, allowed, label):
    extra = set(actual) - allowed
    if extra:
        raise ValueError(
            f"{label} contains undeclared entries: {', '.join(sorted(extra))}"
        )


def audit_sources(spec):
    types = read_lines(spec / "public-types.txt")
    private_types = read_lines(spec / "private-types.txt")
    requests = read_lines(spec / "public-ops.txt")
    if not requests:
        raise ValueError("publication has no explicitly requested operators")
    if requests & read_lines(spec / "private-ops.txt"):
        raise ValueError("public and private operator sets overlap")
    sources = {}
    registrations = 0
    execution_refs = set()
    for manifest in sorted(read_lines(spec / "sources.txt")):
        data = read_json(Path(manifest))
        if data.get("schema") != 1 or not data.get("entries"):
            raise ValueError(f"invalid source manifest: {manifest}")
        for entry in data["entries"]:
            original, copy = Path(entry["source"]), Path(entry["copy"])
            if original.resolve() == copy.resolve():
                raise ValueError(f"original is listed as a build copy: {original}")
            fingerprint = (entry["source_sha256"], entry["copy_sha256"], entry["scope"])
            if copy in sources:
                if sources[copy] != fingerprint:
                    raise ValueError(f"inconsistent source manifests for {copy}")
                continue
            sources[copy] = fingerprint
            if digest(original) != fingerprint[0] or digest(copy) != fingerprint[1]:
                raise ValueError(
                    f"source or filtered copy changed after configuration: {original} -> {copy}"
                )
            original_text = original.read_text(encoding="utf-8")
            clean = mask_comments(original_text)
            own_types = set(
                re.findall(r"\bOP_TYPE_REGISTER\s*\(\s*([A-Za-z_]\w*)", clean)
            )
            calls = re.findall(
                r"\bl0op\s*::\s*([A-Za-z_]\w*)\s*\(|"
                r"\b(?:ADD_TO_LAUNCHER_LIST_AICORE|ADD_TO_LAUNCHER_LIST_AICPU)\s*\(\s*([A-Za-z_]\w*)"
                r"|\b(?:es::)?Es([A-Za-z_]\w*)\s*\(",
                clean,
            )
            if entry["scope"] in ("public", "dependency"):
                execution_refs.update(
                    (
                        {next(value for value in call if value) for call in calls}
                        & private_types
                    )
                    - own_types
                )
            if entry["scope"] == "public":
                events = []
                remove_registrations(copy.read_text(encoding="utf-8"), types, events)
                for event in events:
                    if event["type"] in private_types:
                        raise ValueError(
                            f"public translation unit registers private OpType {event['type']}: {copy}"
                        )
                continue
            allowed = set() if entry["scope"] == "dependency" else types
            expected, observed = [], []
            remove_registrations(original_text, allowed, expected)
            remove_registrations(copy.read_text(encoding="utf-8"), allowed, observed)
            if expected != entry["registration_actions"]:
                raise ValueError(
                    f"registration rule or expected match count changed: {original}"
                )
            if observed != [event for event in expected if event["action"] == "keep"]:
                raise ValueError(
                    f"registration actions do not match the compiled copy: {copy}"
                )
            registrations += len(expected)
    return {
        "source_copies": len(sources),
        "registration_actions": registrations,
        "external_exec_candidates": sorted(execution_refs),
    }


PROTO_TYPE = re.compile(r"\bREG_OP\s*\(\s*([A-Za-z_]\w*)")


def audit_payload(spec, vendor, nm, readelf):
    public_types = read_lines(spec / "public-types.txt")
    private_ops = read_lines(spec / "private-ops.txt")
    map_file = spec / "private-api.map"
    private_api = (
        set(re.findall(r"\baclnn[A-Z]\w*", map_file.read_text(encoding="utf-8")))
        if map_file.exists()
        else set()
    )
    if not vendor.is_dir() or not any(vendor.iterdir()):
        raise ValueError(f"missing extracted vendor payload: {vendor}")
    found = {
        "elf_files": 0,
        "opinfo_files": 0,
        "kernel_indexes": 0,
        "proto_types": set(),
    }
    for path in vendor.rglob("*"):
        relative = path.relative_to(vendor)
        if path.is_symlink():
            try:
                path.resolve(strict=True).relative_to(vendor.resolve())
            except (OSError, ValueError) as error:
                raise ValueError(
                    f"unsafe or dangling package symlink: {relative}"
                ) from error
        if not path.is_file():
            continue
        if path.name.endswith("ops-info.json"):
            info = read_json(path)
            if not isinstance(info, dict):
                raise ValueError(f"unsupported opinfo format: {relative}")
            require_subset(info, public_types, str(relative))
            found["opinfo_files"] += 1
        if path.name == "binary_info_config.json":
            index = read_json(path)
            if not isinstance(index, dict):
                raise ValueError(f"unsupported kernel index format: {relative}")
            require_subset(index, public_types, str(relative))
            found["kernel_indexes"] += 1
        if path.suffix in (".json", ".o", ".py") and any(
            p in private_ops for p in relative.parts
        ):
            if "kernel" in relative.parts or "dynamic" in relative.parts:
                raise ValueError(f"private execution resource in package: {relative}")
        if "dynamic" in relative.parts and path.stem in private_ops:
            raise ValueError(f"private dynamic entry in package: {relative}")
        if "op_proto" in relative.parts and path.suffix in (".h", ".hpp"):
            types = set(
                PROTO_TYPE.findall(mask_comments(path.read_text(encoding="utf-8")))
            )
            require_subset(types, public_types, str(relative))
            found["proto_types"].update(types)
        if "op_api" in relative.parts and path.suffix == ".h":
            api = set(
                re.findall(
                    r"\baclnn[A-Z]\w*\s*(?=\()",
                    mask_comments(path.read_text(encoding="utf-8")),
                )
            )
            if {name.strip() for name in api} & private_api:
                raise ValueError(
                    f"private ACLNN declaration in public header: {relative}"
                )

        if not re.search(r"\.so(?:\.|$)", path.name):
            continue
        with path.open("rb") as stream:
            if stream.read(4) != b"\x7fELF":
                continue
        found["elf_files"] += 1
        if "op_api" in relative.parts:
            output = subprocess.check_output(
                [nm, "-D", "--defined-only", "--format=posix", str(path)], text=True
            )
            symbols = {
                line.split()[0].split("@")[0]
                for line in output.splitlines()
                if line.split()
            }
            if symbols & private_api:
                raise ValueError(
                    f"private ACLNN dynamic exports in {relative}: {sorted(symbols & private_api)}"
                )
        if "op_proto" in relative.parts:
            output = subprocess.check_output([readelf, "-d", str(path)], text=True)
            if re.search(r"\(NEEDED\).*libproto_[^ ]+_cust\.so", output):
                raise ValueError(
                    f"runtime ELF links to ES codegen-only proto: {relative}"
                )
    if not found["elf_files"]:
        raise ValueError("the extracted package contains no ELF shared libraries")
    found["proto_types"] = sorted(found["proto_types"])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--readelf", default="readelf")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        result = audit_sources(args.spec)
        if args.vendor is not None:
            result.update(audit_payload(args.spec, args.vendor, args.nm, args.readelf))
            result["vendor"] = args.vendor.name
        if args.run is not None:
            result["run_sha256"] = sha256(args.run)
        if args.report:
            args.report.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
        print(json.dumps(result))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"operator publication audit: {error}\n")


if __name__ == "__main__":
    main()
