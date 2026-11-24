# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify an approved deployment record against a RUN and its selected OPP provider."""

import argparse
import hashlib
import json
from pathlib import Path
import os
import sys


REQUIRED_ROLES = {"proto", "tiling", "kernel_index", "kernel_binary"}
REQUIRED_CHECKS = {"schema", "attributes", "capabilities", "abi", "device_numerics"}


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(audit, approval, run, opp, soc):
    package_digest = sha256(run)
    if (
        audit.get("run_sha256") != package_digest
        or approval.get("run_sha256") != package_digest
    ):
        raise ValueError("the audit and approval must identify the exact RUN")
    if approval.get("schema") != 1 or not approval.get("evidence_id"):
        raise ValueError("missing approved device evidence")
    priority_file = opp / "vendors/config.ini"
    priority_digest = sha256(priority_file) if priority_file.is_file() else None
    if approval.get("vendor_priority_sha256") != priority_digest:
        raise ValueError(
            "vendor priority changed; revalidate the selected execution providers"
        )
    if approval.get("custom_opp_path", "") != os.environ.get(
        "ASCEND_CUSTOM_OPP_PATH", ""
    ):
        raise ValueError("ASCEND_CUSTOM_OPP_PATH differs from approved evidence")
    required = set(audit["external_exec_candidates"])
    records = {}
    for record in approval["providers"]:
        if record["soc"] == soc:
            if record["op_type"] in records:
                raise ValueError(
                    f"multiple provider records for {record['op_type']} on {soc}"
                )
            records[record["op_type"]] = record
    # An approval may list additional execution edges that static analysis
    # could not identify (for example a runtime fallback).
    if required - records.keys():
        raise ValueError(
            f"uncertified external execution on {soc}: {sorted(required - records.keys())}"
        )
    for op_type, record in records.items():
        if not REQUIRED_CHECKS.issubset(record["verified_checks"]) or not record.get(
            "runtime_provider"
        ):
            raise ValueError(f"incomplete contract evidence for {op_type} on {soc}")
        roles = set()
        for item in record["artifacts"]:
            if item["role"] in roles:
                raise ValueError(
                    f"duplicate provider artifact role for {op_type}: {item['role']}"
                )
            roles.add(item["role"])
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(
                    f"provider path must be relative to the OPP root: {relative}"
                )
            candidate = (opp / relative).resolve(strict=True)
            candidate.relative_to(opp)
            if not candidate.is_file() or sha256(candidate) != item["sha256"]:
                raise ValueError(
                    f"provider artifact does not match approved evidence: {candidate}"
                )
        if not REQUIRED_ROLES.issubset(roles):
            raise ValueError(
                f"missing provider artifact roles for {op_type}: {sorted(REQUIRED_ROLES - roles)}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--opp-root", type=Path, required=True)
    parser.add_argument("--soc", required=True)
    parser.add_argument(
        "--fresh-install",
        action="store_true",
        help="Refuse an overlay installation into an existing vendor directory.",
    )
    args = parser.parse_args()
    try:
        audit = read_json(args.audit)
        opp = args.opp_root.resolve(strict=True)
        verify(audit, read_json(args.approval), args.run, opp, args.soc)
        if args.fresh_install:
            name = audit["vendor"]
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError("invalid audited vendor directory")
            old_vendor = opp / "vendors" / name
            if old_vendor.exists() or old_vendor.is_symlink():
                raise ValueError(
                    f"vendor already installed; uninstall it before a mode change: {old_vendor}"
                )
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(1, f"operator deployment approval: {error}\n")
    print(f"Approved provider artifacts verified for {args.soc}", file=sys.stdout)


if __name__ == "__main__":
    main()
