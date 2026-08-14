#!/usr/bin/env python3
"""Post-compile hook: inject optionalInputMode into kernel_meta JSON files.

CANN compiler does not write "optionalInputMode" into the compilation
artifact JSON. TTK reads this field to decide whether to filter None
inputs before passing to the kernel. Without it, TTK defaults to
"no_placeholder" and strips None inputs, causing parameter count mismatch
("CCE Expects 10 arguments, received 9") for operators with optional inputs.

This script scans kernel_meta/*.json and injects:
  "optionalInputMode": "gen_placeholder"
when the JSON has 10+ parameters (this op has 5 inputs including 2 optional).

Usage: python3 inject_optional_placeholder.py [kernel_meta_dir]
"""

import json
import os
import sys
import glob


def inject(path):
    with open(path, "r") as f:
        data = json.load(f)

    if "optionalInputMode" in data:
        return False

    params = data.get("parameters", [])
    if len(params) < 10:
        return False

    data["optionalInputMode"] = "gen_placeholder"
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return True


if __name__ == "__main__":
    km_dir = sys.argv[1] if len(sys.argv) > 1 else "kernel_meta"
    count = 0
    for jp in glob.glob(os.path.join(km_dir, "*.json")):
        if inject(jp):
            count += 1
            print(f"  Injected: {os.path.basename(jp)}")
    print(f"Done: {count} files patched")
