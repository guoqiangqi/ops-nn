#!/usr/bin/env python3
"""Check the production Query guard order and run a host-only RWLock regression."""

from pathlib import Path
import subprocess
import tempfile


repo = Path(__file__).resolve().parents[2]
source_path = repo / "common/src/op_host/bank_mgr/runtime_bank_manager.cpp"
source = source_path.read_text(encoding="utf-8")
signature = "Status RuntimeBankManager::Query(const void* src, size_t src_len"
start = source.index(signature)
body_start = source.index("{", start)
depth = 0
body_end = None
for pos in range(body_start, len(source)):
    if source[pos] == "{":
        depth += 1
    elif source[pos] == "}":
        depth -= 1
        if depth == 0:
            body_end = pos
            break
assert body_end is not None, "could not find the end of RuntimeBankManager::Query"
body = source[body_start:body_end]
guard = body.index("src_len > UINT32_MAX")
read_lock = body.index("rwlock_.rdlock()")
assert guard < read_lock, "the src_len guard must execute before acquiring rwlock_"

with tempfile.TemporaryDirectory(prefix="query-lock-guard-") as temp_dir:
    executable = Path(temp_dir) / "query_lock_guard_test"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-pthread",
            f"-I{repo / 'common/inc'}",
            str(repo / "common/src/op_host/bank_mgr/lock.cpp"),
            str(Path(__file__).with_name("query_lock_guard_test.cpp")),
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([str(executable)], check=True, timeout=5)

print("production guard order and host RWLock regression passed")
