# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU-only regression checks for the standalone CANNBotDSL package project."""

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

PROJECT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ds41_native_build", PROJECT / "build.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


@pytest.mark.parametrize("value", ["0", "-1", "bad"])
def test_native_jobs_reject_invalid_counts(value):
    with pytest.raises(SystemExit):
        builder.parse_args(["--jobs", value])


@pytest.mark.parametrize(
    "cpus,memory_gib,requested,expected",
    [(1, 128, "auto", 1), (4, 128, "auto", 1), (8, 128, "auto", 2),
     (32, 128, "auto", 8), (256, 1024, "auto", 32),
     (64, 18, "auto", 4), (64, 5, "auto", 1),
     (64, None, "auto", 1), (2, 128, 32, 2), (64, 10, 32, 2),
     (64, 128, 1, 1)],
)
def test_native_jobs_respect_small_hosts_and_memory(
    monkeypatch, cpus, memory_gib, requested, expected
):
    memory = None if memory_gib is None else memory_gib * 1024**3
    monkeypatch.setattr(builder, "native_build_resources", lambda: (cpus, memory))
    assert builder.native_compile_jobs(requested) == expected


@pytest.mark.parametrize("version", [1, 2])
def test_native_resources_respect_affinity_and_cgroup_ancestors(monkeypatch, version):
    monkeypatch.setattr(builder.os, "cpu_count", lambda: 64)
    monkeypatch.setattr(builder.os, "sched_getaffinity", lambda _: set(range(8)))
    monkeypatch.setattr(
        builder, "_cgroup_directories", lambda _: {Path("/outer"), Path("/inner")}
    )
    data = {"/proc/meminfo": "MemAvailable: 33554432 kB"}
    if version == 2:
        data.update(
            {
                "/outer/cpu.max": "200000 100000",
                "/inner/cpu.max": "max 100000",
                "/outer/memory.max": str(8 * 1024**3),
                "/outer/memory.current": str(2 * 1024**3),
            }
        )
    else:
        data.update(
            {
                "/outer/cpu.cfs_quota_us": "200000",
                "/outer/cpu.cfs_period_us": "100000",
                "/inner/cpu.cfs_quota_us": "-1",
                "/inner/cpu.cfs_period_us": "100000",
                "/outer/memory.limit_in_bytes": str(8 * 1024**3),
                "/outer/memory.usage_in_bytes": str(2 * 1024**3),
            }
        )
    monkeypatch.setattr(builder, "_read_text", lambda path: data.get(str(path), ""))
    assert builder.native_build_resources() == (2, 6 * 1024**3)


def test_native_cgroup_membership_includes_ancestors(monkeypatch):
    monkeypatch.setattr(builder, "_read_text", lambda _: "0::/parent/child\n")
    directories = builder._cgroup_directories("cpu")
    assert {
        Path("/sys/fs/cgroup"),
        Path("/sys/fs/cgroup/parent"),
        Path("/sys/fs/cgroup/parent/child"),
    } <= directories
    monkeypatch.setattr(builder, "_read_text", lambda _: "0::/../../parent/child\n")
    assert Path("/sys/fs/cgroup/parent/child") in builder._cgroup_directories("cpu")


@pytest.mark.parametrize("jobs", [1, 2, 4, 16, 32])
def test_native_schedule_covers_each_export_shard_once(jobs):
    schedule = builder.flash_kda_compile_schedule(
        builder.OPS_ROOT / "flash_kda_grad", jobs
    )
    assert len(schedule) == jobs
    assert sorted(shard for assigned in schedule for shard in assigned) == list(
        range(72)
    )
    # Start with the more expensive recompute/mixed variants.
    if jobs > 1:
        assert all(36 <= assigned[0] < 66 for assigned in schedule[: min(jobs, 6)])


def test_native_two_workers_share_expensive_cube_mixed_recompute_variants():
    schedule = builder.flash_kda_compile_schedule(
        builder.OPS_ROOT / "flash_kda_grad", 2
    )
    # These six branches dominated the measured small-host cold-build tail.
    expensive = {40, 45, 50, 55, 60, 65}
    assert [len(expensive.intersection(shards)) for shards in schedule] == [3, 3]


def test_native_package_count_matches_actual_full_and_sharded_export():
    """Execute the real export loops, substituting only device compilation."""
    source = builder.OPS_ROOT / "flash_kda_grad/flash_kda_grad.py"
    names = {
        "_backward_variants", "_scalar_replay_variants",
        "_export_recompute_programs", "export_flash_kda_grad",
    }
    nodes = [n for n in ast.parse(source.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    for node in nodes:
        node.decorator_list = []
    requests = []
    program = SimpleNamespace(close=lambda: None)

    def compile_saved(*variant, deterministic=False, plan_parts=0):
        requests.append(("saved", variant, plan_parts, deterministic))
        return program

    def compile_other(function, *args):
        requests.append((function, *args))
        return program

    namespace = {
        "_compile_backward_program": compile_saved,
        "_close_backward_program": lambda entry: None,
        "_RecomputeBackward": lambda: SimpleNamespace(run="recompute"),
        "_recompute_dynamic_compile_request": lambda *v, deterministic=False, plan_parts=0: ((v, plan_parts, deterministic), ()),
        "_scalar_replay_compile_request": lambda *v: ((v,), ()),
        "_run_scalar_gradient_replay": "scalar",
        "cannbotdsl": SimpleNamespace(compile=compile_other),
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    namespace["_backward_export_shard"] = lambda: (0, 1)
    namespace["export_flash_kda_grad"]()
    complete = list(requests)
    assert len(set(complete)) == len(complete) == builder.FLASH_KDA_NATIVE_PROVIDER_COUNT
    requests.clear()
    for shard in range(72):
        namespace["_backward_export_shard"] = lambda shard=shard: (shard, 72)
        namespace["export_flash_kda_grad"]()
    assert sorted(requests) == sorted(complete)


def _fake_kdag_native_part(path, indices, flat=False):
    path.mkdir()
    index = {}
    for number in indices:
        key = f"key{number:03d}"
        base = f"variants/{key}" if flat else f"operators/flash_kda_grad/variants/{key}"
        (path / base).mkdir(parents=True)
        (path / base / "provider.so").write_bytes(f"provider {number}".encode())
        (path / base / "provider.so.meta.json").write_text("{}")
        descriptor = dict(
            binary_key=key,
            target="dav-3510",
            binary=base + "/provider.so",
            sidecar=base + "/provider.so.meta.json",
        )
        (path / base / "variant.json").write_text(json.dumps(descriptor))
        index[key] = dict(descriptor=base + "/variant.json")
    (path / "index.json").write_text(json.dumps(index))
    inventory = dict(
        name="flash_kda_grad",
        requests=len(index),
        variants=index,
        artifacts=list(index),
        sources=[dict(function="export")],
    )
    inventory_path = path / "operators/flash_kda_grad/operator.json"
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    inventory_path.write_text(json.dumps(inventory))
    manifest = dict(
        schema_version=1,
        target="dav-3510",
        binary_key_schema=1,
        host_abi_version=1,
        index="index.json",
        files={
            str(f.relative_to(path)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in path.rglob("*")
            if f.is_file()
        },
    )
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


@pytest.mark.parametrize("flat", [False, True])
def test_native_merge_preserves_inventory_and_validates_all_hashes(tmp_path, flat):
    parts = [
        _fake_kdag_native_part(tmp_path / "a", range(40), flat=flat),
        _fake_kdag_native_part(tmp_path / "b", range(40, 222), flat=flat),
    ]
    output = builder.merge_flash_kda_native(parts, tmp_path / "merged")
    manifest = json.loads((output / "manifest.json").read_text())
    for relative, digest in manifest["files"].items():
        assert hashlib.sha256((output / relative).read_bytes()).hexdigest() == digest
    index = json.loads((output / "index.json").read_text())
    task = json.loads((output / "operators/flash_kda_grad/operator.json").read_text())
    assert len(index) == task["requests"] == len(task["artifacts"]) == 222
    assert task["variants"] == index


@pytest.mark.parametrize("problem", ["corrupt", "missing", "duplicate", "target", "unlisted_inventory", "path"])
def test_native_merge_rejects_incomplete_or_inconsistent_artifacts(tmp_path, problem):
    parts = [
        _fake_kdag_native_part(tmp_path / "a", range(40)),
        _fake_kdag_native_part(tmp_path / "b", range(40, 222)),
    ]
    manifest_file = parts[0] / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    if problem == "corrupt":
        next(parts[0].rglob("provider.so")).write_bytes(b"corrupt")
    elif problem == "missing":
        parts.pop()
    elif problem == "duplicate":
        parts.append(parts[0])
    elif problem == "target":
        manifest["target"] = "dav-2201"
    elif problem == "unlisted_inventory":
        del manifest["files"]["index.json"]
    elif problem == "path":
        manifest["files"]["../outside"] = "bad"
    manifest_file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        builder.merge_flash_kda_native(parts, tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("count", [78, 114, 221, 223])
def test_native_merge_rejects_wrong_provider_count(tmp_path, count):
    part = _fake_kdag_native_part(tmp_path / "part", range(count))
    with pytest.raises(ValueError, match=rf"requests={count}, providers={count}; expected 222"):
        builder.merge_flash_kda_native([part], tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("partial,requested", [("0/1", 1), ("1/8", "auto")])
def test_native_serial_and_explicit_partial_exports_keep_sdk_route(
    tmp_path, monkeypatch, partial, requested
):
    import cannbotdsl.aot as aot

    calls = []
    monkeypatch.setenv("CANNBOTDSL_FLASH_KDA_GRAD_EXPORT_SHARD", partial)
    monkeypatch.setattr(builder, "native_compile_jobs", lambda _: 1)
    monkeypatch.setattr(
        aot, "build", lambda **kwargs: calls.append(kwargs) or kwargs["output"]
    )
    output = tmp_path / "output"
    assert (
        builder.build_native(
            tmp_path / "sources",
            ["flash_kda_grad"],
            output,
            tmp_path / "work",
            "dav-3510",
            requested,
        )
        == output
    )
    assert len(calls) == 1 and calls[0]["operators"] == ["flash_kda_grad"]


def test_native_worker_failure_stops_compiler_groups_before_merge(
    tmp_path, monkeypatch
):
    work = tmp_path / "work"
    work.mkdir()
    final = tmp_path / "stage" / "final"
    final.mkdir(parents=True)
    stopped = []
    processes = []

    class Process:
        def __init__(self, *args, **kwargs):
            self.pid = 100 + len(processes)
            self.waited = False
            assert kwargs["start_new_session"]
            assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
            processes.append(self)

        def poll(self):
            return 1 if self.pid == 100 else None

        def wait(self, timeout=None):
            self.waited = True
            return 1

    monkeypatch.setattr(builder, "flash_kda_compile_schedule", lambda *args: [[0], [1]])
    monkeypatch.setattr(builder.subprocess, "Popen", Process)
    monkeypatch.setattr(
        builder.os, "killpg", lambda pid, sig: stopped.append((pid, sig))
    )
    monkeypatch.setattr(
        builder,
        "merge_flash_kda_native",
        lambda *args: pytest.fail("Failed workers must not publish a package"),
    )
    with pytest.raises(RuntimeError, match="worker 0 exited 1"):
        builder.build_flash_kda_parallel(
            tmp_path / "sources", final / "native", work, "dav-3510", 2
        )
    assert all(process.waited for process in processes)
    assert {pid for pid, _ in stopped} == {100, 101}
    assert not (final / "native").exists()


def _assert_catalog_exports(operators, sources):
    """Each selected task must be exported by its own declared source set."""
    from cannbotdsl.aot.publication import _declares_registration

    exports_by_source = {}
    for source in sources.glob("*.py"):
        exports = set()
        if _declares_registration(source, {"export"}):
            for node in ast.walk(ast.parse(source.read_text())):
                if isinstance(node, ast.FunctionDef):
                    for decorator in node.decorator_list:
                        if not isinstance(decorator, ast.Call):
                            continue
                        function = decorator.func
                        if isinstance(function, ast.Name):
                            name = function.id
                        elif isinstance(function, ast.Attribute):
                            name = function.attr
                        else:
                            continue
                        if name == "export":
                            exports.add(ast.literal_eval(decorator.args[0]))
        exports_by_source[source.name] = exports
    for operator, filenames in operators.items():
        declared = set().union(
            *(exports_by_source.get(name, set()) for name in filenames)
        )
        assert operator in declared, (
            f"Catalog operator {operator!r} has no matching export in its declared "
            f"sources {filenames!r}; found {sorted(declared)!r}"
        )


def test_catalog_exports_and_staged_resources(tmp_path, monkeypatch):
    operators, _ = builder.load_catalog()
    sources = tmp_path / "sources"
    builder.materialize_flat_sources(sources, list(operators), operators)
    _assert_catalog_exports(operators, sources)
    package = tmp_path / "package"
    builder.stage_python_package(package, list(operators), operators, sources)
    for source in sources.glob("*.py"):
        assert (
            package / "src" / "ops" / source.name
        ).read_bytes() == source.read_bytes()
    import cannbotdsl.aot as aot

    calls = []
    monkeypatch.setattr(aot, "register_directory", lambda *args: calls.append(args))
    init = package / "src" / "ops" / "__init__.py"
    exec(
        compile(init.read_text(), str(init), "exec"),
        {"__package__": "ops", "__file__": str(init)},
    )
    assert calls == [(package / "src" / "ops" / "_native",)]


@pytest.mark.parametrize("problem", ["missing", "swapped_sources"])
def test_catalog_rejects_missing_or_misassigned_exports(tmp_path, problem):
    (tmp_path / "first.py").write_text(
        'from cannbotdsl.aot import export\n@export("second")\ndef collect():\n    pass\n'
    )
    if problem == "missing":
        operators = {"first": ["first.py"]}
    else:
        (tmp_path / "second.py").write_text(
            'from cannbotdsl.aot import export\n@export("first")\ndef collect():\n    pass\n'
        )
        operators = {"first": ["first.py"], "second": ["second.py"]}
    with pytest.raises(
        AssertionError, match="no matching export in its declared sources"
    ):
        _assert_catalog_exports(operators, tmp_path)


def test_catalog_allows_auxiliary_exports_without_selecting_them(tmp_path):
    from cannbotdsl.aot.collection import discover

    marker = tmp_path / "selected"
    (tmp_path / "public.py").write_text(
        "from pathlib import Path\nfrom cannbotdsl.aot import export\n"
        '@export("public")\ndef collect():\n'
        f'    Path({str(marker)!r}).write_text("public")\n'
    )
    (tmp_path / "template.py").write_text(
        'from cannbotdsl.aot import export\n@export("template")\ndef collect():\n'
        '    raise AssertionError("Unselected auxiliary export was invoked")\n'
    )
    operators = {"public": ["public.py", "template.py"]}
    _assert_catalog_exports(operators, tmp_path)
    with discover(collectors=tmp_path, operators=list(operators)) as tasks:
        assert set(tasks) == {"public"}
        tasks["public"]()
    assert marker.read_text() == "public"


@pytest.fixture
def runner(tmp_path):
    project = tmp_path / "net" / "native_package"
    project.mkdir(parents=True)
    shutil.copy2(PROJECT / "run-build.sh", project / "run-build.sh")
    cann_env = tmp_path / "set_env.sh"
    cann_env.write_text("# test CANN environment\n")
    fake_python = tmp_path / "python"
    fake_python.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['BUILD_LOG'], 'a') as f:\n"
        "    f.write(json.dumps([sys.argv[1:], os.environ.get('PYTHONPATH')]) + '\\n')\n"
    )
    fake_python.chmod(0o755)
    log = tmp_path / "log"
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in ("CANNBOTDSL_ROOT", "CANNBOTDSL_WHEEL", "OPKIT_ROOT", "OPKIT_WHEEL")
    }
    env.update(CANN_ENV=str(cann_env), PYTHON=str(fake_python), BUILD_LOG=str(log))

    def run():
        return subprocess.run(
            ["bash", str(project / "run-build.sh"), "--group", "ds41"],
            env=env,
            capture_output=True,
            text=True,
        )

    return project, env, log, run


def test_dsl_discovery_and_cache_invalidation(runner):
    project, env, log, run = runner
    dsl = project.parent / "cannbotdsl-0.8-py3-none-any.whl"
    dsl.write_text("dsl")
    # Stale OpKit settings must not require or install a separate distribution.
    env["OPKIT_WHEEL"] = "/missing/opkit.whl"
    for _ in range(2):
        result = run()
        assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in log.read_text().splitlines()]
    installs = [args for args, _ in records if args[:3] == ["-m", "pip", "install"]]
    assert len(installs) == 1
    assert Path(installs[0][-1]).resolve() == dsl
    assert not any("opkit" in arg for arg in installs[0])
    first_site = records[-1][1]
    dsl.write_text("dsl-updated")
    result = run()
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert sum(args[:3] == ["-m", "pip", "install"] for args, _ in records) == 2
    assert records[-1][1] != first_site


@pytest.mark.parametrize("selection", ["explicit", "dsl_root"])
def test_external_dsl_wheel(runner, tmp_path, selection):
    project, env, log, run = runner
    location = tmp_path / "external" / "build" / "run" / "payload"
    location.mkdir(parents=True)
    wheel = location / "cannbotdsl-0.8-py3-none-any.whl"
    wheel.write_text("dsl")
    if selection == "explicit":
        env["CANNBOTDSL_WHEEL"] = str(wheel)
    else:
        env["CANNBOTDSL_ROOT"] = str(tmp_path / "external")
    result = run()
    assert result.returncode == 0, result.stderr
    assert json.loads(log.read_text().splitlines()[0])[0][-1] == str(wheel)


def test_missing_dsl_fails_before_install(runner):
    project, env, log, run = runner
    result = run()
    assert result.returncode != 0
    assert "CANNBOTDSL_WHEEL" in result.stderr
    assert not log.exists()


def test_build_wheel_contains_sources_and_native_resources(tmp_path, monkeypatch):
    """Build a real wheel while substituting only the device compiler."""
    import zipfile
    import cannbotdsl.aot as aot

    source = tmp_path / "example.py"
    source.write_text(
        'from cannbotdsl.aot import export\n@export("example")\ndef collect():\n    pass\n'
    )
    monkeypatch.setattr(builder, "_SOURCE_INDEX", {"example.py": source})
    monkeypatch.setattr(
        builder, "load_catalog", lambda: ({"example": ["example.py"]}, {})
    )
    # Avoid leaking main()'s process-wide environment into other tests.
    monkeypatch.setattr(
        builder,
        "configure_intermediate_environment",
        lambda work: work.mkdir(parents=True),
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    def compile_native(**kwargs):
        assert kwargs["operators"] == ["example"]
        assert kwargs["target"] == "dav-3510"
        assert (kwargs["collectors"] / "example.py").read_bytes() == source.read_bytes()
        output = kwargs["output"]
        variant = output / "operators" / "example" / "variants" / "key"
        variant.mkdir(parents=True)
        (output / "manifest.json").write_text("{}")
        (variant / "kernel.so").write_bytes(b"test binary")
        return output

    monkeypatch.setattr(aot, "build", compile_native)

    def compile_metadata(selected, output, work, target):
        root = output / "flash_kda_grad_metadata"
        root.mkdir(parents=True)
        (root / "metadata.so").write_bytes(b"test metadata binary")
        (root / "manifest.json").write_text('{"schema": 1}')

    monkeypatch.setattr(builder, "build_aicpu_metadata", compile_metadata)
    assert (
        builder.main(
            [
                "--operator",
                "example",
                "--output-root",
                str(tmp_path / "out"),
                "--work-root",
                str(tmp_path / "work"),
            ]
        )
        == 0
    )
    (wheel,) = (tmp_path / "out" / "operators" / "example" / "wheels").glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("ops/example.py") == source.read_bytes()
        assert (
            archive.read("ops/_native/operators/example/variants/key/kernel.so")
            == b"test binary"
        )
        assert archive.read("ops/_native/manifest.json") == b"{}"
        assert archive.read("ops/_aicpu/flash_kda_grad_metadata/metadata.so") == b"test metadata binary"
        assert archive.read("ops/_aicpu/flash_kda_grad_metadata/manifest.json") == b'{"schema": 1}'
        assert b"from cannbotdsl.aot import register_directory" in archive.read(
            "ops/__init__.py"
        )
        (metadata,) = (
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        assert "Requires-Dist: opkit" not in archive.read(metadata).decode()
        assert "Requires-Dist: cannbot-dsl>=0.8.0" in archive.read(metadata).decode()


def test_ds41_selection():
    operators, groups = builder.load_catalog()
    assert {
        "mqsmla",
        "qli",
        "qsli",
        "indexer_prologue_qw",
        "indexer_prologue_k",
        "engram_gate",
        "attn_epilogue",
    } <= set(operators)
    assert groups["ds41"] == [
        "mqsmla",
        "qli",
        "qsli",
        "indexer_prologue_qw",
        "indexer_prologue_k",
        "engram_gate",
        "attn_epilogue",
    ]
    assert builder.choose_operators(
        builder.parse_args(["--group", "ds41"]), operators, groups
    ) == (groups["ds41"], Path("groups/ds41"))
    with pytest.raises(ValueError, match="unknown group"):
        builder.choose_operators(
            builder.parse_args(["--group", "unknown"]), operators, groups
        )


@pytest.mark.parametrize("operator", ["qli", "qsli"])
def test_indexer_export_profiles(operator, monkeypatch):
    """Check collector routing without compiling or executing device kernels."""
    operators, _ = builder.load_catalog()
    source = builder.source_index()[operators[operator][0]]
    tree = ast.parse(source.read_text())
    collector = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == f"export_{operator}"
    )
    collector.decorator_list = []
    calls = []
    namespace = {
        "os": os,
        "TILE_N": 256,
        "clear_caches": lambda: None,
        "clear_tnd_caches": lambda: None,
        "_get_compiled_fused_runner": lambda *args: calls.append(("PA_BBND", args)),
        "_get_tnd_compiled_fused_runner": lambda *args: calls.append(("TND", args)),
    }
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    exec(
        compile(ast.Module(body=[collector], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    namespace[f"export_{operator}"]()
    assert len(calls) == 18
    assert {layout for layout, _ in calls} == {"PA_BBND", "TND"}
    for layout, config in calls:
        if operator == "qli":
            assert config[-2:] == (32, 6)
            assert config[9] in ((64, 128) if layout == "PA_BBND" else (256,))
        else:
            assert config[10] in ((64, 128) if layout == "PA_BBND" else (0,))


def test_attn_epilogue_export_profiles(monkeypatch, tmp_path):
    """Check the token/quota catalogue without compiling device kernels."""
    from types import SimpleNamespace

    operators, _ = builder.load_catalog()
    source = builder.source_index()[operators["attn_epilogue"][0]]
    tree = ast.parse(source.read_text())
    collector = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "export_attn_epilogue"
    )
    collector.decorator_list = []
    calls = []
    namespace = {
        "os": os,
        "common": SimpleNamespace(
            NG=8, F=4096, O_LORA=1024, DIM=5120, ProjectionShape=lambda *args: args
        ),
        # The real helper tiles T=257 into 288 rows; defaults use 16-row padding.
        "_row_extent": lambda block_num, t: (288 if t == 257 else (t + 15) // 16 * 16),
        "_compiled": lambda shape, m_pad, *, device, block_num: (
            calls.append((block_num, shape[0], m_pad))
            or SimpleNamespace(close=lambda: None)
        ),
        "_COMPILED": {},
    }
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    exec(
        compile(ast.Module(body=[collector], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    export_fn = namespace.get("export_attn_epilogue")
    assert export_fn is not None
    export_fn()
    assert len(calls) == 18
    assert sorted({quota for quota, _, _ in calls}) == [28, 32]
    assert {t for _, t, _ in calls} == {1, 72, 128, 256, 512, 1024, 2048, 4096, 8192}
    for _, t, m_pad in calls:
        assert m_pad == (t + 15) // 16 * 16

    calls.clear()
    profiles = tmp_path / "profiles.json"
    profiles.write_text(
        '{"attn_epilogue": [{"block_num": 32, "tokens": [72, 1000, 257]}]}'
    )
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(profiles))
    export_fn()
    assert calls == [(32, 72, 80), (32, 1000, 1008), (32, 257, 288)]


def _extract_export_collector(operator):
    """Return (source, collector) for one operator, decorator removed."""
    operators, _ = builder.load_catalog()
    source = builder.source_index()[operators[operator][0]]
    tree = ast.parse(source.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == f"export_{operator}":
            node.decorator_list = []
            return source, node
    raise AssertionError(f"export_{operator} collector not found in {source}")


def _exec_collector(source, collector, namespace):
    """Define the collector in the namespace, then invoke it once."""
    exec(
        compile(ast.Module(body=[collector], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    run_export = namespace.get(collector.name)
    assert callable(run_export)
    run_export()


def _recording_run_callable(calls, cache):
    """Record positional configs and park closable handles in the cache."""
    from types import SimpleNamespace

    def fake_get_run_callable(*args):
        calls.append(args)
        handle = SimpleNamespace(close=lambda: None)
        cache[args] = handle
        return handle

    return fake_get_run_callable


def test_engram_gate_default_profiles(monkeypatch):
    """Check the default token/quota/mask catalogue without device kernels."""
    calls = []
    cache = {}
    source, collector = _extract_export_collector("engram_gate")
    namespace = {
        "os": os,
        "_get_run_callable": _recording_run_callable(calls, cache),
        "_RUN_CALLABLE_CACHE": cache,
    }
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    _exec_collector(source, collector, namespace)
    assert len(calls) == 4
    assert sorted({call[4] for call in calls}) == [56, 64]
    assert {call[5] for call in calls} == {72}
    assert {call[6] for call in calls} == {False, True}
    assert all(call[:4] == (1.0e-6, 1.0e-6, 5120, 4) for call in calls)
    assert cache == {}


def test_engram_gate_profile_override(monkeypatch, tmp_path):
    """CANNBOTDSL_DS41_PROFILES replaces the default engram_gate catalogue."""
    calls = []
    cache = {}
    source, collector = _extract_export_collector("engram_gate")
    namespace = {
        "os": os,
        "_get_run_callable": _recording_run_callable(calls, cache),
        "_RUN_CALLABLE_CACHE": cache,
    }
    profiles = tmp_path / "profiles.json"
    profiles.write_text(
        '{"engram_gate": [{"max_blocks": 56, "tokens": [72, 100],'
        ' "has_mask": [false]}]}'
    )
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(profiles))
    _exec_collector(source, collector, namespace)
    assert [call[4:] for call in calls] == [(56, 72, False), (56, 100, False)]


def test_aicpu_metadata_resources_do_not_collide(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from cannbotdsl.aicpu import toolchain

    compiled_workdirs = []

    def compile_metadata(kernel, *, workdir, launch_mode, npu_arch):
        assert launch_mode == "interface"
        assert npu_arch == "dav-3510"
        work = Path(workdir)
        work.mkdir(parents=True)
        binary = work / "metadata_kernel.so"
        binary.write_text(work.name)
        compiled_workdirs.append(work)
        return SimpleNamespace(so_path=binary)

    module = SimpleNamespace(metadata_kernel=object(), _mqsmla_metadata_kernel=object())
    monkeypatch.setattr(builder.importlib, "import_module", lambda name: module)
    monkeypatch.setattr(toolchain, "compile_aicpu_kernel", compile_metadata)
    output = tmp_path / "aicpu"
    builder.build_aicpu_metadata(
        ["mqsmla", "qli", "qsli"], output, tmp_path / "work", "dav-3510"
    )
    assert len(set(compiled_workdirs)) == 3
    assert {path.name: path.read_text() for path in output.iterdir()} == {
        "mqsmla_metadata_kernel.so": "mqsmla",
        "metadata_kernel.so": "qli",
        "qsli_metadata_kernel.so": "qsli",
    }


def test_kdag_builds_packaged_metadata_with_its_manifest(tmp_path, monkeypatch):
    calls = []
    module = SimpleNamespace(
        build_packaged_aicpu=lambda output, target: calls.append((output, target))
    )
    original_import = builder.importlib.import_module
    monkeypatch.setattr(
        builder.importlib, "import_module",
        lambda name: module if name == "flash_kda_grad_metadata" else original_import(name),
    )
    output = tmp_path / "aicpu"
    builder.build_aicpu_metadata(["flash_kda_grad"], output, tmp_path / "work", "dav-3510")
    assert calls == [(output / "flash_kda_grad_metadata", "dav-3510")]


def test_list_without_frameworks(runner):
    project, env, log, _ = runner
    result = subprocess.run(
        ["bash", str(project / "run-build.sh"), "--list"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == 1
    assert records[0][0] == [str(project / "build.py"), "--list"]


def test_qsfa_export_profiles(monkeypatch):
    """Check all 48 public QSFA static profiles without compiling kernels."""
    from itertools import product

    operators, groups = builder.load_catalog()
    assert operators["qsfa"] == ["kv_quant_sparse_flash_attention.py"]
    assert "qsfa" in groups["k3"]
    source, collector = _extract_export_collector("qsfa")
    calls = []
    namespace = {
        "os": os,
        "_ADDR_VEC_MODES": ("off", "pipe", "local"),
        "clear_caches": lambda: None,
        "_get_compiled_variant": lambda *args, **kwargs: calls.append((args, kwargs)),
    }
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    exec(
        compile(ast.Module(body=[collector], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    namespace["export_qsfa"]()
    assert len(calls) == 48
    assert {
        (args[3], kwargs["q_dtype"], kwargs["kv_dtype"], args[2])
        for args, kwargs in calls
    } == set(
        product(
            (8, 64, 96, 128),
            ("bfloat16", "float16"),
            ("fp8", "int8"),
            ("off", "pipe", "local"),
        )
    )
    assert all(
        args[:2] == (False, False) and kwargs["q_layout"] == "TND"
        for args, kwargs in calls
    )


def test_sfa_export_profiles(monkeypatch):
    from itertools import product

    operators, groups = builder.load_catalog()
    assert operators["sfa"] == ["sparse_flash_attention.py"]
    assert "sfa" in groups["k3"]
    source, collector = _extract_export_collector("sfa")
    calls = []
    namespace = {
        "os": os,
        "clear_caches": lambda: None,
        "_get_compiled_sfa": lambda *key: calls.append(key),
    }
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    _exec_collector(source, collector, namespace)
    expected = {
        (heads, dtype, sink, mode, narrow, split_rope)
        for heads, dtype, sink, (mode, narrow), split_rope in product(
            (64, 96, 128), ("bfloat16", "float16"), (False, True),
            (("off", False), ("vector", False), ("vector", True)), (False, True),
        )
    }
    assert len(calls) == len(expected) == 72
    assert set(calls) == expected


def test_canonical_sample_wins_over_development_copy(tmp_path, monkeypatch):
    samples = tmp_path / "samples"
    for directory in ("flash_kda", "flash_kda_dev"):
        (samples / directory).mkdir(parents=True)
        for filename in ("flash_kda.py", "flash_kda_metadata.py"):
            (samples / directory / filename).write_text(directory)
    monkeypatch.setattr(builder, "OPS_ROOT", samples)
    monkeypatch.setattr(builder, "_SOURCE_INDEX", None)
    index = builder.source_index()
    assert all(path.parent.name == "flash_kda" for path in index.values())
    for directory in ("one", "two"):
        (samples / directory).mkdir()
        (samples / directory / "shared.py").write_text(directory)
    monkeypatch.setattr(builder, "_SOURCE_INDEX", None)
    with pytest.raises(ValueError, match="ambiguous sample module"):
        builder.source_index()


def test_k3_mc2_rejects_other_arch_before_compilation():
    with pytest.raises(SystemExit, match="requires --target dav-3510"):
        builder.main(["--group", "k3", "--target", "dav-2201"])


def test_k3_megamoe_stages_host_adapter_with_native_resources(tmp_path, monkeypatch):
    operators, groups = builder.load_catalog()
    selected, _ = builder.choose_operators(builder.parse_args(["--group", "k3"]), operators, groups)
    assert selected.count("mega_moe_kimi3") == 1
    sample = builder.OPS_ROOT / "mc2" / "mega_moe_kimi3"
    sources = tmp_path / "sources"
    builder.materialize_flat_sources(sources, selected, operators)
    for filename in operators["mega_moe_kimi3"]:
        assert (sources / filename).read_bytes() == (sample / "src" / filename).read_bytes()

    ops = tmp_path / "package" / "src" / "ops"
    work = tmp_path / "work"
    calls = []
    monkeypatch.setattr(builder.subprocess, "run", lambda args, **kwargs: calls.append((args, kwargs)))
    builder.stage_megamoe_format50_owner(work, ops)
    (args, kwargs), = calls
    assert args == [
        sys.executable, str(sample / "build_format50_owner080.py"),
        "--build-dir", str(work / "megamoe-format50"), "--output-dir", str(ops / "_native"),
    ]
    assert kwargs["check"] and kwargs["env"]["TORCH_DEVICE_BACKEND_AUTOLOAD"] == "0"


def test_k3_mc2_and_fragment_dependencies(tmp_path):
    """The normal K3 selection must ship all three fragment operators together."""
    operators, groups = builder.load_catalog()
    args = builder.parse_args(["--group", "k3"])
    selected, output = builder.choose_operators(args, operators, groups)
    assert builder.source_index()["flash_kda.py"].parent.name == "flash_kda"
    assert output == Path("groups/k3")
    required = {
        "commit_recurrent_kda_replayssm",
        "mega_recurrent_kda_replayssm",
        "mega_recurrent_kda_replayssm_mc2",
    }
    assert required <= set(selected)
    assert selected.count("mega_recurrent_kda_replayssm_mc2") == 1
    sources = tmp_path / "sources"
    builder.materialize_flat_sources(sources, selected, operators)
    package = tmp_path / "package"
    builder.stage_python_package(package, selected, operators, sources)
    for operator in required:
        source = package / "src/ops" / (operator + ".py")
        assert source.read_bytes() == builder.source_index()[source.name].read_bytes()
