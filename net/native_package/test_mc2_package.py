"""CPU packaging regressions. Compiler outputs here are TEST-ONLY fixtures.

No fixture is a deployable Native/CCU binary or evidence of device execution.
The integration test runs the real setuptools wheel build and pip installation.
"""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

PROJECT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('mc2_package_builder', PROJECT / 'build.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def test_k3_discovery_sources_do_not_import_device_backend():
    operators, groups = builder.load_catalog()

    def module_execution_nodes(node):
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        for child in ast.iter_child_nodes(node):
            yield from module_execution_nodes(child)

    for filename in builder.selected_filenames(groups['k3'], operators):
        source = builder.source_index()[filename]
        tree = ast.parse(source.read_text(encoding='utf-8'))
        for node in module_execution_nodes(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name.split('.')[0] != 'torch_npu' for alias in node.names), str(source)
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] != 'torch_npu', str(source)


@pytest.fixture
def staged(tmp_path, monkeypatch):
    selected = ['commit_recurrent_kda_replayssm', 'mega_recurrent_kda_replayssm',
                'mega_recurrent_kda_replayssm_mc2']
    operators, _ = builder.load_catalog()
    sources = tmp_path / 'sources'
    builder.materialize_flat_sources(sources, selected, operators)
    package = tmp_path / 'package'
    builder.stage_python_package(package, selected, operators, sources)
    ops = package / 'src/ops'
    native = ops / '_native'
    native.mkdir()
    (native / 'manifest.json').write_text('{"test_fixture": true}')
    for name in selected:
        directory = native / 'operators' / name
        directory.mkdir(parents=True)
        (directory / 'operator.json').write_text(json.dumps({'variants': ['TEST-ONLY']}))
        variant = directory / 'variants/test-only'
        variant.mkdir(parents=True)
        (variant / 'kernel.so').write_bytes(b'TEST-ONLY native fixture; not executable')
        (variant / 'kernel.so.meta.json').write_text('{"test_fixture": true}')
    toolkit = tmp_path / 'toolkit'
    (toolkit / 'include').mkdir(parents=True)
    (toolkit / 'lib64').mkdir()
    monkeypatch.setenv('MC2_CANN_ROOT', str(toolkit))
    monkeypatch.setattr(builder.importlib.metadata, 'version', lambda name: '0.8.0')
    real_run = subprocess.run
    compiler_calls = []

    def compile_fixture(command, **kwargs):
        if command[0] != 'g++':
            return real_run(command, **kwargs)
        compiler_calls.append(command)
        Path(command[command.index('-o') + 1]).write_bytes(
            b'TEST-ONLY mocked compiler artifact; never deploy')
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(builder.subprocess, 'run', compile_fixture)
    builder._stage_mc2_communication(builder.OPS_ROOT / 'mega_recurrent_kda_replayssm_mc2', ops)
    assert len(compiler_calls) == 2
    return package, ops, selected


def test_generated_mc2_receipt_checks_every_resource(staged):
    _, ops, _ = staged
    builder.validate_mc2_package(ops)


@pytest.mark.parametrize('relative', [
    '_mc2/communication_receipt.json',
    '_mc2/mega_recurrent_kda_replayssm_mc2_c1_f28.so',
    '_mc2/libmc2_ccu_ms_tuner.so',
    '_mc2_sources/mega_recurrent_kda_replayssm_mc2.cpp',
    '_mc2_sources/tuner/hccl_tuner_plugin.h',
    '_native/manifest.json',
])
def test_missing_resource_is_rejected(staged, relative):
    _, ops, _ = staged
    (ops / relative).unlink()
    with pytest.raises(RuntimeError, match='missing|checksum'):
        builder.validate_mc2_package(ops)


def test_changed_ccu_binary_is_rejected(staged):
    _, ops, _ = staged
    (ops / '_mc2/mega_recurrent_kda_replayssm_mc2_c1_f28.so').write_bytes(b'changed')
    with pytest.raises(RuntimeError, match='checksum mismatch'):
        builder.validate_mc2_package(ops)


def test_wheel_build_install_and_probe_diagnostics(staged, tmp_path, monkeypatch):
    package, ops, selected = staged
    wheels = tmp_path / 'wheels'
    subprocess.run([sys.executable, '-m', 'pip', 'wheel', '--no-deps', '--no-index',
                    '--no-build-isolation', '--wheel-dir', str(wheels), str(package)],
                   check=True, capture_output=True, text=True)
    builder.verify_wheel_contents(wheels, ops, selected)
    wheel = next(wheels.glob('*.whl'))
    installed = tmp_path / 'installed'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-index',
                    '--target', str(installed), str(wheel)],
                   check=True, capture_output=True, text=True)
    for expected in ops.rglob('*'):
        if expected.is_file():
            assert (installed / 'ops' / expected.relative_to(ops)).read_bytes() == expected.read_bytes()

    probe_path = PROJECT.parents[1] / 'test/mega_recurrent_kda_replayssm_mc2/probe_k3_tp8_mc2.py'
    probe_spec = importlib.util.spec_from_file_location('package_probe', probe_path)
    probe = importlib.util.module_from_spec(probe_spec)
    probe_spec.loader.exec_module(probe)
    # find_spec resolves the installed package without importing ops or torch.
    monkeypatch.syspath_prepend(str(installed))
    for key in ('TORCH_DEVICE_BACKEND_AUTOLOAD', 'CANNBOTDSL_NATIVE_BINARY_MODE',
                'CANNBOTDSL_NPU_ARCH', 'HCCL_OP_EXPANSION_MODE',
                'HCCL_USE_NEW_SELECTOR', 'HCCL_TUNER_PLUGIN'):
        monkeypatch.delenv(key, raising=False)
    had_torch = 'torch' in sys.modules
    audit = probe.configure_package()
    assert audit['ops'] == str((installed / 'ops').resolve())
    assert audit['distributions'] == ['cannbot-arena-net']
    assert audit['package_audit_accessed_NPU'] is False
    assert ('torch' in sys.modules) == had_torch

    (installed / 'ops/_mc2/communication_receipt.json').unlink()
    with pytest.raises(RuntimeError, match='lacks its MC2 communication receipt') as error:
        probe.configure_package()
    assert str(installed / 'ops') in str(error.value)
    assert sys.executable in str(error.value)
    assert '--group k3' in str(error.value)

    # A real wheel ZIP with a missing asset must fail before publish().
    broken = tmp_path / 'broken'
    broken.mkdir()
    with zipfile.ZipFile(wheel) as source, zipfile.ZipFile(broken / wheel.name, 'w') as target:
        for member in source.infolist():
            if member.filename != 'ops/_mc2/communication_receipt.json':
                target.writestr(member, source.read(member.filename))
    with pytest.raises(RuntimeError, match='Wheel resource missing or changed'):
        builder.verify_wheel_contents(broken, ops, selected)

    shadow = tmp_path / 'shadow/ops'
    shadow.mkdir(parents=True)
    (shadow / '__init__.py').write_text('# Simulated stale package on PYTHONPATH\n')
    monkeypatch.syspath_prepend(str(shadow.parent))
    with pytest.raises(RuntimeError) as error:
        probe.configure_package()
    assert str(shadow) in str(error.value)
