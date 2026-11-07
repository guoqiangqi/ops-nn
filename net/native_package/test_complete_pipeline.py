"""CPU-only pipeline tests: all Native/CCU binaries are TEST-ONLY fixtures."""
import json
from pathlib import Path
import shutil
import sys
import types

import pytest

from test_mc2_package import builder, staged


@pytest.mark.parametrize('arch', ['x86_64', 'aarch64'])
def test_architecture_specific_headers_are_used(staged, tmp_path, monkeypatch, arch):
    _, ops, _ = staged
    toolkit = Path(builder.os.environ['MC2_CANN_ROOT'])
    headers = toolkit / (arch + '-linux/pkg_inc/hcomm/ccu')
    headers.mkdir(parents=True)
    fresh = tmp_path / 'fresh-ops'
    shutil.copytree(ops, fresh, ignore=shutil.ignore_patterns('_mc2', '_mc2_sources'))
    previous = builder.subprocess.run
    commands = []

    def capture(command, **kwargs):
        commands.append(command)
        return previous(command, **kwargs)

    monkeypatch.setattr(builder.subprocess, 'run', capture)
    builder._stage_mc2_communication(builder.OPS_ROOT / 'mega_recurrent_kda_replayssm_mc2', fresh)
    assert '-I' + str(headers) in commands[0]
    builder.validate_mc2_package(fresh)


def fake_sdk(staged, monkeypatch):
    _, ops, _ = staged
    package = types.ModuleType('cannbotdsl')
    aot = types.ModuleType('cannbotdsl.aot')

    def export_fixture(*, output, **kwargs):
        # Existing fixture providers are explicitly not executable binaries.
        shutil.copytree(ops / '_native', output)
        return output

    aot.build = export_fixture
    package.aot = aot
    monkeypatch.setitem(sys.modules, 'cannbotdsl', package)
    monkeypatch.setitem(sys.modules, 'cannbotdsl.aot', aot)
    monkeypatch.setattr(builder, 'build_aicpu_metadata', lambda *args: None)


@pytest.mark.parametrize('selection', [
    ['--operator', 'mega_recurrent_kda_replayssm_mc2'],
    ['--group', 'k3'],
])
def test_complete_resources_publish_for_single_and_group(staged, tmp_path, monkeypatch, selection):
    fake_sdk(staged, monkeypatch)
    # Keep the fixture's nested wheel build below Windows' path limit.
    run_root = tmp_path.parent / ('main-o' if selection[0] == '--operator' else 'main-g')
    work, output = run_root / 'w', run_root / 'p'
    assert builder.main(selection + ['--target', 'dav-3510', '--work-root', str(work),
                                     '--output-root', str(output)]) == 0
    wheel, = output.rglob('*.whl')
    import zipfile
    with zipfile.ZipFile(wheel) as archive:
        assert 'ops/_mc2/communication_receipt.json' in archive.namelist()
        receipt = json.loads(archive.read('ops/_mc2/communication_receipt.json'))
        for row in receipt['CCU_libraries'] + [receipt['tuner']]:
            assert 'ops/_mc2/' + row['binary'] in archive.namelist()


def test_missing_generation_is_rejected_before_replacing_previous_output(staged, tmp_path, monkeypatch):
    fake_sdk(staged, monkeypatch)
    monkeypatch.setattr(builder, '_stage_mc2_communication', lambda *args: None)
    run_root = tmp_path.parent / 'missing'
    output = run_root / 'p'
    previous = output / 'operators/mega_recurrent_kda_replayssm_mc2'
    previous.mkdir(parents=True)
    marker = previous / 'previous-success'
    marker.write_bytes(b'preserve existing successful artifacts')
    with pytest.raises(RuntimeError, match='MC2 communication receipt missing'):
        builder.main(['--operator', 'mega_recurrent_kda_replayssm_mc2', '--target', 'dav-3510',
                      '--work-root', str(run_root / 'w'), '--output-root', str(output)])
    assert marker.read_bytes() == b'preserve existing successful artifacts'
    assert not list(output.rglob('*.whl'))
    assert list((run_root / 'w').rglob('native-build-*')), 'Failed staging must remain'


def test_actual_mc2_package_cannot_skip_validation_with_empty_selection(staged, tmp_path):
    _, ops, _ = staged
    incomplete = tmp_path / 'incomplete'
    shutil.copytree(ops, incomplete, ignore=shutil.ignore_patterns('_mc2', '_mc2_sources'))
    # Check package contents as well as the caller's selection arguments.
    with pytest.raises(RuntimeError, match='MC2 communication receipt missing'):
        builder.verify_wheel_contents(tmp_path / 'wheels', incomplete, [])
