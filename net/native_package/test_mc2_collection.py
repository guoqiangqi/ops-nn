"""Verify the build-host default without importing Torch or a device runtime."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("explicit_file", [False, True])
def test_mc2_skips_before_import_and_can_be_enabled(tmp_path, explicit_file):
    tests = tmp_path / "test"
    mc2 = tests / "mega_recurrent_kda_replayssm_mc2"
    mc2.mkdir(parents=True)
    repository = Path(__file__).resolve().parents[2]
    shutil.copy2(repository / "test/conftest.py", tests / "conftest.py")
    sentinel = tmp_path / "imported"
    module = mc2 / "test_import.py"
    module.write_text(
        "from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('imported')\n"
        "def test_enabled():\n    assert True\n",
        encoding="utf-8",
    )
    ordinary = tests / "test_ordinary.py"
    ordinary.write_text("def test_ordinary():\n    assert True\n", encoding="utf-8")
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    selected = module if explicit_file else mc2
    command = [sys.executable, "-m", "pytest", "-q", str(selected), str(ordinary)]
    skipped = subprocess.run(command, env=env, text=True, capture_output=True)
    assert skipped.returncode == 0, skipped.stdout + skipped.stderr
    assert "1 passed, 1 skipped" in skipped.stdout
    assert not sentinel.exists()
    alone = subprocess.run(command[:-1], env=env, text=True, capture_output=True)
    assert alone.returncode == 0, alone.stdout + alone.stderr
    assert "1 skipped" in alone.stdout
    assert not sentinel.exists()
    enabled = subprocess.run(command + ["--run-mc2"], env=env, text=True, capture_output=True)
    assert enabled.returncode == 0, enabled.stdout + enabled.stderr
    assert "2 passed" in enabled.stdout
    assert sentinel.read_text() == "imported"
