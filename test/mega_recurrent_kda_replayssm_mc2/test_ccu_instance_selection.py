"""CPU-only regression for assigned/legacy query ownership and weak stubs."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != 'linux' or shutil.which('g++') is None,
                    reason='Linux ELF loader and a host C++ compiler are required')
def test_borrowed_instance_selection(tmp_path):
    here = Path(__file__).resolve().parent
    source = here.parents[1] / 'samples/mega_recurrent_kda_replayssm_mc2/mega_recurrent_kda_replayssm_mc2.cpp'
    shutil.copyfile(source, tmp_path / source.name)
    driver = tmp_path / 'cases.py'
    shutil.copyfile(here / 'ccu_instance_selection_cases.py', driver)
    result = subprocess.run([sys.executable, str(driver)], check=True, text=True, capture_output=True)
    assert 'SELECTOR_CASES_PASSED 15' in result.stdout
    assert 'OPTIONAL_SYMBOL_PROVIDER_AND_WEAK_STUB_CASES_PASSED 2' in result.stdout
