"""Canonical TTK discovery entry for ACLNN and VF LSTM forward goldens."""
import importlib.util
from pathlib import Path

_path = Path(__file__).with_name("lstm_e2e_golden.py")
_module_spec = importlib.util.spec_from_file_location("_lstm_forward_golden", _path)
_module = importlib.util.module_from_spec(_module_spec)
_module_spec.loader.exec_module(_module)
__spec__ = _module.__spec__
VfLstmTestSpec = _module.VfLstmTestSpec
AclnnLstmTestSpec = _module.AclnnLstmTestSpec
