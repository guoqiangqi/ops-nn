"""Compatibility entry for the persistent Dev metadata route."""
import torch

from .flash_kda_dev import _register_flash_kda_dev, clear_caches, flash_kda_dev
from .flash_kda_dev_persistent import run_persistent_flash_kda

_GRAPH_LIBRARY = _register_flash_kda_dev("cannbotdsl_dev_persistent_flash_kda")
flash_kda_dev_op = torch.ops.cannbotdsl_dev_persistent_flash_kda.flash_kda_dev
flash_kda_op = flash_kda_dev_op
flash_kda = persistent_flash_kda = flash_kda_dev
__all__ = ["flash_kda_dev", "flash_kda_dev_op", "flash_kda", "flash_kda_op",
           "persistent_flash_kda", "run_persistent_flash_kda", "clear_caches"]
