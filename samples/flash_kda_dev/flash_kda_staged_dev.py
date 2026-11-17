"""Compatibility entry for the staged Dev metadata route."""
import torch

from .flash_kda_dev import _register_flash_kda_dev, clear_caches, flash_kda_dev
from .flash_kda_dev_staged import run_staged_flash_kda

_GRAPH_LIBRARY = _register_flash_kda_dev("cannbotdsl_dev_staged_flash_kda")
flash_kda_dev_op = torch.ops.cannbotdsl_dev_staged_flash_kda.flash_kda_dev
flash_kda_op = flash_kda_dev_op
flash_kda = staged_flash_kda = flash_kda_dev
__all__ = ["flash_kda_dev", "flash_kda_dev_op", "flash_kda", "flash_kda_op",
           "staged_flash_kda", "run_staged_flash_kda", "clear_caches"]
