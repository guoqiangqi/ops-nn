#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# CANN Open Software License Agreement Version 2.0 -- see LICENSE.
# ----------------------------------------------------------------------------
#
# atk launcher workaround for this environment.
#
# On this box, importing torch/torch_npu BEFORE tensorflow makes TF's native preload (self_check.py
# preload_check) SIGSEGV. atk imports torch during CLI init and then lazily imports tensorflow inside
# its `case` / `node` / `task` subcommands -> the subcommands crash with a bare segfault.
#
# Forcing tensorflow to import FIRST (before atk pulls in torch) avoids the clash. Usage is identical
# to the `atk` binary, e.g.:
#   python3 atk_launch.py node --backend pyaclnn --devices 0 node --backend cpu task -c cases.json ...
import sys

try:
    import tensorflow  # noqa: F401  (import first to avoid torch/TF native preload segfault)
except Exception:
    pass

from atk.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
