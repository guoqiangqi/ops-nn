# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import os
import sys

_torch_ext_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_cwd = os.getcwd()
sys.path = [p for p in sys.path if os.path.abspath(p or '.') not in (_torch_ext_dir, _cwd)]
sys.path.append(_torch_ext_dir)

import site
_user_site = site.getusersitepackages()
if _user_site and _user_site not in sys.path:
    sys.path.insert(0, _user_site)
for p in site.getsitepackages():
    if p not in sys.path:
        sys.path.insert(0, p)

for _mod_name in list(sys.modules):
    if _mod_name == 'cann_ops_nn' or _mod_name.startswith('cann_ops_nn.'):
        del sys.modules[_mod_name]

import cann_ops_nn.ops  # noqa: F401
