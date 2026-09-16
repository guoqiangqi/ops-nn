#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""dequant_swiglu_quant 的 arch35 (Ascend950) TTK golden 入口。

历史上本文件维护过一份独立的 arch35 kernel golden(仅 kernel 通路、不支持
group_index/非尾轴等场景)。现已由 tests/assets/golden.py 的多通路 TestSpec
统一承接(kernel/geir/aclnn V1/V2/pta 全通路, 覆盖 swiglu_mode 0-3 与全量输入组合),
本文件仅作为旧工作流(--plugin tests/st/arch35/assets/)的兼容入口转发,
避免出现两套真值。用法请参考 tests/assets/golden.py。

注: __spec__/__golden__ 需保持字面量定义(TTK SpecLoader 为 AST 静态扫描,
不接受跨模块赋值转发), 实现类与函数从标准 golden 按路径加载后原样转发。
"""

import importlib.util
import os

_TARGET = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "assets", "golden.py")
)

_spec = importlib.util.spec_from_file_location("_dsq_golden_standard", _TARGET)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

# 与 tests/assets/golden.py 保持一致(字面量, 供 loader AST 扫描)
__spec__ = {
    "dequant_swiglu_quant": "DequantSwigluQuantKernelSpec",
    "aclnnDequantSwigluQuant": "AclnnDequantSwigluQuantSpec",
    "aclnnDequantSwigluQuantV2": "AclnnDequantSwigluQuantV2Spec",
    "torch_npu.npu_dequant_swiglu_quant": "TorchNpuDequantSwigluQuantSpec",
}
__golden__ = {"kernel": {"dequant_swiglu_quant": "dequant_swiglu_quant_golden"}}

# 实现转发(单一真值来源: tests/assets/golden.py)
dequant_swiglu_quant_golden = _mod.dequant_swiglu_quant_golden
DequantSwigluQuantKernelSpec = _mod.DequantSwigluQuantKernelSpec
AclnnDequantSwigluQuantSpec = _mod.AclnnDequantSwigluQuantSpec
AclnnDequantSwigluQuantV2Spec = _mod.AclnnDequantSwigluQuantV2Spec
TorchNpuDequantSwigluQuantSpec = _mod.TorchNpuDequantSwigluQuantSpec
