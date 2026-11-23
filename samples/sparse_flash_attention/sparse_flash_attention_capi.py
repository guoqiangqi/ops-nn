# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json
from pathlib import Path
import threading

from cannbotdsl.core.compiler.abi import HOST_ABI_VERSION, validate_ascendc_host_abi
from cannbotdsl.core.compiler.function import ProviderCallable
from cannbotdsl.core.contracts.codec import contract_digest, contract_from_dict
from cannbotdsl.core.toolchain.ascendc import AscendCCompiler

if __package__:
    from .sparse_flash_attention_mergeKvRope import _sparse_flash_attention
else:
    from sparse_flash_attention_mergeKvRope import _sparse_flash_attention


_SOURCE_DIR = Path(__file__).resolve().parent
_KERNELS = {}
_KERNEL_LOCK = threading.Lock()


def _compile_single_lock(narrow):
    width = 32 if narrow else 64
    source_path = _SOURCE_DIR / f"sparse_flash_attention_pa{width}_capi.asc"
    source = source_path.read_text(encoding="utf-8")
    validate_ascendc_host_abi(source, source_path=str(source_path))

    manifest = json.loads((_SOURCE_DIR / "sparse_flash_attention_capi.json").read_text(encoding="utf-8"))
    if manifest["host_abi_version"] != HOST_ABI_VERSION:
        raise ValueError("SFA CAPI launch contract is incompatible with the installed host ABI")
    contract = contract_from_dict(manifest["call_contract"])
    if contract_digest(contract) != manifest["contract_digest"]:
        raise ValueError("SFA CAPI launch contract digest mismatch")

    symbol = manifest["symbol_name"]
    exports = (
        f"{symbol}__cannbot_schema_v2",
        f"{symbol}__cannbot_invoke_v{HOST_ABI_VERSION}",
        f"{symbol}__cannbot_invoke_profile_v1",
    )
    binary = AscendCCompiler().compile_ascendc_to_so(source, exported_symbols=exports)
    return ProviderCallable._create(
        binary, symbol, contract, host_abi_version=HOST_ABI_VERSION, owns_so=True,
    )


def _get_compiled_sfa(heads, dtype, has_sink, mode, narrow):
    if (heads, dtype, has_sink, mode) != (96, "bfloat16", True, "vector"):
        raise ValueError("SFA CAPI requires N96 BF16, sinks and vector PA")
    with _KERNEL_LOCK:
        if narrow not in _KERNELS:
            _KERNELS[narrow] = _compile_single_lock(narrow)
        return _KERNELS[narrow]


def sparse_flash_attention_capi(query, key, value, sparse_indices, scale_value, **kwargs):
    """Run N96 BF16 SFA with packed Q/KV and a single MTE2 lock per eligible 16 rows."""
    return _sparse_flash_attention(
        query, key, value, sparse_indices, scale_value,
        get_compiled=_get_compiled_sfa, **kwargs,
    )
