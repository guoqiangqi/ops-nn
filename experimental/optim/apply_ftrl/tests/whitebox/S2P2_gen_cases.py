#!/usr/bin/env python3
"""apply_ftrl S2P2 -> S2P2_cases.json（统一 dict 解包，无通用引擎依赖）

Usage: python3 S2P2_gen_cases.py
Output: S2P2_cases.json

两个 group 均无 group 级维度（影响 tensor shape 的唯一维度 var_totalElements 即为路由维度，
位于 per_dtype），故二者均走 Mode C（无 pool 抽样，直接枚举 per_dtype）。
取值硬编码自 S2P2_param_def.json 的 per_dtype。
"""

import json
import os
import random

random.seed(42)
OUT = os.path.join(os.path.dirname(__file__), "S2P2_cases.json")

# ── per_dtype 维度定义（每维独立 list，5 个值）──────────────────────
# group: empty_noop —— 仅 var_totalElements 一维（退化为单点 0），三种 dtype 共用
_DIM_empty_var_totalElements = [
    {"var_totalElements": 0},
    {"var_totalElements": 0},
    {"var_totalElements": 0},
    {"var_totalElements": 0},
    {"var_totalElements": 0},
]

# group: elementwise_main —— var_totalElements + l1_value 两维，三种 dtype 共用同一取值
_DIM_main_var_totalElements = [
    {"var_totalElements": 1},
    {"var_totalElements": 64},
    {"var_totalElements": 2048},
    {"var_totalElements": 4095},
    {"var_totalElements": 65536},
]
_DIM_main_l1_value = [
    {"l1_value": 0.0},
    {"l1_value": 0.0001},
    {"l1_value": 0.001},
    {"l1_value": 0.01},
    {"l1_value": 0.1},
]


def compress_per_dtype(dim_dicts):
    """多 per_dtype 维度 → 单 dict 列表。每个维度轮流做主遍历全部值，其余维随机配对
    （固定 seed 可复现）。单维度直接返回。"""
    if len(dim_dicts) == 1:
        return list(dim_dicts.values())[0]
    results, seen = [], set()
    dim_names = list(dim_dicts.keys())
    rng = random.Random()
    for i, primary_name in enumerate(dim_names):
        rng.seed(hash(primary_name) % 100000 + i * 31)
        for pv in dim_dicts[primary_name]:
            combo = dict(pv)
            for other_name in dim_names:
                if other_name == primary_name:
                    continue
                combo.update(rng.choice(dim_dicts[other_name]))
            key = tuple(sorted(combo.items()))
            if key not in seen:
                seen.add(key)
                results.append(combo)
    return results


# ── per_dtype：压缩单 list ──────────────────────────────────────
# empty_noop：单维度，直接赋值（三种 dtype 共用同一退化取值）
empty_fp16 = _DIM_empty_var_totalElements
empty_bf16 = _DIM_empty_var_totalElements
empty_fp32 = _DIM_empty_var_totalElements

# elementwise_main：双维度，compress_per_dtype 压缩（三种 dtype 共用同一取值）
_main_pairs = compress_per_dtype({
    "var_totalElements": _DIM_main_var_totalElements,
    "l1_value": _DIM_main_l1_value,
})
main_fp16 = _main_pairs
main_bf16 = _main_pairs
main_fp32 = _main_pairs


# ── group: empty_noop（Mode C，无 group 级维度）──────────────────
POOL_KEYS_empty_noop = []
g_empty_noop = []
empty_dtype_entries = [
    ("float16", empty_fp16),
    ("bfloat16", empty_bf16),
    ("float32", empty_fp32),
]
for dtype_name, pairs in empty_dtype_entries:
    for p in pairs:
        g_empty_noop.append({"_group": "empty_noop", "dtype": dtype_name, **p})

assert not POOL_KEYS_empty_noop, "Mode C requires no group-level dimensions"
assert len(g_empty_noop) == sum(len(pairs) for _, pairs in empty_dtype_entries)


# ── group: elementwise_main（Mode C，无 group 级维度）────────────
POOL_KEYS_elementwise_main = []
g_elementwise_main = []
main_dtype_entries = [
    ("float16", main_fp16),
    ("bfloat16", main_bf16),
    ("float32", main_fp32),
]
for dtype_name, pairs in main_dtype_entries:
    for p in pairs:
        g_elementwise_main.append({"_group": "elementwise_main", "dtype": dtype_name, **p})

assert not POOL_KEYS_elementwise_main, "Mode C requires no group-level dimensions"
assert len(g_elementwise_main) == sum(len(pairs) for _, pairs in main_dtype_entries)


# ── merge & dedup ────────────────────────────────────────────────
all_cases = g_empty_noop + g_elementwise_main

# 所有路由维度名。l1_value 在 empty_noop 不路由，去重前先补默认值以构造完整去重键。
ROUTING_KEYS = ["var_totalElements", "l1_value"]

# l1_value 在 empty_noop 为非路由维度，统一补默认值（0.0，等价无 L1）
for c in all_cases:
    if "l1_value" not in c:
        c["l1_value"] = 0.0

seen = set()
unique = []
for c in all_cases:
    k = tuple([c["_group"], c["dtype"]] + [c[key] for key in ROUTING_KEYS])
    if k not in seen:
        seen.add(k)
        unique.append(c)

# 非路由维度默认值（所有 case 统一）：use_locking 仅支持 false（=0）
for c in unique:
    c["use_locking"] = 0

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(unique, f, indent=2, ensure_ascii=False)

# ── summary ──────────────────────────────────────────────────────
from collections import Counter

cnt = Counter(c["_group"] for c in unique)
print(f"Generated {len(unique)} cases -> {OUT}")
for g in sorted(cnt.keys()):
    print(f"  {g}: {cnt[g]}")
