#!/usr/bin/env python3
"""GlobalLpPool S2P2 -> S2P2_cases.json（统一 dict 解包，无通用引擎依赖）

Usage: python3 S2P2_gen_cases.py
Output: S2P2_cases.json
"""

import json, os, random

random.seed(42)
K = 2   # 每个 per_dtype pair 搭配的 group 级维度值数
OUT = os.path.join(os.path.dirname(__file__), "S2P2_cases.json")

# ── per_dtype 维度定义（每维独立 list）─────────────────────────────
# 格式：[{"{dim}": {v}}, ...]，每维 5 个值
# A 和 R 所有 dtype 共用相同取值，p 仅在 normal_AR_p_general 中路由
_DIM_A = [{"A": 1}, {"A": 16}, {"A": 256}, {"A": 4096}, {"A": 65536}]
_DIM_R = [{"R": 1}, {"R": 16}, {"R": 256}, {"R": 4096}, {"R": 65536}]
_DIM_p = [{"p": 0.1}, {"p": 0.5}, {"p": 1.5}, {"p": 3.0}, {"p": 10.0}]

# ── empty_A: 无 per_dtype 维度（A 退化为 0），每 dtype 仅 1 个空 pair ──
empty_A_pair = [{}]

# ── empty_R: 单维度 A ──
empty_R_pairs = list(_DIM_A)  # 单维度直接使用

# ── normal_AR_p1, p2: 双维度 A + R ──
# ── normal_AR_p_general: 三维度 A + R + p ──

# ── group 级维度定义（每维独立 list）─────────────────────────────
# 格式：[{"{dim}": {v}}, ...]，每维 10 个值
_POOL_R = [
    {"R": 0}, {"R": 1}, {"R": 2}, {"R": 6}, {"R": 17}, {"R": 97},
    {"R": 100}, {"R": 256}, {"R": 1024}, {"R": 65536}
]


def compress_per_dtype(dim_dicts):
    """多 per_dtype 维度 → 单 dict 列表。每个维度轮流做主遍历全部值，其余维随机配对。"""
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


def compress_group_pool(dim_dicts):
    """多 group 级维度 → 单 POOL。各维度独立 shuffle，同位配对。"""
    if len(dim_dicts) == 1:
        return list(dim_dicts.values())[0]
    rng = random.Random()
    shuffled = {}
    min_len = min(len(v) for v in dim_dicts.values())
    for name, values in dim_dicts.items():
        rng.seed(hash(name) % 100000)
        s = values[:]
        rng.shuffle(s)
        shuffled[name] = s[:min_len]
    results = []
    for i in range(min_len):
        combo = {}
        for name in shuffled:
            combo.update(shuffled[name][i])
        results.append(combo)
    return results


def shuffled_pool(base, seed):
    """返回打乱后的池和位置指针。每个 group 独立 seed。"""
    rng = random.Random(seed)
    p = base[:]
    rng.shuffle(p)
    return p, 0


# ── per_dtype：压缩单 list ──────────────────────────────────────
# 多维度调 compress_per_dtype，单维度直接赋值
n1_pairs = compress_per_dtype({"A": _DIM_A, "R": _DIM_R})
n2_pairs = compress_per_dtype({"A": _DIM_A, "R": _DIM_R})
ng_pairs = compress_per_dtype({"A": _DIM_A, "R": _DIM_R, "p": _DIM_p})

# ── group 级 POOL：压缩单 POOL ──────────────────────────────────
POOL_empty_A = compress_group_pool({"R": _POOL_R})


# ══════════════════════════════════════════════════════════════════
# empty_A — Mode A（有 group 级维度 R）
# ══════════════════════════════════════════════════════════════════
g_empty_A = []
pool, pos = shuffled_pool(POOL_empty_A, 1)
for dtype_entries in [
    ("DT_FLOAT", empty_A_pair),
    ("DT_FLOAT16", empty_A_pair),
    ("DT_BF16", empty_A_pair),
]:
    dtype_name, pairs = dtype_entries
    for p in pairs:                          # p = {} (空 dict，无 per_dtype 维度)
        for _ in range(K):
            if pos >= len(pool):
                pool, pos = shuffled_pool(POOL_empty_A, 1)
            gp = pool[pos]; pos += 1
            g_empty_A.append({"_group": "empty_A", "dtype": dtype_name, **p, **gp})


# ══════════════════════════════════════════════════════════════════
# empty_R — Mode C（无 group 级维度）
# ══════════════════════════════════════════════════════════════════
g_empty_R = []
for dtype_entries in [
    ("DT_FLOAT", empty_R_pairs),
    ("DT_FLOAT16", empty_R_pairs),
    ("DT_BF16", empty_R_pairs),
]:
    dtype_name, pairs = dtype_entries
    for p in pairs:
        g_empty_R.append({"_group": "empty_R", "dtype": dtype_name, **p})


# ══════════════════════════════════════════════════════════════════
# normal_AR_p1 — Mode C（无 group 级维度）
# ══════════════════════════════════════════════════════════════════
g_normal_AR_p1 = []
for dtype_entries in [
    ("DT_FLOAT", n1_pairs),
    ("DT_FLOAT16", n1_pairs),
    ("DT_BF16", n1_pairs),
]:
    dtype_name, pairs = dtype_entries
    for p in pairs:
        g_normal_AR_p1.append({"_group": "normal_AR_p1", "dtype": dtype_name, **p})


# ══════════════════════════════════════════════════════════════════
# normal_AR_p2 — Mode C（无 group 级维度）
# ══════════════════════════════════════════════════════════════════
g_normal_AR_p2 = []
for dtype_entries in [
    ("DT_FLOAT", n2_pairs),
    ("DT_FLOAT16", n2_pairs),
    ("DT_BF16", n2_pairs),
]:
    dtype_name, pairs = dtype_entries
    for p in pairs:
        g_normal_AR_p2.append({"_group": "normal_AR_p2", "dtype": dtype_name, **p})


# ══════════════════════════════════════════════════════════════════
# normal_AR_p_general — Mode C（无 group 级维度）
# ══════════════════════════════════════════════════════════════════
g_normal_AR_p_general = []
for dtype_entries in [
    ("DT_FLOAT", ng_pairs),
    ("DT_FLOAT16", ng_pairs),
    ("DT_BF16", ng_pairs),
]:
    dtype_name, pairs = dtype_entries
    for p in pairs:
        g_normal_AR_p_general.append({"_group": "normal_AR_p_general", "dtype": dtype_name, **p})


# ── merge & dedup ────────────────────────────────────────────────
all_cases = g_empty_A + g_empty_R + g_normal_AR_p1 + g_normal_AR_p2 + g_normal_AR_p_general

ROUTING_KEYS = ["A", "R", "p"]

seen = set()
unique = []
for c in all_cases:
    k = tuple([c["_group"], c["dtype"]] + [c.get(key) for key in ROUTING_KEYS])
    if k not in seen:
        seen.add(k)
        unique.append(c)

# 非路由维度默认值（所有 case 统一）
# p 默认值 2.0 来自 operator_model（仅 empty_A/empty_R 不路由 p）
for c in unique:
    if "p" not in c:
        c["p"] = 2.0

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(unique, f, indent=2, ensure_ascii=False)

# ── summary ──────────────────────────────────────────────────────
from collections import Counter
cnt = Counter(c["_group"] for c in unique)
print(f"Generated {len(unique)} cases -> {OUT}")
for g in sorted(cnt.keys()):
    print(f"  {g}: {cnt[g]}")
