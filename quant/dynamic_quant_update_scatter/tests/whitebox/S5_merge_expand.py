"""S5_merge_expand.py — 合并 + 空 tensor 补全 + 元素数过滤 + data_range 展开"""
import json, copy, math, os, re, sys

out_dir = os.path.dirname(os.path.abspath(__file__))

# === 共享工具函数 ===

NON_NORMAL = ["zero", "extreme", "negative", "tiny_pos",
              "all_ones", "near_zero", "with_inf", "with_nan"]

_DOMAIN_EXCLUDE = {
    "positive":     {"zero", "negative", "near_zero", "with_nan"},
    "non_negative": {"negative", "near_zero", "with_nan"},
    "non_zero":     {"zero", "near_zero", "with_nan"},
}

# === 算子专属常量 ===

# indices 排除出 data_range one-hot 展开维度。
# 依据：tests/assets/golden.py 的 __input__ 钩子（TTK kernel 模式经
# ttk/core_modules/npu/op/input_generation.py:260-270 生效）按 shape 无条件重算 indices，
# 故 indices 的任何 data_range 变体与基线逐位完全相同，是零信息量。
# 只有 var / var_scale / updates / smooth_scales 这 4 个真透传的输入参与展开。
EXPAND_EXCLUDE_INPUTS = ("indices",)

# high（full）档规模预算：上板 <=4 小时。超出则按均衡采样裁剪。
TARGET_HIGH = 1000

_ID_RE = re.compile(r"^(?:case|network)\d{5}_(.+)$")


def _allowed_ranges(value_domain):
    """根据 value_domain 返回允许的 NON_NORMAL 标签列表。"""
    if not value_domain:
        return list(NON_NORMAL)
    vd_type = value_domain["type"]
    if vd_type == "range":
        lo, hi = value_domain.get("min"), value_domain.get("max")
        excluded = {"extreme", "with_nan", "with_inf"}
        if lo is not None and lo > 0:
            excluded.add("zero")
            excluded.add("negative")
        elif lo is not None and lo == 0:
            excluded.add("negative")
        elif hi is not None and hi < 0:
            excluded.add("zero")
        if hi is not None and hi < 1e-7:
            excluded.add("tiny_pos")
        if (lo is not None and lo > 1) or (hi is not None and hi < 1):
            excluded.add("all_ones")
        return [dr for dr in NON_NORMAL if dr not in excluded]
    excluded = _DOMAIN_EXCLUDE.get(vd_type, set())
    return [dr for dr in NON_NORMAL if dr not in excluded]


def set_all_data_range(case, dr):
    for spec in case["tensors"]["inputs"].values():
        if spec is None:
            continue
        if isinstance(spec, list):
            for sub in spec:
                sub["_data_range"] = dr
        else:
            spec["_data_range"] = dr
    case.pop("_data_range", None)
    return case


def expand_high(cases):
    """one-hot + 全统一展开。按 _value_domain 过滤不兼容 data_range。

    算子专属改动：EXPAND_EXCLUDE_INPUTS 中的输入（indices）既不作为 one-hot 展开维度，
    也不参与 all_* 的值域交集——它的数据由 golden.py 的 __input__ 钩子无条件重算。
    """
    if not cases:
        return []
    expanded = []
    for c in cases:
        # 逐 case 取展开维度：smooth_scales 是可选输入，不同 case 可能为 None，
        # 故不能沿用首条 case 的输入名集合。
        input_names = [n for n, s in c["tensors"]["inputs"].items()
                       if s is not None and n not in EXPAND_EXCLUDE_INPUTS]

        nc = copy.deepcopy(c)
        nc["id"] = f"{c['id']}_all_normal"
        set_all_data_range(nc, "normal")
        expanded.append(nc)

        all_allowed = set(NON_NORMAL)
        for name in input_names:
            spec = c["tensors"]["inputs"][name]
            s = spec[0] if isinstance(spec, list) else spec
            all_allowed &= set(_allowed_ranges(s.get("_value_domain")))
        for dr in sorted(all_allowed):
            nc = copy.deepcopy(c)
            nc["id"] = f"{c['id']}_all_{dr}"
            set_all_data_range(nc, dr)
            expanded.append(nc)

        for inp in input_names:
            s = c["tensors"]["inputs"][inp]
            s0 = s[0] if isinstance(s, list) else s
            allowed = _allowed_ranges(s0.get("_value_domain"))
            for dr in allowed:
                nc = copy.deepcopy(c)
                nc["id"] = f"{c['id']}_{inp}_{dr}"
                for name, spec in nc["tensors"]["inputs"].items():
                    if spec is None:
                        continue
                    target_dr = dr if name == inp else "normal"
                    if isinstance(spec, list):
                        for sub in spec:
                            sub["_data_range"] = target_dr
                    else:
                        spec["_data_range"] = target_dr
                expanded.append(nc)
    return expanded


def balanced_trim(variants, target):
    """把展开结果均衡裁剪到 target 条。

    - 每条基例的 _all_normal 基线全部保留（比对基准，不可裁）
    - 其余变体按「变体标签」（all_{range} / {input}_{range}）分层，
      每层内按 case 出场顺序等距抽样。case 顺序天然混排 T1K1 / T1K2 / network，
      故等距抽样同时保持 path 与 network、T1K1 与 T1K2、各 data_range 标签、
      各输入的均衡覆盖，且每个标签至少保留 1 条。
    """
    if len(variants) <= target:
        return variants

    baselines = [c for c in variants if c["id"].endswith("_all_normal")]
    rest = [c for c in variants if not c["id"].endswith("_all_normal")]
    budget = target - len(baselines)
    if budget <= 0:
        return baselines

    by_label = {}
    order = []
    for c in rest:
        m = _ID_RE.match(c["id"])
        label = m.group(1) if m else "unknown"
        if label not in by_label:
            by_label[label] = []
            order.append(label)
        by_label[label].append(c)

    ratio = budget / len(rest)
    kept_index = {}
    for label in order:
        group = by_label[label]
        k = min(len(group), max(1, round(len(group) * ratio)))
        step = len(group) / k
        kept_index[label] = [int(i * step) for i in range(k)]

    # 逐层微调，使总数精确收敛到 budget（多退少补，始终从最大层动手，保持均衡）
    def _total():
        return sum(len(v) for v in kept_index.values())

    while _total() > budget:
        label = max(order, key=lambda l: len(kept_index[l]))
        if len(kept_index[label]) <= 1:
            break
        kept_index[label].pop()
    while _total() < budget:
        label = min(order, key=lambda l: (len(kept_index[l]) / len(by_label[l]), l))
        if len(kept_index[label]) >= len(by_label[label]):
            break
        used = set(kept_index[label])
        nxt = next((i for i in range(len(by_label[label])) if i not in used), None)
        if nxt is None:
            break
        kept_index[label].append(nxt)

    keep_ids = set()
    for label in order:
        for i in kept_index[label]:
            keep_ids.add(by_label[label][i]["id"])

    trimmed = baselines + [c for c in rest if c["id"] in keep_ids]
    # 恢复原始出场顺序
    pos = {c["id"]: i for i, c in enumerate(variants)}
    trimmed.sort(key=lambda c: pos[c["id"]])
    return trimmed


_COMPACT_KEYS = ("shape", "dtype", "id", "_group", "_data_range", "_value_domain")


def _compact_json(text):
    for key in _COMPACT_KEYS:
        text = re.sub(
            rf'("{key}"): \[\s*\n((?:\s+[^\n]+,\n)*\s+[^\n]+\n\s*)\]',
            lambda m: f'{m.group(1)}: [{", ".join(l.strip().rstrip(",") for l in m.group(2).strip().splitlines() if l.strip())}]',
            text, flags=re.MULTILINE
        )
        text = re.sub(
            rf'("{key}"): ("[^"]*"|\d+(?:\.\d+)?(?:e[+-]?\d+)?)',
            rf'\1: \2',
            text, flags=re.MULTILINE
        )
    return text


# === 算子专属：supplement_empty_cases ===

def supplement_empty_cases(mapped_path_cases, seed=42):
    """本算子不生成空 tensor 变体，恒返回 []。

    依据：tiling_arch35.cpp:89-99 的 ShapeSize 对任何 dim <= 0 直接返回 false，
    :194-199 据此让 tiling 返回 GRAPH_FAILED。空 tensor 根本无法进入 kernel，
    构造出来只能得到一批必然失败的用例，没有覆盖价值。
    """
    return []


# === 5c 入口：合并 + 空 tensor + 过滤 → low ===

def _max_numel(spec):
    """计算 tensor spec 的最大元素数（DYNAMIC 取各子 tensor 最大值）"""
    if spec is None:
        return 0
    if isinstance(spec, list):
        return max((math.prod(sub["shape"]) for sub in spec), default=0)
    return math.prod(spec["shape"])


def merge_low():
    with open(os.path.join(out_dir, "S5_mapped_cases_path.json")) as f:
        path_cases = json.load(f)["cases"]
    with open(os.path.join(out_dir, "S5_mapped_cases_network.json")) as f:
        net_cases = json.load(f)["cases"]

    path_cases = [c for c in path_cases
                  if all(_max_numel(v) <= 100_000_000
                         for v in c["tensors"]["inputs"].values())]
    net_cases = [c for c in net_cases
                 if all(_max_numel(v) <= 100_000_000
                        for v in c["tensors"]["inputs"].values())]

    empty_cases = supplement_empty_cases(path_cases)

    vd_map = {}
    model_path = os.path.join(out_dir, "S2P1_operator_model.json")
    if os.path.exists(model_path):
        with open(model_path) as f:
            op_model = json.load(f)
        for inp in op_model.get("inputs", []):
            vd = inp.get("value_domain")
            if vd:
                vd_map[inp["name"]] = vd

    def _attach_vd(case):
        for name, spec in case["tensors"]["inputs"].items():
            if spec is None:
                continue
            vd = vd_map.get(name)
            if not vd:
                continue
            if isinstance(spec, list):
                for sub in spec:
                    # 算子专属：mapper 已算出的 per-case _value_domain 优先，
                    # 禁止被 operator_model 的静态 fallback 覆盖（indices 是控制量）。
                    sub.setdefault("_value_domain", vd)
            else:
                spec.setdefault("_value_domain", vd)
        return case

    combined = path_cases + net_cases + empty_cases
    low = []
    for c in combined:
        c = set_all_data_range(copy.deepcopy(c), "normal")
        _attach_vd(c)
        low.append(c)

    with open(os.path.join(out_dir, "S5_mapped_cases_low.json"), "w") as f:
        raw = json.dumps({"cases": low}, indent=2, ensure_ascii=False)
        f.write(_compact_json(raw))
    print(f"low: {len(low)} cases "
          f"(path={len(path_cases)}, network={len(net_cases)}, empty={len(empty_cases)})")


# === 5d 入口：data_range 展开 → high ===

def expand_high_main():
    with open(os.path.join(out_dir, "S5_mapped_cases_low.json")) as f:
        low_cases = json.load(f)["cases"]

    def _is_empty(c):
        cid = c.get("id", "")
        return cid.endswith("_empty")

    empty_cases = [c for c in low_cases if _is_empty(c)]
    path_cases = [c for c in low_cases if not _is_empty(c) and c["params"].get("_group") != "network"]
    net_cases = [c for c in low_cases if c["params"].get("_group") == "network"]

    high = expand_high(path_cases) + expand_high(net_cases)
    raw_count = len(high)
    high = balanced_trim(high, TARGET_HIGH - len(empty_cases))
    high = high + empty_cases

    with open(os.path.join(out_dir, "S5_mapped_cases_high.json"), "w") as f:
        json.dump({"cases": high}, f, ensure_ascii=False)
    print(f"high: expanded {raw_count} -> trimmed {len(high) - len(empty_cases)} "
          f"(+{len(empty_cases)} empty) = {len(high)} cases, budget {TARGET_HIGH}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "5d":
        expand_high_main()
    else:
        merge_low()
