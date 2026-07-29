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
    """one-hot + 全统一展开。按 _value_domain 过滤不兼容 data_range。"""
    if not cases:
        return []
    expanded = []
    input_names = [n for n, s in cases[0]["tensors"]["inputs"].items() if s is not None]
    for c in cases:
        nc = copy.deepcopy(c)
        nc["id"] = f"{c['id']}_all_normal"
        set_all_data_range(nc, "normal")
        expanded.append(nc)
        all_allowed = set(NON_NORMAL)
        for spec in c["tensors"]["inputs"].values():
            if spec is None:
                continue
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

# === 算子专属：supplement_empty_cases（REQUIRED 分支） ===

def supplement_empty_cases(mapped_path_cases, seed=42):
    """从 1 个随机 path case 模板生成空 tensor 变体（REQUIRED 分支）。

    apply_ftrl 逐元素算子：var/accum/linear/grad 同 shape（sync_with var），
    由 `shape` 参数（总元素数）驱动。lr/l1/l2/lr_power 为标量 (1,)，不可空化。
    输出 var same_as_input。

    Phase 1 可空化维度：var 的每个 dim（accum/linear/grad/out var 同步置零）。
    Phase 2：逐 dim 置零变体 + 全零兜底。
    """
    if not mapped_path_cases:
        return []
    import random
    rng = random.Random(seed)
    template = rng.choice(mapped_path_cases)

    # 可空化逐元素张量（sync 组），标量不参与
    ELEM_INPUTS = ("var", "accum", "linear", "grad")

    max_id = 0
    for c in mapped_path_cases:
        cid = c.get("id", "case00000")
        num = int(cid.replace("case", ""))
        if num > max_id:
            max_id = num

    base_shape = list(template["tensors"]["inputs"]["var"]["shape"])
    var_ndim = len(base_shape)

    def _make_variant(new_shape, label, idx):
        variant = copy.deepcopy(template)
        new_shape_t = tuple(new_shape)
        # var + sync 组输入置为新 shape
        for name in ELEM_INPUTS:
            variant["tensors"]["inputs"][name]["shape"] = new_shape_t
        # 输出 var same_as_input 同步
        variant["tensors"]["outputs"]["var"]["shape"] = new_shape_t
        # params 中 shape 字段同步为新的总元素数
        variant["params"]["shape"] = int(math.prod(new_shape_t))
        variant["params"]["_group"] = "var_empty"
        variant["id"] = f"case{max_id + 1 + idx:05d}_var_{label}"
        variant["_data_range"] = "normal"
        return variant

    empty_cases = []
    seen_sigs = set()
    idx = 0

    # Phase 2a：逐 dim 置零
    for d in range(var_ndim):
        new_shape = list(base_shape)
        new_shape[d] = 0
        sig = tuple(new_shape)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        empty_cases.append(_make_variant(new_shape, f"dim{d}_empty", idx))
        idx += 1

    # Phase 2b：全零兜底（所有 var 维度置 0）
    all_zero = [0] * var_ndim
    sig = tuple(all_zero)
    if sig not in seen_sigs:
        seen_sigs.add(sig)
        empty_cases.append(_make_variant(all_zero, "all_empty", idx))
        idx += 1

    return empty_cases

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
                    sub["_value_domain"] = vd
            else:
                spec["_value_domain"] = vd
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

    high = expand_high(path_cases) + empty_cases + expand_high(net_cases)

    with open(os.path.join(out_dir, "S5_mapped_cases_high.json"), "w") as f:
        json.dump({"cases": high}, f, ensure_ascii=False)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "5d":
        expand_high_main()
    else:
        merge_low()
