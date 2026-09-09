"""S5_merge_expand.py — 合并 + 空 tensor 补全 + 元素数过滤 + data_range 展开（wts_arq）

算子专属调整：
1. NON_NORMAL 按 S2P3_test_design.md §5 注记收敛为 zero/extreme/negative/near_zero/with_nan
   （无 value_domain 约束，按量化算子语义取舍，剔除 tiny_pos/all_ones/with_inf）。
2. _is_empty 除 id 后缀 `_empty` 外，额外将 params._group == "empty" 的 path case 视为空 tensor
   （wElems==0 无数据，data_range 无意义，不参与 high 档展开）。
"""
import json, copy, math, os, re, sys

out_dir = os.path.dirname(os.path.abspath(__file__))

# === 共享工具函数 ===

NON_NORMAL = ["zero", "extreme", "negative", "near_zero", "with_nan"]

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
    """从 1 个随机非空 path case 模板生成空 tensor 变体。

    Phase 1：w 的全部维度均可空化（任一维 == 0 → wElems==0，算子合法且 kernel 早退）。
    本算子无 const input。w_min/w_max 按 f flag 语义传播：f_i==1 的维保持 1（minDim==1
    恒合法），f_i==0 的维跟随 w 置 0（minDim==wDim）。y 与 w 同步（same_as_input）。
    Phase 2：逐维置零变体（按所有 input shape 签名去重）+ 1 个全零兜底变体。
    """
    if not mapped_path_cases:
        return []
    import random
    rng = random.Random(seed)
    pool = [c for c in mapped_path_cases
            if all(x > 0 for x in c["tensors"]["inputs"]["w"]["shape"])]
    if not pool:
        return []
    template = rng.choice(pool)

    max_id = 0
    for c in mapped_path_cases:
        cid = c.get("id", "case00000")
        num = int(cid.replace("case", ""))
        if num > max_id:
            max_id = num

    w_shape = list(template["tensors"]["inputs"]["w"]["shape"])
    shape_len = len(w_shape)
    params = template["params"]

    def _apply_zero(variant, zero_dims):
        w = list(variant["tensors"]["inputs"]["w"]["shape"])
        for d in zero_dims:
            w[d] = 0
        new_w = tuple(w)
        new_min = tuple(1 if params.get(f"f{i}", 0) == 1 else new_w[i]
                        for i in range(len(new_w)))
        variant["tensors"]["inputs"]["w"]["shape"] = new_w
        variant["tensors"]["inputs"]["w_min"]["shape"] = new_min
        variant["tensors"]["inputs"]["w_max"]["shape"] = new_min
        variant["tensors"]["outputs"]["y"]["shape"] = new_w
        for d in zero_dims:
            variant["params"][f"d{d}"] = 0
        return variant

    empty_cases = []
    seen = set()
    idx = 0
    for d in range(shape_len):
        variant = _apply_zero(copy.deepcopy(template), [d])
        sig = tuple(tuple(s["shape"]) for s in variant["tensors"]["inputs"].values())
        if sig in seen:
            continue
        seen.add(sig)
        variant["id"] = f"case{max_id + 1 + idx:05d}_w_dim{d}_empty"
        variant["_data_range"] = "normal"
        variant["params"]["_group"] = f"w_dim{d}_empty"
        idx += 1
        empty_cases.append(variant)

    # 全零兜底：w 所有维置 0
    all_zero = _apply_zero(copy.deepcopy(template), list(range(shape_len)))
    all_zero["id"] = f"case{max_id + 1 + idx:05d}_w_all_empty"
    all_zero["_data_range"] = "normal"
    all_zero["params"]["_group"] = "w_all_empty"
    empty_cases.append(all_zero)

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
    print(f"low: {len(path_cases)} path + {len(net_cases)} network + {len(empty_cases)} empty = {len(low)}")

# === 5d 入口：data_range 展开 → high ===

def expand_high_main():
    with open(os.path.join(out_dir, "S5_mapped_cases_low.json")) as f:
        low_cases = json.load(f)["cases"]

    def _is_empty(c):
        cid = c.get("id", "")
        return cid.endswith("_empty") or c["params"].get("_group") == "empty"

    empty_cases = [c for c in low_cases if _is_empty(c)]
    path_cases = [c for c in low_cases if not _is_empty(c) and c["params"].get("_group") != "network"]
    net_cases = [c for c in low_cases if c["params"].get("_group") == "network"]

    high = expand_high(path_cases) + empty_cases + expand_high(net_cases)

    with open(os.path.join(out_dir, "S5_mapped_cases_high.json"), "w") as f:
        json.dump({"cases": high}, f, ensure_ascii=False)
    print(f"high: expand({len(path_cases)} path) + {len(empty_cases)} empty + expand({len(net_cases)} network) = {len(high)}")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "5d":
        expand_high_main()
    else:
        merge_low()
