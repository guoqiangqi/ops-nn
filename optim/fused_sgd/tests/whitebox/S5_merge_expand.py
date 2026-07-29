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

# === 算子专属：supplement_empty_cases（DYNAMIC 分支）===
#
# fused_sgd：params(DYNAMIC) 驱动，grads/x sync_with params（三列表 count/shape 相同）。
# 输出 params/grads/y 均 same_as_input（y same_as x）。
# 按子 tensor 位置采样生成空 tensor 变体，sync_with 传播到 grads/x 及对应输出。

def supplement_empty_cases(mapped_path_cases, seed=42):
    if not mapped_path_cases:
        return []
    import random
    rng = random.Random(seed)
    template = rng.choice(mapped_path_cases)

    name = "params"        # 驱动 DYNAMIC 输入
    out = "params"         # 驱动 DYNAMIC 输出（same_as params）
    sync_inputs = ["grads", "x"]        # sync_with params 的输入列表
    # 输出与其 shape 来源输入的对应：params<-params, grads<-grads, y<-x
    out_src = {"params": "params", "grads": "grads", "y": "x"}

    max_id = 0
    for c in mapped_path_cases:
        cid = c.get("id", "case00000")
        num = int(cid.replace("case", ""))
        if num > max_id:
            max_id = num

    def _apply_full(variant, tensor_idx):
        """将三列表在 tensor_idx 处的子 tensor 全维度置 0，并同步所有输出。"""
        for lst in [name] + sync_inputs:
            sub = variant["tensors"]["inputs"][lst][tensor_idx]
            sub["shape"] = tuple([0] * len(sub["shape"]))
        for oname, src in out_src.items():
            variant["tensors"]["outputs"][oname][tensor_idx]["shape"] = \
                variant["tensors"]["inputs"][src][tensor_idx]["shape"]

    def _apply_partial(variant, tensor_idx, max_dim):
        """将三列表在 tensor_idx 处的子 tensor 的 max_dim 维置 0，并同步输出。"""
        for lst in [name] + sync_inputs:
            sub = variant["tensors"]["inputs"][lst][tensor_idx]
            shp = list(sub["shape"])
            if len(shp) > max_dim:
                shp[max_dim] = 0
                sub["shape"] = tuple(shp)
        for oname, src in out_src.items():
            variant["tensors"]["outputs"][oname][tensor_idx]["shape"] = \
                variant["tensors"]["inputs"][src][tensor_idx]["shape"]

    # Phase 1：筛选 ndim>0 的子 tensor 索引（params 驱动）
    valid_indices = [i for i, sub in enumerate(template["tensors"]["inputs"][name])
                     if len(sub["shape"]) > 0]

    positions = []
    seen = set()
    for label, pos in [("first_empty", valid_indices[0] if valid_indices else -1),
                       ("middle_empty", valid_indices[len(valid_indices) // 2] if valid_indices else -1),
                       ("last_empty", valid_indices[-1] if valid_indices else -1)]:
        if pos >= 0 and pos not in seen:
            positions.append((label, pos, "full"))
            seen.add(pos)

    if valid_indices:
        partial_idx = max(valid_indices,
                          key=lambda i: len(template["tensors"]["inputs"][name][i]["shape"]))
        partial_ndim = len(template["tensors"]["inputs"][name][partial_idx]["shape"])
        if partial_ndim >= 2:
            positions.append(("partial_empty", partial_idx, "partial"))

    # Phase 2：变体生成
    empty_cases = []
    idx = 0
    for label, tensor_idx, mode in positions:
        variant = copy.deepcopy(template)
        if mode == "full":
            _apply_full(variant, tensor_idx)
        else:  # partial：最大维度值置零
            shape = list(variant["tensors"]["inputs"][name][tensor_idx]["shape"])
            max_dim = shape.index(max(shape))
            _apply_partial(variant, tensor_idx, max_dim)
        variant["id"] = f"case{max_id+1+idx:05d}_{name}_{label}"
        variant["_data_range"] = "normal"
        idx += 1
        empty_cases.append(variant)

    # all_empty 兜底：所有子 tensor 全维度置 0
    all_empty = copy.deepcopy(template)
    for tensor_idx in range(len(all_empty["tensors"]["inputs"][name])):
        _apply_full(all_empty, tensor_idx)
    all_empty["id"] = f"case{max_id+1+idx:05d}_{name}_all_empty"
    all_empty["_data_range"] = "normal"
    empty_cases.append(all_empty)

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
