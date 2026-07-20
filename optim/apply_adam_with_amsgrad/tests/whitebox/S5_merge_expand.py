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

# === 算子专属：const 标量不做 one-hot 展开（主 Agent 补充） ===
#
# beta1_power/beta2_power/lr/beta1/beta2/epsilon 六者在 _def.cpp 标了
# ValueDepend(REQUIRED, DependScope::TILING)，是 const input，其值经 params →
# TTK CSV 的 attributes 传递。TTK 的输入生成顺序为（ops-test-kit/ttk/core_modules/
# npu/op/input_generation.py:257-259）：
#     __realtime_random_input(context)        # 依 input_data_ranges 随机生成
#     __override_inputs_from_attributes(context)  # 用 attributes 中同名 key 覆写该输入
#     <__input__ plugin>                      # 本算子无
# 即：attributes 覆写发生在随机生成**之后**，且 :125-131 按 input 名逐个覆写。
# 因此对这 6 个 const 标量设置 _data_range 是**空操作**——无论标为 zero/tiny_pos/…，
# 最终落到 kernel 与 golden 的值恒为 attributes 里钉定的那个（如 beta1_power=0.9）。
#
# 后果：若照常 one-hot 展开这 6 个标量，会产出大量「仅 id 不同、实际输入完全相同」的
# 重复用例（实测 1224 条 / 占 high 的 36%），白白消耗上板时间，且 id 具误导性
# （`beta1_power_zero` 其实 beta1_power=0.9）。上一轮存量 CSV 正是如此（864 条空转）。
#
# 故此处跳过 const 标量的 one-hot。注意：这**不降低**覆盖度——这 6 个标量的取值覆盖
# 由 S2P2 的路由维度承担（beta1_power 取 0.1/0.5/0.9/1.0 覆盖 K1/K2 两条路径）。
# `all_*` 统一展开仍保留原逻辑（其 allowed 交集仍计入标量的 value_domain）。
CONST_SCALARS = ("beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon")


def expand_high(cases):
    """one-hot + 全统一展开。按 _value_domain 过滤不兼容 data_range。
    const 标量（CONST_SCALARS）不参与 one-hot：其 _data_range 被 attributes 覆写，是空操作。"""
    if not cases:
        return []
    expanded = []
    input_names = [n for n, s in cases[0]["tensors"]["inputs"].items()
                   if s is not None and n not in CONST_SCALARS]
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

# S5_mapping_spec.md §shape 构造参数：totalNum 控制 var 全部维度的乘积；
# m/v/vhat/grad 经 sync_with var 传导。6 个标量是 const input（shape 固定 (1,)），不参与空化。
_NULLABLE = ("var", "m", "v", "vhat", "grad")
_OUT_SYNC = {"var": "var"}  # 唯一注册输出端口 var，规则 same_as_input(var)

def supplement_empty_cases(mapped_path_cases, seed=42):
    """从 1 个随机 path case 模板生成空 tensor 变体（REQUIRED 分支）。"""
    if not mapped_path_cases:
        return []
    import random
    rng = random.Random(seed)

    # 模板须有非空 shape 才能逐维置零
    candidates = [c for c in mapped_path_cases
                  if math.prod(c["tensors"]["inputs"]["var"]["shape"]) > 0]
    if not candidates:
        return []
    template = rng.choice(candidates)

    max_id = 0
    for c in mapped_path_cases:
        cid = c.get("id", "case00000")
        num = int(cid.replace("case", "").split("_")[0])
        max_id = max(max_id, num)

    base_shape = list(template["tensors"]["inputs"]["var"]["shape"])

    # Phase 1：可空化维度 = var 的每个 dim（m/v/vhat/grad 由 sync_with 传播）
    shapes = []
    for d in range(len(base_shape)):
        s = list(base_shape)
        s[d] = 0
        shapes.append(s)
    # 全零兜底：可空化 tensor 全维度置 0，const input（6 个标量）保持 (1,)
    shapes.append([0] * len(base_shape))

    # 跨变体去重（按 input shape 签名）
    empty_cases = []
    seen = set()
    idx = 0
    for s in shapes:
        sig = tuple(s)
        if sig in seen:
            continue
        seen.add(sig)

        variant = copy.deepcopy(template)
        # sync_with 传播零化到 var/m/v/vhat/grad
        for name in _NULLABLE:
            variant["tensors"]["inputs"][name]["shape"] = list(s)
        # 更新 outputs（same_as_input(var)）
        for out_name, src in _OUT_SYNC.items():
            variant["tensors"]["outputs"][out_name]["shape"] = \
                list(variant["tensors"]["inputs"][src]["shape"])

        # params 中受 shape 变更影响的字段同步：totalNum = var 元素总数 = 0
        variant["params"] = dict(template["params"])
        variant["params"]["totalNum"] = math.prod(s)
        variant["params"]["_group"] = "totalNum_empty"

        variant["id"] = f"case{max_id + 1 + idx:05d}_var_empty"
        variant["_data_range"] = "normal"
        idx += 1
        empty_cases.append(variant)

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

    n_path, n_net = len(path_cases), len(net_cases)
    path_cases = [c for c in path_cases
                  if all(_max_numel(v) <= 100_000_000
                         for v in c["tensors"]["inputs"].values())]
    net_cases = [c for c in net_cases
                 if all(_max_numel(v) <= 100_000_000
                        for v in c["tensors"]["inputs"].values())]
    print("filter >1e8 elements: path %d -> %d, network %d -> %d"
          % (n_path, len(path_cases), n_net, len(net_cases)))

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
    print("Written %d low cases (path %d + network %d + empty %d)"
          % (len(low), len(path_cases), len(net_cases), len(empty_cases)))

# === 5d 入口：data_range 展开 → high ===

def expand_high_main():
    with open(os.path.join(out_dir, "S5_mapped_cases_low.json")) as f:
        low_cases = json.load(f)["cases"]

    def _is_empty(c):
        # 主 Agent 补充：除 supplement_empty_cases 产出的 `*_empty` 变体外，
        # T1K1 本身就是 totalNum==0 的空 tensor 路径（S2P2 param_def 的 empty_tensor group）。
        # 空 tensor 的 5 个数据张量元素数为 0，对其设 data_range 无任何可观测效果
        # （kernel Process 在 blockLength_==0 时直接早退，kernel.h:231-233），
        # 展开只会得到 43 条完全相同的用例。故一并按「空 tensor 变体恒 normal」处理，不展开。
        cid = c.get("id", "")
        if cid.endswith("_empty"):
            return True
        return c["params"].get("totalNum") == 0

    empty_cases = [c for c in low_cases if _is_empty(c)]
    path_cases = [c for c in low_cases if not _is_empty(c) and c["params"].get("_group") != "network"]
    net_cases = [c for c in low_cases if c["params"].get("_group") == "network"]

    # === 算子专属：high 展开 base 子集选取（主 Agent 补充） ===
    #
    # 依据：data_range 是**逐元素数值域**维度，而本算子的代码路径完全由 totalNum
    # （分核/UB 切分/loopCount）与 beta1_power（denom 分支）决定 —— 二者与张量元素的
    # 数值大小无关。VF body 对每个元素执行同一串定长指令（kernel.h:256-292），不存在
    # 依数值取值的分支。故「data_range × 全部 path shape」的完全交叉不产生新信息：
    # 同一 data_range 标签在 totalNum=8 与 totalNum=786433 上走的是同一段计算代码。
    #
    # 因此 high 的展开 base 取「代表性子集」：
    #   - 全部 18 条 network 用例：真实网络张量形状 + 真实数值分布，是数值域验证的主场；
    #   - 每条 reachable 非空路径各取 1 条代表（T3K1/T3K2/T4K1/T4K2）：保证每条路径
    #     仍完整见过全部 data_range 标签（含 K2 除零保护分支 × 各数值域的组合）。
    # 空 tensor 变体按 skill 规定恒 normal，原样保留、不展开。
    #
    # 规模：(18 network + 4 path) × 43 变体 + 8 empty ≈ 954，叠加 low 59 → 总计 ≈ 1013，
    # 契合本算子约 1000 条 / 4 小时的上板预算（单例均值 ≤14.4s）。
    # 若完全交叉则为 51 × 43 + 8 = 2201，其中约 1250 条为无新信息的冗余，
    # 会使总量翻倍并挤占预算。
    _seen = set()
    repr_path_cases = []
    for c in path_cases:
        pid = c["params"].get("path")
        if pid not in _seen:
            _seen.add(pid)
            repr_path_cases.append(c)

    high = expand_high(repr_path_cases) + empty_cases + expand_high(net_cases)

    with open(os.path.join(out_dir, "S5_mapped_cases_high.json"), "w") as f:
        json.dump({"cases": high}, f, ensure_ascii=False)
    print("Written %d high cases (path %d x expand + empty %d + network %d x expand)"
          % (len(high), len(path_cases), len(empty_cases), len(net_cases)))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "5d":
        expand_high_main()
    else:
        merge_low()
