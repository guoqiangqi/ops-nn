"""S5_case_mapper.py — dynamic_quant_update_scatter 参数组合 -> tensor 构造配置

由 S5_mapping_spec.md 逐条翻译生成。纯计算模块：不 import torch / torch_npu，无 NPU 依赖。
"""
import json
import math
import random

# === 共享工具函数 ===

DTYPE_MAP = {
    "DT_INT8": "int8",
    "DT_INT32": "int32",
    "DT_INT64": "int64",
    "DT_FLOAT": "float32",
    "DT_FLOAT32": "float32",
    "DT_FLOAT16": "float16",
    "DT_BF16": "bfloat16",
}


def _prime_factors(n):
    """质因数分解，升序。n <= 1 返回 []。"""
    if n <= 1:
        return []
    factors = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            factors.append(d)
            n //= d
        d += 1
    if n > 1:
        factors.append(n)
    return factors


def _decompose(num, parts, strategy="balanced"):
    """将 num 分解为 parts 个因子，math.prod(result) == num。parts=0 返回 ()。"""
    if parts <= 0:
        return ()
    if parts == 1:
        return (num,)
    result = [1] * parts
    for f in sorted(_prime_factors(num), reverse=True):
        idx = min(range(parts), key=lambda i: result[i])
        result[idx] *= f
    if strategy == "nontrivial":
        # 因子 > 1，不足时降级含 1（本算子未使用该策略）
        result.sort(reverse=True)
    else:
        result.sort()
    assert math.prod(result) == num, f"_decompose({num}, {parts}) broke the product invariant"
    return tuple(result)


def _resolve_param(case, name, default):
    return case.get(name, default)


def _sample_attr(case, spec):
    param = spec.get("param")
    if param is not None and param in case:
        return case[param]
    sampling = spec.get("sampling")
    if not sampling:
        return spec.get("default")
    strategy = sampling.get("strategy")
    if strategy == "choice":
        return random.choice(sampling["values"])
    if strategy == "uniform":
        return random.randint(sampling["min"], sampling["max"])
    return spec.get("default")


# === indices 值域（控制量，逐条按真实 shape 计算）===

def compute_indices_value_domain(indices_rank, var4d_batch, var4d_axis, updates4d_axis):
    """indices 的合法值域，来源 S5_mapping_spec.md §输入 tensor.indices。

    kernel GetOutputOffset (regbase.h:97-118) 直接用 indices 值算 GM 偏移且无越界检查，
    故此处必须给出逐 case 的真实上界，严禁负值或越界值。
      indicesRank == 1 -> [0, var4dAxis - updates4dAxis]
      indicesRank == 2 -> [0, min(var4dBatch - 1, var4dAxis - updates4dAxis)]
    """
    axis_span = var4d_axis - updates4d_axis
    if indices_rank == 2:
        hi = min(var4d_batch - 1, axis_span)
    else:
        hi = axis_span
    assert hi >= 0, (
        f"indices value domain is empty: indicesRank={indices_rank} "
        f"var4dBatch={var4d_batch} var4dAxis={var4d_axis} updates4dAxis={updates4d_axis}"
    )
    return {"type": "range", "min": 0, "max": hi}


# === map_case ===

def map_case(case, rng=None):
    """case: 单条 case dict（字段为算子参数名）
    返回: {"params": {...}, "tensors": {"inputs": {...}, "outputs": {...}}}
    """
    if rng is None:
        rng = random.Random()

    # --- 步骤 1：dtype 解析 ---
    var_dtype = DTYPE_MAP.get(case["var_dtype"], case["var_dtype"])
    var_scale_dtype = DTYPE_MAP.get(case["var_scale_dtype"], case["var_scale_dtype"])
    indices_dtype = DTYPE_MAP.get(case["indices_dtype"], case["indices_dtype"])
    updates_dtype = DTYPE_MAP.get(case["updates_dtype"], case["updates_dtype"])
    smooth_dtype = updates_dtype  # sync_with updates (tiling_arch35.cpp:230-232)

    # --- 步骤 2：shape 参数解析 ---
    rank = _resolve_param(case, "rank", 4)
    axis = _resolve_param(case, "axis", 2)
    var4d_head = _resolve_param(case, "var4dHead", 1)
    quant_rept_num = _resolve_param(case, "quantReptNum", 1)
    original_last_dim = _resolve_param(case, "originalLastDim", 128)
    indices_rank = _resolve_param(case, "indicesRank", 1)
    updates4d_batch = _resolve_param(case, "updates4dBatch", 1)
    var4d_batch = _resolve_param(case, "var4dBatch", 1)
    var4d_axis = _resolve_param(case, "var4dAxis", 1)
    updates4d_axis = _resolve_param(case, "updates4dAxis", 1)
    has_smooth_scales = _resolve_param(case, "hasSmoothScales", 0)
    axis_attr_negative = _resolve_param(case, "axisAttrNegative", 0)

    # --- 步骤 3：输入空间构造（全部 REQUIRED 单 tensor 分支）---
    # head 段：dim 1 .. dim axis-1，乘积 = var4dHead；axis == 1 时为空
    head_dims = _decompose(var4d_head, axis - 1)
    # tail 中段：dim axis+1 .. dim rank-2，乘积 = quantReptNum；axis == rank-2 时为空
    tail_mid_dims = _decompose(quant_rept_num, rank - axis - 2)

    # var / updates 必须复用同一份 head_dims 与 tail_mid_dims（非 scatter 轴逐维相等）
    var_shape = (var4d_batch,) + head_dims + (var4d_axis,) + tail_mid_dims + (original_last_dim,)
    updates_shape = (updates4d_batch,) + head_dims + (updates4d_axis,) + tail_mid_dims + (original_last_dim,)
    var_scale_shape = var_shape[:-1] + (1,)
    indices_shape = (updates4d_batch,) if indices_rank == 1 else (updates4d_batch, 2)
    smooth_shape = (original_last_dim,) if has_smooth_scales else None

    inputs = {
        "var": {"shape": var_shape, "dtype": var_dtype},
        "var_scale": {"shape": var_scale_shape, "dtype": var_scale_dtype},
        "indices": {
            "shape": indices_shape,
            "dtype": indices_dtype,
            # 控制量：逐条按真实 shape 计算，不可被 operator_model 静态值覆盖
            "_value_domain": compute_indices_value_domain(
                indices_rank, var4d_batch, var4d_axis, updates4d_axis
            ),
        },
        "updates": {"shape": updates_shape, "dtype": updates_dtype},
        "smooth_scales": ({"shape": smooth_shape, "dtype": smooth_dtype} if smooth_shape else None),
    }

    # --- 步骤 4：输出推导（both same_as_input, infershape.cpp:36-48）---
    outputs = {
        "var": {"shape": var_shape, "dtype": var_dtype},
        "var_scale": {"shape": var_scale_shape, "dtype": "float32"},
    }

    # --- 步骤 5：属性采样 ---
    reduce_attr = _sample_attr(case, {"param": "reduce", "type": "string", "default": "update"})
    axis_attr = (axis - rank) if axis_attr_negative else axis

    # --- 步骤 6：const input —— 本算子无 ValueDepend 输入，跳过 ---

    # --- 步骤 7：组装返回 ---
    return {
        "params": {**case, "reduce": reduce_attr, "axis": axis_attr},
        "tensors": {"inputs": inputs, "outputs": outputs},
    }


# === validate_config（L1）===

def validate_config(cfg, case):
    errors = []
    t = cfg["tensors"]
    inp, outp = t["inputs"], t["outputs"]

    var_s = tuple(inp["var"]["shape"])
    vs_s = tuple(inp["var_scale"]["shape"])
    idx_s = tuple(inp["indices"]["shape"])
    upd_s = tuple(inp["updates"]["shape"])
    smooth = inp["smooth_scales"]

    rank = len(var_s)
    axis_param = _resolve_param(case, "axis", 2)
    axis_attr = cfg["params"]["axis"]
    norm_axis = axis_attr + rank if axis_attr < 0 else axis_attr

    # ndim
    if not (3 <= rank <= 8):
        errors.append(f"var ndim {rank} outside [3, 8]")
    if len(vs_s) != rank:
        errors.append(f"var_scale ndim {len(vs_s)} != var ndim {rank}")
    if len(upd_s) != rank:
        errors.append(f"updates ndim {len(upd_s)} != var ndim {rank}")
    if not (1 <= len(idx_s) <= 2):
        errors.append(f"indices ndim {len(idx_s)} outside [1, 2]")

    # axis 归一化后必须是内轴 (tiling_arch35.cpp:159-161)
    if not (0 < norm_axis < rank - 1):
        errors.append(f"normalized axis {norm_axis} is not an inner dim of rank {rank}")
    if norm_axis != axis_param:
        errors.append(f"normalized axis {norm_axis} != case axis {axis_param}")

    # 所有维度必须为正（不支持空 tensor, tiling_arch35.cpp:89-99）
    for name, s in (("var", var_s), ("var_scale", vs_s), ("indices", idx_s), ("updates", upd_s)):
        if any(d <= 0 for d in s):
            errors.append(f"{name} shape {s} has a non-positive dim")

    # indices (tiling_arch35.cpp:188-192, 265-268)
    if len(idx_s) == 2 and idx_s[1] != 2:
        errors.append(f"rank-2 indices last dim {idx_s[1]} != 2")
    if idx_s[0] != upd_s[0]:
        errors.append(f"indices.dim_0 {idx_s[0]} != updates.dim_0 {upd_s[0]}")

    # var_scale (tiling_arch35.cpp:243-250)
    if vs_s[:-1] != var_s[:-1]:
        errors.append(f"var_scale {vs_s} does not match var {var_s} before the last dim")
    if vs_s[-1] != 1:
        errors.append(f"var_scale last dim {vs_s[-1]} != 1")

    # updates vs var (tiling_arch35.cpp:252-274)
    if 0 < norm_axis < rank:
        for d in range(1, rank):
            if d == norm_axis:
                continue
            if upd_s[d] != var_s[d]:
                errors.append(f"updates.dim_{d} {upd_s[d]} != var.dim_{d} {var_s[d]}")
        if upd_s[0] > var_s[0]:
            errors.append(f"updates.dim_0 {upd_s[0]} > var.dim_0 {var_s[0]}")
        if upd_s[norm_axis] > var_s[norm_axis]:
            errors.append(f"updates scatter axis {upd_s[norm_axis]} > var {var_s[norm_axis]}")

        original_last_dim = upd_s[-1]
        var_tail = math.prod(var_s[norm_axis + 1:])
        upd_tail = math.prod(upd_s[norm_axis + 1:])
        if original_last_dim <= 0 or upd_tail % original_last_dim != 0:
            errors.append(f"updates merged tail {upd_tail} not divisible by originalLastDim {original_last_dim}")
        if var_tail % 32 != 0:
            errors.append(f"var merged int8 tail {var_tail} is not 32-byte aligned")

        var_elems, vs_elems, upd_elems = math.prod(var_s), math.prod(vs_s), math.prod(upd_s)
        if var_elems % original_last_dim != 0 or vs_elems != var_elems // original_last_dim:
            errors.append(f"var_scale elements {vs_elems} != varElements {var_elems} / {original_last_dim}")
        quant_rept_num = upd_tail // original_last_dim if original_last_dim else 0
        total_segments = upd_elems // original_last_dim if original_last_dim else 0
        if quant_rept_num <= 0 or total_segments <= 0 or total_segments % quant_rept_num != 0:
            errors.append(f"invalid quantized segment layout: segments={total_segments} rept={quant_rept_num}")

        # smooth_scales (tiling_arch35.cpp:286-290)
        if smooth is not None:
            ss = tuple(smooth["shape"])
            if len(ss) != 1 or ss[0] != original_last_dim:
                errors.append(f"smooth_scales {ss} must be rank-1 with length {original_last_dim}")
            if smooth["dtype"] != inp["updates"]["dtype"]:
                errors.append(f"smooth_scales dtype {smooth['dtype']} != updates dtype {inp['updates']['dtype']}")

    # 属性
    if cfg["params"].get("reduce") not in ("update", "none", ""):
        errors.append(f"reduce {cfg['params'].get('reduce')!r} is not supported")

    # indices 控制量值域（严禁负值 / 越界）
    vd = inp["indices"].get("_value_domain")
    if not vd or vd.get("type") != "range":
        errors.append("indices is missing a per-case range _value_domain")
    else:
        expected = compute_indices_value_domain(
            len(idx_s), var_s[0], var_s[norm_axis], upd_s[norm_axis]
        )
        if vd != expected:
            errors.append(f"indices _value_domain {vd} != per-case expected {expected}")
        if vd["min"] < 0 or vd["max"] < 0:
            errors.append(f"indices _value_domain {vd} admits negative index values")

    # 输出（same_as_input）
    if set(outp.keys()) != {"var", "var_scale"}:
        errors.append(f"outputs keys {sorted(outp.keys())} != ['var', 'var_scale']")
    else:
        if tuple(outp["var"]["shape"]) != var_s:
            errors.append(f"output var shape {outp['var']['shape']} != input var shape {var_s}")
        if outp["var"]["dtype"] != inp["var"]["dtype"]:
            errors.append(f"output var dtype {outp['var']['dtype']} != input var dtype {inp['var']['dtype']}")
        if tuple(outp["var_scale"]["shape"]) != vs_s:
            errors.append(f"output var_scale shape {outp['var_scale']['shape']} != input var_scale shape {vs_s}")
        if outp["var_scale"]["dtype"] != "float32":
            errors.append(f"output var_scale dtype {outp['var_scale']['dtype']} != float32")

    return errors


# === check_dim_diversity ===

def check_dim_diversity(mapped_cases, rank_range, rank_constraints=None, count_range=None):
    """检查 ndim 覆盖率，返回 missing 列表（WARNING，不阻塞）。"""
    import sys

    missing = []
    seen = {name: set() for name in rank_range}
    for c in mapped_cases:
        for name, spec in c["tensors"]["inputs"].items():
            if spec is None or name not in seen:
                continue
            seen[name].add(len(spec["shape"]))

    sync_targets = (rank_constraints or {}).get("sync_with", {})
    for name, (lo, hi) in rank_range.items():
        if name in sync_targets:
            print(f"[DIVERSITY] {name}: skipped (rank sync_with {sync_targets[name]})", file=sys.stderr)
            continue
        gap = sorted(set(range(lo, hi + 1)) - seen[name])
        if gap:
            missing.append((name, gap))
            print(f"[DIVERSITY][MISSING] {name}: ndim {gap} not covered (seen {sorted(seen[name])})",
                  file=sys.stderr)
    return missing


# === 编排 ===

def load_mapped_configs(cases_file, seed=42, id_prefix="case"):
    rng = random.Random(seed)
    with open(cases_file) as f:
        cases = json.load(f)

    results = []
    for case in cases:
        cfg = map_case(case, rng)
        errs = validate_config(cfg, case)
        if errs:
            print(f"[WARN] case {case.get('_group', '?')}: {errs}")
        cfg["id"] = f"{id_prefix}{len(results):05d}"
        results.append(cfg)
    return results


def main(cases_file=None, out_file=None, id_prefix="case"):
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    if cases_file is None:
        cases_file = os.path.join(here, "S2P2_cases.json")
    if out_file is None:
        out_file = os.path.join(here, "S5_mapped_cases_path.json")

    mapped = load_mapped_configs(cases_file, id_prefix=id_prefix)
    with open(out_file, "w") as f:
        json.dump({"cases": mapped}, f, indent=2)

    print(f"Written {len(mapped)} cases to {out_file}")

    check_dim_diversity(
        mapped,
        rank_range={"var": (3, 8), "var_scale": (3, 8), "indices": (1, 2),
                    "updates": (3, 8), "smooth_scales": (1, 1)},
        rank_constraints={"sync_with": {"var_scale": "var", "updates": "var"}},
        count_range=None,
    )
    return mapped


# === Step 5b：网络用例映射（规则见 S5_mapping_spec.md §网络用例映射）===

def map_network_to_path_cases(configs_file):
    """S2P1_low_configs.json -> S2P2_network_cases.json（字段全部为算子参数名）。

    config 给的是显式 shape，此处把它反解回 §shape 构造参数 定义的参数，
    使 map_case 正向构造出的 shape 与 config 原值逐维一致。
    """
    import re

    with open(configs_file) as f:
        configs = json.load(f)

    cases = []
    for cfg in configs:
        shapes = cfg["shapes"]
        var_shape = list(shapes["var_shape"])
        updates_shape = list(shapes["updates_shape"])
        indices_shape = list(shapes["indices_shape"])
        smooth_shape = shapes.get("smooth_scales_shape")

        rank = len(var_shape)
        # axis：首个 var 与 updates 不等的内轴；都相等时退化取 rank-2
        axis = next((i for i in range(1, rank - 1) if var_shape[i] != updates_shape[i]), rank - 2)

        original_last_dim = updates_shape[-1]
        var4d_tail = math.prod(var_shape[axis + 1:])

        case = {}
        # 直接映射
        case["rank"] = rank
        case["axis"] = axis
        case["var4dBatch"] = var_shape[0]
        case["updates4dBatch"] = updates_shape[0]
        case["var4dAxis"] = var_shape[axis]
        case["updates4dAxis"] = updates_shape[axis]
        case["originalLastDim"] = original_last_dim
        case["indicesRank"] = len(indices_shape)
        # 乘积映射
        case["var4dHead"] = math.prod(var_shape[1:axis])
        case["quantReptNum"] = var4d_tail // original_last_dim
        # dtype 映射
        case["var_dtype"] = "int8"
        case["var_scale_dtype"] = "float32"
        case["updates_dtype"] = cfg["dtypes"]
        m = re.search(r"indices\b[^.;]{0,24}?\b(int32|int64)\b", cfg.get("layer_context", ""))
        case["indices_dtype"] = m.group(1) if m else "int32"
        # 路由参数
        case["hasSmoothScales"] = 1 if smooth_shape else 0
        case["path"] = "T1K2" if smooth_shape else "T1K1"
        case["key"] = 0
        # attr 补全（取 default，不采样）
        case.setdefault("reduce", "update")
        case.setdefault("axisAttrNegative", 0)
        case["_group"] = "network"

        # 一致性自检：正向构造必须逐维还原 config 原值
        built = map_case(dict(case), random.Random(42))["tensors"]["inputs"]
        assert list(built["var"]["shape"]) == var_shape, f"{cfg['network_name']}: var shape mismatch"
        assert list(built["var_scale"]["shape"]) == list(shapes["var_scale_shape"]), \
            f"{cfg['network_name']}: var_scale shape mismatch"
        assert list(built["updates"]["shape"]) == updates_shape, f"{cfg['network_name']}: updates shape mismatch"
        assert list(built["indices"]["shape"]) == indices_shape, f"{cfg['network_name']}: indices shape mismatch"
        assert (list(built["smooth_scales"]["shape"]) if built["smooth_scales"] else None) == \
            (list(smooth_shape) if smooth_shape else None), f"{cfg['network_name']}: smooth_scales shape mismatch"

        cases.append(case)
    return cases


def network_main():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    low_configs_file = os.path.join(here, "S2P1_low_configs.json")
    network_cases_file = os.path.join(here, "S2P2_network_cases.json")
    network_out_file = os.path.join(here, "S5_mapped_cases_network.json")

    cases = map_network_to_path_cases(low_configs_file)
    with open(network_cases_file, "w") as f:
        json.dump(cases, f, indent=2)
    print(f"Written {len(cases)} cases to S2P2_network_cases.json")

    main(network_cases_file, network_out_file, id_prefix="network")

    with open(low_configs_file) as f:
        low_configs = json.load(f)
    with open(network_out_file) as f:
        mapped = json.load(f)
    for i, mc in enumerate(mapped["cases"]):
        mc["_source"] = low_configs[i].get("source", low_configs[i].get("network_name"))
        mc["_reason"] = low_configs[i].get("reason", low_configs[i].get("layer_context"))
    with open(network_out_file, "w") as f:
        json.dump(mapped, f, indent=2)
    print("Written S5_mapped_cases_network.json")


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) > 1 and _sys.argv[1] == "network":
        network_main()
    else:
        main()
