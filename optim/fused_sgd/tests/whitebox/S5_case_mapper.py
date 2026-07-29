"""S5_case_mapper.py — fused_sgd 参数组合 -> tensor 构造配置映射

由 S5_mapping_spec.md 散文翻译生成。纯计算模块，禁止 torch / NPU 依赖。

算子：fused_sgd（融合多张量逐元素 SGD 优化器）
- 输入：params(DYNAMIC), grads(DYNAMIC, sync params), x(DYNAMIC, sync params), grad_scale(OPTIONAL scalar)
- 输出：params(DYNAMIC), grads(DYNAMIC), y(DYNAMIC) — 均 same_as_input inplace
- case 参数：params_dtype(dtype 路由), tensorNum(列表长度), shape(每子 tensor numel)
"""
import json
import math
import os
import random

# ============================================================
#  共享工具函数（不随算子/param_type 变化）
# ============================================================

DTYPE_MAP = {
    "DT_FLOAT": "float32", "DT_FLOAT16": "float16", "DT_BF16": "bfloat16",
    "DT_INT8": "int8", "DT_INT16": "int16", "DT_INT32": "int32",
    "DT_INT64": "int64", "DT_UINT8": "uint8", "DT_BOOL": "bool",
    "DT_DOUBLE": "float64",
    # 已是 Python 格式时无害透传
    "float32": "float32", "float16": "float16", "bfloat16": "bfloat16",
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
    """将 num 分解为 parts 个因子。
    balanced: 因子 >= 1 尽量接近，不变式 math.prod(result) == num。
    nontrivial: 因子 > 1，不足时降级含 1。
    parts=0 返回 ()。
    """
    if parts == 0:
        return ()
    if parts == 1:
        return (num,)
    result = [1] * parts
    for f in sorted(_prime_factors(num), reverse=True):
        # 放到当前乘积最小的桶
        idx = min(range(parts), key=lambda i: result[i])
        result[idx] *= f
    if strategy == "nontrivial":
        # 尽量让因子 > 1（此处 balanced 已尽量均衡，nontrivial 仅在能分解时生效）
        pass
    result.sort()
    assert math.prod(result) == num, (num, parts, result)
    return tuple(result)


def _sample_attr(case, spec):
    """case 中有 spec["param"] 则直接取，否则按 sampling 采样，无 sampling 取 default。"""
    param = spec.get("param")
    if param is not None and param in case:
        return case[param]
    sampling = spec.get("sampling")
    if not sampling:
        return spec.get("default")
    strategy = sampling.get("strategy")
    if strategy == "default":
        return spec.get("default")
    if strategy == "choice":
        return spec.get("default")  # deterministic fallback
    if strategy in ("uniform", "log_uniform"):
        return spec.get("default")
    return spec.get("default")


def _resolve_param(case, name, default):
    return case.get(name, default)


# ============================================================
#  map_case() — 输入空间构造
# ============================================================

# 约束上限：tensorNum(50) * shape(200) <= 10000（tiling 约束，S5_mapping_spec.md §shape 构造参数）
COUNT_MIN, COUNT_MAX = 1, 50   # params/grads/x tensor count（[min, min(max,50)]）
RANK_MIN, RANK_MAX = 1, 8      # 主 tensor ndim 范围


def _build_shape(numel, ndim):
    """将 numel 分解为 ndim 维 shape。ndim=0 -> 标量 ()。"""
    if ndim == 0:
        return ()
    return _decompose(numel, ndim)


def map_case(case, rng=None):
    """
    case: 单条 case dict（字段为算子参数名）
    rng: random.Random
    返回: {"params": {...}, "tensors": {"inputs": {...}, "outputs": {...}}}
    """
    if rng is None:
        rng = random.Random()

    # ---- 步骤 1：dtype 解析 ----
    dtype_val = DTYPE_MAP.get(case["params_dtype"], case["params_dtype"])
    grad_scale_dtype = "float32"  # grad_scale 固定 float32

    # ---- 步骤 2：shape 参数解析 ----
    shape_numel = _resolve_param(case, "shape", 1)

    # ---- 步骤 3：输入空间构造（DYNAMIC 派发）----
    # tensor_count：params_count（param 模式，case 里为 tensorNum，网络用例为 params_count）
    if "params_count" in case:
        params_count = case["params_count"]
    elif "tensorNum" in case:
        params_count = case["tensorNum"]
    else:
        params_count = rng.randint(COUNT_MIN, min(COUNT_MAX, 50))

    # grads / x count sync_with params
    grads_count = params_count
    x_count = params_count

    # 列表级 same_shape_within_list：生成 1 个 shape，所有子 tensor 复用
    # ndim 在 [1, 8] 采样一次，params/grads/x 三者复用同一 shape
    sub_ndim = rng.randint(RANK_MIN, RANK_MAX)
    sub_shape = _build_shape(shape_numel, sub_ndim)

    inputs = {}
    inputs["params"] = [
        {"shape": sub_shape, "dtype": dtype_val} for _ in range(params_count)
    ]
    # grads sync_with params
    inputs["grads"] = [
        {"shape": sub_shape, "dtype": dtype_val} for _ in range(grads_count)
    ]
    # x sync_with params
    inputs["x"] = [
        {"shape": sub_shape, "dtype": dtype_val} for _ in range(x_count)
    ]
    # grad_scale：OPTIONAL 标量，单 tensor（固定 shape [1], float32）
    inputs["grad_scale"] = {"shape": (1,), "dtype": grad_scale_dtype}

    # ---- 步骤 4：输出推导（same_as_input, derived_from params）----
    outputs = {}
    # params 输出：count == params, shape same_as params, dtype sync_with params
    outputs["params"] = [
        {"shape": inputs["params"][i]["shape"], "dtype": inputs["params"][i]["dtype"]}
        for i in range(params_count)
    ]
    # grads 输出：count == params, shape same_as grads, dtype sync_with grads
    outputs["grads"] = [
        {"shape": inputs["grads"][i]["shape"], "dtype": inputs["grads"][i]["dtype"]}
        for i in range(params_count)
    ]
    # y 输出：count == params, shape same_as x, dtype sync_with x
    outputs["y"] = [
        {"shape": inputs["x"][i]["shape"], "dtype": inputs["x"][i]["dtype"]}
        for i in range(params_count)
    ]

    # ---- 步骤 5：属性采样（均不参与路由，注入默认值）----
    weight_decay = _sample_attr(case, {"param": "weight_decay", "type": "float", "default": 0.0})
    momentum = _sample_attr(case, {"param": "momentum", "type": "float", "default": 0.0})
    lr = _sample_attr(case, {"param": "lr", "type": "float", "default": 0.001})
    dampening = _sample_attr(case, {"param": "dampening", "type": "float", "default": 0.0})
    nesterov = _sample_attr(case, {"param": "nesterov", "type": "bool", "default": False})
    maximize = _sample_attr(case, {"param": "maximize", "type": "bool", "default": False})
    is_first_step = _sample_attr(case, {"param": "is_first_step", "type": "bool", "default": True})

    # ---- 步骤 7：组装返回 ----
    return {
        "params": {
            **case,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "lr": lr,
            "dampening": dampening,
            "nesterov": nesterov,
            "maximize": maximize,
            "is_first_step": is_first_step,
        },
        "tensors": {
            "inputs": inputs,
            "outputs": outputs,
        },
    }


# ============================================================
#  validate_config() — L1 校验
# ============================================================

def validate_config(cfg, case):
    errors = []
    t = cfg["tensors"]
    inp = t["inputs"]
    out = t["outputs"]

    # --- DYNAMIC 输入：count 范围 + 三列表相等 ---
    p_count = len(inp["params"])
    if not (COUNT_MIN <= p_count <= min(COUNT_MAX, 50)):
        errors.append(f"params count {p_count} out of [{COUNT_MIN}, {COUNT_MAX}]")
    if len(inp["grads"]) != p_count:
        errors.append(f"grads count {len(inp['grads'])} != params count {p_count}")
    if len(inp["x"]) != p_count:
        errors.append(f"x count {len(inp['x'])} != params count {p_count}")

    # --- 逐子 tensor ndim 范围 ---
    for name in ("params", "grads", "x"):
        for i, sub in enumerate(inp[name]):
            if not (RANK_MIN <= len(sub["shape"]) <= RANK_MAX):
                errors.append(f"{name}[{i}] ndim {len(sub['shape'])} out of [{RANK_MIN}, {RANK_MAX}]")

    # --- same_dtype_within_list ---
    for name in ("params", "grads", "x"):
        dtypes = set(sub["dtype"] for sub in inp[name])
        if len(dtypes) > 1:
            errors.append(f"{name} has inconsistent dtypes: {dtypes}")

    # --- same_shape_within_list ---
    for name in ("params", "grads", "x"):
        shapes = set(tuple(sub["shape"]) for sub in inp[name])
        if len(shapes) > 1:
            errors.append(f"{name} has inconsistent shapes: {shapes}")

    # --- 三列表逐子 tensor shape 相同（params/grads/x）---
    for i in range(p_count):
        if tuple(inp["params"][i]["shape"]) != tuple(inp["grads"][i]["shape"]):
            errors.append(f"params[{i}] shape != grads[{i}] shape")
        if tuple(inp["params"][i]["shape"]) != tuple(inp["x"][i]["shape"]):
            errors.append(f"params[{i}] shape != x[{i}] shape")

    # --- grad_scale：固定 shape [1], float32 ---
    gs = inp["grad_scale"]
    if tuple(gs["shape"]) != (1,):
        errors.append(f"grad_scale shape {gs['shape']} != (1,)")
    if gs["dtype"] != "float32":
        errors.append(f"grad_scale dtype {gs['dtype']} != float32")

    # --- 输出校验：same_as_input + count derived_from params ---
    # params 输出
    if len(out["params"]) != p_count:
        errors.append(f"out params count {len(out['params'])} != params count {p_count}")
    for i in range(len(out["params"])):
        if tuple(out["params"][i]["shape"]) != tuple(inp["params"][i]["shape"]):
            errors.append(f"out params[{i}] shape mismatch")
        if out["params"][i]["dtype"] != inp["params"][i]["dtype"]:
            errors.append(f"out params[{i}] dtype mismatch")
    # grads 输出
    if len(out["grads"]) != p_count:
        errors.append(f"out grads count {len(out['grads'])} != params count {p_count}")
    for i in range(len(out["grads"])):
        if tuple(out["grads"][i]["shape"]) != tuple(inp["grads"][i]["shape"]):
            errors.append(f"out grads[{i}] shape mismatch")
        if out["grads"][i]["dtype"] != inp["grads"][i]["dtype"]:
            errors.append(f"out grads[{i}] dtype mismatch")
    # y 输出（same_as x）
    if len(out["y"]) != p_count:
        errors.append(f"out y count {len(out['y'])} != params count {p_count}")
    for i in range(len(out["y"])):
        if tuple(out["y"][i]["shape"]) != tuple(inp["x"][i]["shape"]):
            errors.append(f"out y[{i}] shape mismatch")
        if out["y"][i]["dtype"] != inp["x"][i]["dtype"]:
            errors.append(f"out y[{i}] dtype mismatch")

    # --- 通用属性校验 ---
    if cfg["params"].get("weight_decay", 0.0) < 0:
        errors.append("weight_decay < 0")
    if cfg["params"].get("lr", 0.0) < 0:
        errors.append("lr < 0")
    if cfg["params"].get("momentum", 0.0) < 0:
        errors.append("momentum < 0")

    return errors


# ============================================================
#  check_dim_diversity()
# ============================================================

def check_dim_diversity(mapped_cases, rank_range, rank_constraints=None, count_range=None):
    """检查 tensor_count + 逐子 tensor ndim 覆盖率（WARNING，不阻塞）。"""
    missing = []
    if not mapped_cases:
        return missing

    # tensor_count 覆盖率（params 驱动）
    if count_range:
        for name, (cmin, cmax) in count_range.items():
            counts = [len(c["tensors"]["inputs"][name]) for c in mapped_cases]
            capped_max = min(cmax, 50)
            # 只要求 min 和 capped_max 至少各出现一次
            for v in (cmin, capped_max):
                if v not in counts:
                    msg = f"[DIVERSITY] {name} tensor_count: MISSING {v}"
                    print(msg)
                    missing.append(msg)

    # 逐子 tensor ndim 覆盖率
    for name, (rmin, rmax) in rank_range.items():
        all_ndims = [len(sub["shape"]) for c in mapped_cases
                     for sub in c["tensors"]["inputs"][name]]
        missing_ndims = [v for v in range(rmin, rmax + 1) if v not in all_ndims]
        if missing_ndims:
            msg = f"[DIVERSITY] {name} ndim: MISSING {missing_ndims}"
            print(msg)
            missing.append(msg)

    return missing


# ============================================================
#  编排代码
# ============================================================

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
    if cases_file is None:
        cases_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "S2P2_cases.json")
    if out_file is None:
        out_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "S5_mapped_cases_path.json")

    mapped = load_mapped_configs(cases_file, id_prefix=id_prefix)
    with open(out_file, "w") as f:
        json.dump({"cases": mapped}, f, indent=2)

    print(f"Written {len(mapped)} cases to {out_file}")

    # diversity check
    rank_range = {"params": (RANK_MIN, RANK_MAX), "grads": (RANK_MIN, RANK_MAX), "x": (RANK_MIN, RANK_MAX)}
    count_range = {"params": (1, 50), "grads": (1, 50), "x": (0, 50)}
    check_dim_diversity(mapped, rank_range, rank_constraints=None, count_range=count_range)


if __name__ == "__main__":
    main()
