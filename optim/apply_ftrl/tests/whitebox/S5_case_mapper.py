"""S5_case_mapper.py — apply_ftrl 参数组合 → tensor 构造配置映射

由 S5_mapping_spec.md 散文逐条翻译生成。纯计算模块，禁止 import torch/torch_npu。
"""
import json
import math
import os
import random

# ============================================================
#  共享工具函数
# ============================================================

DTYPE_MAP = {
    "DT_BF16": "bfloat16",
    "DT_FLOAT16": "float16",
    "DT_FLOAT": "float32",
    "DT_FLOAT32": "float32",
    "bfloat16": "bfloat16",
    "float16": "float16",
    "float32": "float32",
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
    for p in sorted(_prime_factors(num), reverse=True):
        # 放到当前乘积最小的槽
        idx = min(range(parts), key=lambda i: result[i])
        result[idx] *= p

    if strategy == "nontrivial":
        # 尝试将 1 合并到非 1 的槽（尽量避免 1，num 因子不足时保留 1）
        ones = [i for i in range(parts) if result[i] == 1]
        non_ones = [i for i in range(parts) if result[i] > 1]
        # 无法保证全部 > 1，balanced 已足够满足本算子需求
        _ = (ones, non_ones)

    assert math.prod(result) == num, (num, parts, result)
    return tuple(result)


def _sample_attr(case, spec):
    """case 中有 spec['param'] 则直接取，否则按 sampling 策略采样。"""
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
        return random.uniform(sampling["min"], sampling["max"])
    return spec.get("default")


def _resolve_param(case, name, default):
    """case.get(name, default)。"""
    return case.get(name, default)


# ============================================================
#  map_case — 由 S5_mapping_spec.md 散文翻译生成
# ============================================================

# 与 var 完全相同（sync_with var）的逐元素输入
_SYNC_INPUTS = ("accum", "linear", "grad")
# 标量输入（0D 或 shape size 1），本映射固定采用 shape (1,)
_SCALAR_INPUTS = ("lr", "l1", "l2", "lr_power")


def map_case(case, rng=None):
    """
    case: 单条 case dict（字段为算子参数名）
    rng: random.Random
    返回: {"params": {...}, "tensors": {"inputs": {...}, "outputs": {...}}}
    """
    if rng is None:
        rng = random.Random()

    # 步骤 1：dtype 解析
    dtype_val = DTYPE_MAP.get(case["var_dtype"], case["var_dtype"])

    # 步骤 2：shape 参数解析
    total = _resolve_param(case, "shape", 256)

    # 步骤 3：输入空间构造
    inputs = {}

    # var（REQUIRED）：ndim ∈ [1,8]，balanced 分解总元素数
    var_ndim = rng.randint(1, 8)
    var_shape = _decompose(total, var_ndim)
    inputs["var"] = {"shape": var_shape, "dtype": dtype_val}

    # accum / linear / grad（sync_with var）：复制 var shape/dtype
    for name in _SYNC_INPUTS:
        inputs[name] = {"shape": var_shape, "dtype": dtype_val}

    # lr / l1 / l2 / lr_power（标量）：固定 shape (1,)
    for name in _SCALAR_INPUTS:
        inputs[name] = {"shape": (1,), "dtype": dtype_val}

    # 步骤 4：输出推导（var，same_as_input）
    outputs = {
        "var": {"shape": var_shape, "dtype": dtype_val},
    }

    # 步骤 5：属性采样 —— use_locking 不参与，忽略（不写入 params）

    # 步骤 6：const input —— 无

    # 步骤 7：组装返回
    return {
        "params": {**case},
        "tensors": {
            "inputs": inputs,
            "outputs": outputs,
        },
    }


# ============================================================
#  validate_config — L1 校验
# ============================================================

def validate_config(cfg, case):
    errors = []
    t = cfg["tensors"]
    inp = t["inputs"]
    out = t["outputs"]

    var_shape = inp["var"]["shape"]
    var_dtype = inp["var"]["dtype"]

    # var ndim ∈ [1,8]
    if not (1 <= len(var_shape) <= 8):
        errors.append(f"var ndim {len(var_shape)} not in [1,8]")

    # var dtype 合法值
    if var_dtype not in ("bfloat16", "float16", "float32"):
        errors.append(f"var dtype {var_dtype} illegal")

    # var 总元素数 == case["shape"]
    expected_total = _resolve_param(case, "shape", 256)
    if math.prod(var_shape) != expected_total:
        errors.append(
            f"var numel {math.prod(var_shape)} != shape param {expected_total}")

    # accum/linear/grad shape 与 var 相同、dtype 与 var 相同
    for name in _SYNC_INPUTS:
        if inp[name]["shape"] != var_shape:
            errors.append(f"{name} shape {inp[name]['shape']} != var {var_shape}")
        if inp[name]["dtype"] != var_dtype:
            errors.append(f"{name} dtype {inp[name]['dtype']} != var {var_dtype}")

    # lr/l1/l2/lr_power 为标量：ndim <= 1 且元素数 == 1，dtype 与 var 相同
    for name in _SCALAR_INPUTS:
        s = inp[name]["shape"]
        if len(s) > 1:
            errors.append(f"{name} ndim {len(s)} > 1 (must be scalar)")
        if math.prod(s) != 1:
            errors.append(f"{name} numel {math.prod(s)} != 1 (must be scalar)")
        if inp[name]["dtype"] != var_dtype:
            errors.append(f"{name} dtype {inp[name]['dtype']} != var {var_dtype}")

    # 输出 var same_as_input：shape/dtype 与输入 var 相同
    if out["var"]["shape"] != var_shape:
        errors.append(f"out var shape {out['var']['shape']} != in var {var_shape}")
    if out["var"]["dtype"] != var_dtype:
        errors.append(f"out var dtype {out['var']['dtype']} != in var {var_dtype}")

    return errors


# ============================================================
#  check_dim_diversity — ndim 覆盖率（WARNING，不阻塞）
# ============================================================

def check_dim_diversity(mapped_cases, rank_range, rank_constraints=None,
                        count_range=None):
    """检查 var ndim 覆盖率，返回 missing 列表（WARNING）。"""
    lo, hi = rank_range
    seen = set()
    for c in mapped_cases:
        seen.add(len(c["tensors"]["inputs"]["var"]["shape"]))
    missing = [n for n in range(lo, hi + 1) if n not in seen]
    if missing:
        import sys
        print(f"[DIVERSITY WARN] var ndim missing: {missing}", file=sys.stderr)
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
        cases_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "S2P2_cases.json")
    if out_file is None:
        out_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "S5_mapped_cases_path.json")

    mapped = load_mapped_configs(cases_file, id_prefix=id_prefix)
    with open(out_file, "w") as f:
        json.dump({"cases": mapped}, f, indent=2)

    print(f"Written {len(mapped)} cases to {out_file}")

    # ndim 覆盖率检查（var rank [1,8]，无跨 tensor ndim 依赖，非 DYNAMIC）
    check_dim_diversity(mapped, rank_range=(1, 8),
                        rank_constraints=None, count_range=None)


if __name__ == "__main__":
    main()
