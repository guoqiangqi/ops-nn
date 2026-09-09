"""S5_case_mapper.py — wts_arq 参数组合 → tensor 构造配置（纯计算模块，无 torch/NPU 依赖）"""
import json
import math
import os
import random

# === 共享工具函数 ===

DTYPE_MAP = {
    "DT_FLOAT16": "float16",
    "DT_FLOAT": "float32",
    "DT_BF16": "bfloat16",
    "DT_INT8": "int8",
    "DT_INT32": "int32",
    "DT_INT64": "int64",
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
    """将 num 分解为 parts 个因子，不变式 prod(result) == num。parts=0 返回 ()。"""
    if parts == 0:
        return ()
    if parts == 1:
        return (num,)
    factors = _prime_factors(num)
    result = [1] * parts
    if strategy == "nontrivial":
        # 因子 > 1 优先，不足时降级含 1
        for i, f in enumerate(factors):
            if i < parts:
                result[i] = f
            else:
                # 合并到已有最小因子 >1 的槽位
                result[(i % parts)] *= f
        return tuple(result)
    # balanced: 因子 >= 1 尽量接近
    for f in sorted(factors, reverse=True):
        idx = result.index(min(result))
        result[idx] *= f
    return tuple(sorted(result))


def _sample_attr(case, spec):
    """case 中有 spec["param"] 则直接取，否则按 sampling 采样，无 sampling 取 default。"""
    name = spec["param"]
    if name in case:
        return case[name]
    sampling = spec.get("sampling")
    if sampling:
        strategy = sampling.get("strategy", "default")
        if strategy == "choice":
            return random.choice(sampling["values"])
        if strategy == "uniform":
            return random.uniform(sampling["min"], sampling["max"])
        if strategy == "log_uniform":
            lo, hi = math.log(sampling["min"]), math.log(sampling["max"])
            return math.exp(random.uniform(lo, hi))
    return spec.get("default")


def _resolve_param(case, name, default):
    return case.get(name, default)


# === map_case：由 S5_mapping_spec.md 散文翻译生成 ===


def map_case(case, rng=None):
    """
    case: 单条 case dict（字段为算子参数名，来自 S2P2_cases.json 或 S2P2_network_cases.json）
    rng: random.Random, seed 由 load_mapped_configs 设置
    返回: {"params": {...}, "tensors": {"inputs": {...}, "outputs": {...}}}
    """
    if rng is None:
        rng = random.Random()

    # 步骤 1：dtype 解析（w_dtype 控制全部 tensor）
    dtype_val = DTYPE_MAP.get(case["w_dtype"], case["w_dtype"])

    # 步骤 2：shape 参数解析（collapsed_shape compound 已展开为标量字段）
    shape_len = _resolve_param(case, "shapeLen", 1)
    dims = [_resolve_param(case, f"d{i}", 1) for i in range(shape_len)]
    flags = [_resolve_param(case, f"f{i}", 0) for i in range(shape_len)]

    # 步骤 3：输入空间构造（全部为 REQUIRED 单 tensor）
    inputs = {}
    w_shape = tuple(dims)
    minmax_shape = tuple(1 if flags[i] else dims[i] for i in range(shape_len))
    inputs["w"] = {"shape": w_shape, "dtype": dtype_val}
    inputs["w_min"] = {"shape": minmax_shape, "dtype": dtype_val}
    inputs["w_max"] = {"shape": minmax_shape, "dtype": dtype_val}

    # 步骤 4：输出推导（y: rule=same_as_input, input=w）
    outputs = {}
    outputs["y"] = {"shape": w_shape, "dtype": dtype_val}

    # 步骤 5：属性采样（num_bits 唯一合法值 8；offset_flag 不参与，忽略）
    num_bits = _sample_attr(case, {"param": "num_bits", "type": "int64", "default": 8})

    # 步骤 6：const input — 本算子无 ValueDepend 输入，跳过

    # 步骤 7：组装返回
    return {
        "params": {**case, "num_bits": num_bits},
        "tensors": {"inputs": inputs, "outputs": outputs},
    }


# === validate_config：L1 校验 ===

SHAPE_SIZE_LIMIT = 1 << 31


def validate_config(cfg, case):
    """L1 校验，返回错误列表"""
    errors = []
    t = cfg["tensors"]
    w = t["inputs"]["w"]
    w_min = t["inputs"]["w_min"]
    w_max = t["inputs"]["w_max"]
    y = t["outputs"]["y"]

    # w ndim 范围 [0, 8]
    if not (0 <= len(w["shape"]) <= 8):
        errors.append(f"w ndim {len(w['shape'])} out of [0, 8]")
    # dtype 合法值
    for name in ("w", "w_min", "w_max"):
        if t["inputs"][name]["dtype"] not in ("float16", "float32"):
            errors.append(f"{name} dtype {t['inputs'][name]['dtype']} illegal")
    if y["dtype"] not in ("float16", "float32"):
        errors.append(f"y dtype {y['dtype']} illegal")
    # w_min / w_max 与 w 同 rank
    if len(w_min["shape"]) != len(w["shape"]):
        errors.append("w_min rank != w rank")
    if len(w_max["shape"]) != len(w["shape"]):
        errors.append("w_max rank != w rank")
    # shape(w_min) == shape(w_max)
    if tuple(w_min["shape"]) != tuple(w_max["shape"]):
        errors.append("w_min shape != w_max shape")
    # 受限广播：w_min 每维 == 1 或 == w 对应维
    for d in range(min(len(w_min["shape"]), len(w["shape"]))):
        md, wd = w_min["shape"][d], w["shape"][d]
        if md != wd and md != 1:
            errors.append(f"w_min dim {d}={md} neither 1 nor w dim {wd}")
    # f_i=1 的广播轴要求 w 该维 > 1（否则 collapse flag 漂移）
    shape_len = case.get("shapeLen", len(w["shape"]))
    for d in range(min(shape_len, len(w["shape"]))):
        if case.get(f"f{d}", 0) == 1 and not (w["shape"][d] > 1):
            errors.append(f"f{d}=1 but w dim {d}={w['shape'][d]} <= 1, broadcast flag drift")
    # w 元素数 <= 2^31
    numel = math.prod(w["shape"]) if w["shape"] else 1
    if numel > SHAPE_SIZE_LIMIT:
        errors.append(f"w numel {numel} > 2^31")
    # y 与 w 完全一致
    if tuple(y["shape"]) != tuple(w["shape"]):
        errors.append("y shape != w shape")
    if y["dtype"] != w["dtype"]:
        errors.append("y dtype != w dtype")
    # num_bits 唯一合法值
    if cfg["params"].get("num_bits", 8) != 8:
        errors.append(f"num_bits {cfg['params'].get('num_bits')} != 8")
    return errors


# === check_dim_diversity ===


def check_dim_diversity(mapped_cases, rank_range, rank_constraints=None, count_range=None):
    """检查 ndim 覆盖率，返回 missing 列表（WARNING，不阻塞）。

    w 为独立 tensor（rank_range 检查）；w_min/w_max 为 sync_with w，标注 skipped。
    """
    lo, hi = rank_range
    covered = set()
    for c in mapped_cases:
        covered.add(len(c["tensors"]["inputs"]["w"]["shape"]))
    missing = [r for r in range(lo, hi + 1) if r not in covered]
    skipped = ["w_min", "w_max"]  # sync_with w
    if missing:
        print(f"[WARNING] dim diversity: w missing ranks {missing}; skipped (sync_with): {skipped}",
              file=__import__("sys").stderr)
    return missing


# === 编排 ===


def load_mapped_configs(cases_file, seed=42, id_prefix="case"):
    """批量映射：加载 JSON -> 逐 case 映射 -> 校验 -> 返回"""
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
    check_dim_diversity(mapped, rank_range=(0, 8), rank_constraints=None, count_range=None)


if __name__ == "__main__":
    main()
