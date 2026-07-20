#!/usr/bin/env python3
# coding: utf-8
"""
S5_case_mapper.py — apply_adam_with_amsgrad 参数组合 -> tensor 构造配置

由 S5_mapping_spec.md 散文逐条翻译生成（Step 5a）。
纯计算模块：不 import torch / torch_npu，不依赖 NPU。
"""

import json
import math
import random

# ---------------------------------------------------------------- 共享工具

DTYPE_MAP = {
    "DT_FLOAT": "float32",
    "DT_FLOAT16": "float16",
    "DT_BF16": "bfloat16",
    "DT_INT32": "int32",
    "DT_INT64": "int64",
    "DT_INT8": "int8",
    "DT_UINT8": "uint8",
    "DT_BOOL": "bool",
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
    if parts == 0:
        return ()
    if parts == 1:
        return (num,)
    if num <= 1:
        # 0 或 1：首维承载 num，其余补 1
        return (num,) + (1,) * (parts - 1)

    slots = [1] * parts
    # 质因数从大到小贪心塞进当前最小的槽位 -> 各槽尽量接近
    for p in sorted(_prime_factors(num), reverse=True):
        idx = min(range(parts), key=lambda i: slots[i])
        slots[idx] *= p

    if strategy == "nontrivial":
        # 尽量让每个因子 > 1；质因数不足时降级含 1
        pass

    slots.sort(reverse=True)
    assert math.prod(slots) == num, "decompose invariant broken: %s != %s" % (slots, num)
    return tuple(slots)


def _sample_attr(case, spec):
    """case 中有 spec['param'] 则直接取，否则按 sampling 策略采样。"""
    if spec.get("param") in case:
        return case[spec["param"]]
    sampling = spec.get("sampling")
    if not sampling:
        return spec.get("default")
    strategy = sampling.get("strategy")
    if strategy == "choice":
        return random.choice(sampling["values"])
    if strategy == "uniform":
        return random.randint(sampling["min"], sampling["max"])
    return spec.get("default")


def _resolve_param(case, name, default):
    return case.get(name, default)


# ---------------------------------------------------------------- 映射

# S5_mapping_spec.md §输入 tensor：与 var 完全 sync_with 的数据张量
_SYNC_WITH_VAR = ("m", "v", "vhat", "grad")

# S5_mapping_spec.md §const input：6 个 ValueDepend(REQUIRED, TILING) 标量，shape 恒 (1,)
_CONST_SCALARS = (
    ("beta1_power", 0.9),
    ("beta2_power", 0.999),
    ("lr", 0.001),
    ("beta1", 0.9),
    ("beta2", 0.999),
    ("epsilon", 1e-08),
)

VAR_RANK_MIN = 1
VAR_RANK_MAX = 8


def map_case(case, rng=None):
    """
    case: 单条 case dict（字段为算子参数名，来自 S2P2_cases.json 或 S2P2_network_cases.json）
    rng:  random.Random，seed 由 load_mapped_configs 设置
    返回: {"params": {...}, "tensors": {"inputs": {...}, "outputs": {...}}}
    """
    if rng is None:
        rng = random.Random()

    # ---- 步骤 1：dtype 解析 ----
    # §dtype：所有 tensor 共用由 var_dtype 解析出的 dtype（fp32-only）
    dtype_val = DTYPE_MAP.get(case["var_dtype"], case["var_dtype"])

    # ---- 步骤 2：shape 参数解析 ----
    # §shape 构造参数：totalNum 是唯一的 shape 构造参数（= var 元素总数）
    totalNum = _resolve_param(case, "totalNum", 8)

    # ---- 步骤 3：输入空间构造（全部 REQUIRED） ----
    inputs = {}

    # §var（REQUIRED）：ndim ∈ [1,8] 随机；shape 由 totalNum balanced 分解
    # 网络用例直接给定 var_shape 时优先采用（§网络用例映射）
    explicit_shape = _resolve_param(case, "var_shape", None)
    if explicit_shape is not None:
        var_shape = tuple(explicit_shape)
    else:
        var_ndim = rng.randint(VAR_RANK_MIN, VAR_RANK_MAX)
        if totalNum == 0:
            # §映射规则汇总：totalNum=0 时首维取 0、其余维取 1，元素总数为 0
            var_shape = (0,) + (1,) * (var_ndim - 1)
        else:
            var_shape = _decompose(totalNum, var_ndim)

    inputs["var"] = {"shape": var_shape, "dtype": dtype_val}

    # §m/v/vhat/grad（REQUIRED）：dtype/rank/shape 全部 sync_with var
    for name in _SYNC_WITH_VAR:
        inputs[name] = {"shape": var_shape, "dtype": dtype_val}

    # §beta1_power ... §epsilon（REQUIRED）：shape 恒 (1,)，dtype sync_with var
    const_vals = {}
    for name, default in _CONST_SCALARS:
        inputs[name] = {"shape": (1,), "dtype": dtype_val}
        const_vals[name] = _resolve_param(case, name, default)

    # 按 def.cpp Input 注册顺序重排（TTK 依赖入参顺序）
    order = ["var", "m", "v", "vhat", "beta1_power", "beta2_power",
             "lr", "beta1", "beta2", "epsilon", "grad"]
    inputs = {k: inputs[k] for k in order}

    # ---- 步骤 4：输出推导 ----
    # §输出 tensor：只有 var 是注册输出端口（is_registered_port=true）。
    # m/v/vhat 为算法性 inplace，无输出端口，禁止写入 outputs。
    outputs = {"var": {"shape": var_shape, "dtype": dtype_val}}

    # ---- 步骤 5：属性采样 ----
    # §属性参与性判定：use_locking 不参与任何路径分支 -> 忽略，不写入 params

    # ---- 步骤 6：const input 值构造 ----
    # 6 个标量的值已由 **case 透传进 params（const_vals 保证缺失时兜底）

    # ---- 步骤 7：组装返回 ----
    params = {**case}
    params.update(const_vals)
    params.pop("var_shape", None)

    return {
        "params": params,
        "tensors": {"inputs": inputs, "outputs": outputs},
    }


# ---------------------------------------------------------------- 校验

def validate_config(cfg, case):
    """L1 校验"""
    errors = []
    t = cfg["tensors"]
    ins = t["inputs"]
    outs = t["outputs"]

    dtype_val = DTYPE_MAP.get(case["var_dtype"], case["var_dtype"])
    var_shape = ins["var"]["shape"]

    # var ndim ∈ [1,8]
    if not (VAR_RANK_MIN <= len(var_shape) <= VAR_RANK_MAX):
        errors.append("var ndim %d out of [%d,%d]" % (len(var_shape), VAR_RANK_MIN, VAR_RANK_MAX))

    # var 元素总数 == totalNum（网络用例无 totalNum 字段时跳过）
    total = _resolve_param(case, "totalNum", None)
    if total is not None and math.prod(var_shape) != total:
        errors.append("var shape %s prod=%d != totalNum=%d" % (var_shape, math.prod(var_shape), total))

    # §L3：var/m/v/vhat/grad 元素总数相同（tiling 只比 GetShapeSize）
    for name in _SYNC_WITH_VAR:
        if math.prod(ins[name]["shape"]) != math.prod(var_shape):
            errors.append("%s shape size != var shape size" % name)
        if ins[name]["dtype"] != dtype_val:
            errors.append("%s dtype %s != var dtype %s" % (name, ins[name]["dtype"], dtype_val))

    # 6 个标量 shape 恒 (1,)，dtype 同 var，值已写入 params
    for name, _ in _CONST_SCALARS:
        if tuple(ins[name]["shape"]) != (1,):
            errors.append("%s shape %s != (1,)" % (name, ins[name]["shape"]))
        if ins[name]["dtype"] != dtype_val:
            errors.append("%s dtype %s != var dtype %s" % (name, ins[name]["dtype"], dtype_val))
        if name not in cfg["params"]:
            errors.append("const input %s value missing from params" % name)

    # 输出：same_as_input(var)，且只有 var 一个端口
    if set(outs.keys()) != {"var"}:
        errors.append("outputs keys %s != {'var'}" % sorted(outs.keys()))
    if tuple(outs["var"]["shape"]) != tuple(var_shape):
        errors.append("output var shape %s != input var shape %s" % (outs["var"]["shape"], var_shape))
    if outs["var"]["dtype"] != dtype_val:
        errors.append("output var dtype %s != %s" % (outs["var"]["dtype"], dtype_val))

    # use_locking 不参与 -> 不应出现在 params
    if "use_locking" in cfg["params"]:
        errors.append("use_locking must not be injected (non-participating attr)")

    return errors


# ---------------------------------------------------------------- diversity

def check_dim_diversity(mapped_cases, rank_range, rank_constraints=None, count_range=None):
    """检查 ndim 覆盖率，返回 missing 列表（WARNING，不阻塞）"""
    missing = []
    seen = {}
    for cfg in mapped_cases:
        for name, spec in cfg["tensors"]["inputs"].items():
            seen.setdefault(name, set()).add(len(spec["shape"]))

    for name, (lo, hi) in rank_range.items():
        if name in _SYNC_WITH_VAR:
            continue  # sync_with var -> skipped，不报 MISSING
        got = seen.get(name, set())
        absent = [r for r in range(lo, hi + 1) if r not in got]
        if absent:
            missing.append("%s: ndim %s not covered" % (name, absent))
    return missing


# ---------------------------------------------------------------- 编排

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
            print("[WARN] case %s: %s" % (case.get("_group", "?"), errs))
        cfg["id"] = "%s%05d" % (id_prefix, len(results))
        results.append(cfg)

    return results


def main(cases_file=None, out_file=None, id_prefix="case"):
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    if cases_file is None:
        cases_file = os.path.join(here, "S2P2_cases.json")
    if out_file is None:
        out_file = os.path.join(here, "S5_mapped_cases_path.json")

    mapped = load_mapped_configs(cases_file, id_prefix=id_prefix)
    with open(out_file, "w") as f:
        json.dump({"cases": mapped}, f, indent=2)

    print("Written %d cases to %s" % (len(mapped), out_file))

    rank_range = {
        "var": (1, 8),
        "beta1_power": (1, 1), "beta2_power": (1, 1), "lr": (1, 1),
        "beta1": (1, 1), "beta2": (1, 1), "epsilon": (1, 1),
    }
    missing = check_dim_diversity(mapped, rank_range, rank_constraints=None, count_range=None)
    if missing:
        print("[DIVERSITY WARNING] " + "; ".join(missing), file=sys.stderr)


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    main(*args) if args else main()
