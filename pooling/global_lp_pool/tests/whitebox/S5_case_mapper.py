"""
S5_case_mapper.py — Step 5 Case Mapper for GlobalLpPool

Maps S2P2_cases.json abstract parameter combinations into concrete
tensor construction configurations (shape + dtype).

Execution: python3 S5_case_mapper.py  (generates S5_mapped_cases_path.json)
"""

import json
import math
import random
import re
import ast
import copy
import heapq
import sys


# ── utility ──────────────────────────────────────────────────────────

def _prime_factors(n):
    """Return sorted list of prime factors of n (n > 1)."""
    if n <= 1:
        return []
    factors = []
    d = 2
    temp = n
    while d * d <= temp:
        while temp % d == 0:
            factors.append(d)
            temp //= d
        d += 1 if d == 2 else 2
    if temp > 1:
        factors.append(temp)
    return factors


def _balanced_decompose(num, parts):
    """Decompose num into `parts` factors such that prod(result) == num.
    Factors are as balanced as possible using min-heap algorithm.
    Allows factor=1.  For num=0, returns (0,)*parts (empty tensor).
    Returns tuple of ints.
    """
    if parts <= 0:
        raise ValueError(f"parts must be > 0, got {parts}")
    if num == 0:
        return tuple([0] * parts)
    if parts == 1:
        return (num,)
    primes = _prime_factors(abs(num))
    if not primes:
        return (1,) * parts
    heap = [(1, i) for i in range(parts)]
    heapq.heapify(heap)
    buckets = [1] * parts
    primes_sorted = sorted(primes, reverse=True)
    for p in primes_sorted:
        val, idx = heapq.heappop(heap)
        buckets[idx] = val * p
        heapq.heappush(heap, (buckets[idx], idx))
    return tuple(buckets)


def _balanced_decompose_nontrivial(num, parts):
    """Same as _balanced_decompose but requires each factor > 1.
    Falls back to containing 1s if insufficient prime factors.
    For num=0, returns (0,)*parts.
    """
    if parts <= 0:
        raise ValueError(f"parts must be > 0, got {parts}")
    if num == 0:
        return tuple([0] * parts)
    if parts == 1:
        return (num,) if num > 1 else (1,)
    primes = _prime_factors(abs(num))
    if len(primes) < parts:
        return _balanced_decompose(num, parts)
    heap = [(1, i) for i in range(parts)]
    heapq.heapify(heap)
    buckets = [1] * parts
    primes_sorted = sorted(primes, reverse=True)
    for p in primes_sorted:
        val, idx = heapq.heappop(heap)
        buckets[idx] = val * p
        heapq.heappush(heap, (buckets[idx], idx))
    result = tuple(buckets)
    if all(f > 1 for f in result):
        return result
    return _balanced_decompose(num, parts)


def _resolve_param(case, param_name, sp):
    """Resolve a shape param value by priority:
    case[param] > group_defaults[group] > default
    sp is the shape_params dict.
    """
    group = case.get("_group", None)
    param_def = sp.get(param_name, {})

    if param_name in case:
        return case[param_name]

    if group and "group_defaults" in param_def:
        gd = param_def["group_defaults"]
        if group in gd:
            return gd[group]

    if "default" in param_def:
        return param_def["default"]

    raise KeyError(f"Cannot resolve param '{param_name}' for group '{group}' (no value in case, no default)")


# ── AST-based safe expression evaluator ────────────────────────────

_WHEN_ALLOWED = {
    ast.Expression, ast.BoolOp, ast.Compare, ast.BinOp, ast.UnaryOp,
    ast.Name, ast.Constant, ast.Module, ast.Load,
    ast.And, ast.Or, ast.Not,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.USub, ast.UAdd,
}


def _eval_when(expr_str, case):
    """Safely evaluate a when expression using AST whitelist."""
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        ntype = type(node)
        if ntype not in _WHEN_ALLOWED:
            return False
        if ntype == ast.Name:
            if node.id not in case and node.id not in ("True", "False", "None"):
                return False
    env = {**case, "True": True, "False": False, "None": None}
    try:
        result = eval(expr_str, {"__builtins__": {}}, env)
        return bool(result)
    except Exception:
        return False


class _TensorView:
    """Wrapper for tensor shape to support .shape attribute access in derived expressions."""
    __slots__ = ("shape",)
    def __init__(self, shape):
        self.shape = tuple(shape)
    def __repr__(self):
        return f"_TensorView({self.shape})"


def _eval_derived_expr(expr_str, tensor_shapes):
    """Evaluate a derived.expr expression safely.
    tensor_shapes: dict of {tensor_name: [shape_dims]}
    The expression can use `tensor_name.shape` and `tensor_name_ndim`.
    """
    allowed = {
        ast.Expression, ast.Tuple, ast.List, ast.Name, ast.Constant,
        ast.Attribute, ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp,
        ast.Module, ast.Load, ast.Store,
        ast.Add, ast.Sub, ast.Mult,
        ast.USub, ast.UAdd,
        ast.Call,
    }
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        ntype = type(node)
        if ntype not in allowed:
            return None
        if ntype == ast.Call:
            if not (isinstance(node.func, ast.Name) and node.func.id == "len"):
                return None
        if ntype == ast.Attribute:
            if node.attr != "shape":
                return None
        if ntype == ast.Name:
            # Accept tensor names, tensor_ndim references, and safe builtins
            if node.id in tensor_shapes:
                continue
            if node.id.endswith("_ndim") and node.id[:-5] in tensor_shapes:
                continue
            if node.id in ("True", "False", "None", "len"):
                continue
            return None

    eval_env = {}
    for name, shape in tensor_shapes.items():
        eval_env[name] = _TensorView(shape)
        eval_env[f"{name}_ndim"] = len(shape)
    eval_env["len"] = len
    eval_env["True"] = True
    eval_env["False"] = False
    eval_env["None"] = None
    try:
        result = eval(expr_str, {"__builtins__": {}}, eval_env)
        return tuple(result)
    except Exception:
        return None


def _apply_ndim_constraints(lo, hi, constraints, case):
    """Apply tensor_constraints to reduce ndim range."""
    if not constraints:
        return lo, hi
    for entry in constraints:
        when_expr = entry.get("when", "True")
        if _eval_when(when_expr, case):
            cmin = entry.get("min", lo)
            cmax = entry.get("max", hi)
            lo = max(lo, cmin)
            hi = min(hi, cmax)
    return lo, hi


# ── dtype mapping ───────────────────────────────────────────────────

DTYPE_MAP = {
    "DT_FLOAT": "float32",
    "DT_FLOAT16": "float16",
    "DT_BF16": "bfloat16",
    "float32": "float32",
    "float16": "float16",
    "bfloat16": "bfloat16",
}


# ── attr sampling ──────────────────────────────────────────────────

def _sample_attr(case, name, spec):
    """Sample or resolve an attribute value."""
    param = spec.get("param", name)
    if param in case:
        val = case[param]
    elif "sampling" in spec:
        sampling = spec["sampling"]
        strategy = sampling.get("strategy", "default")
        if strategy == "default":
            val = spec.get("default", 0)
        elif strategy == "choice":
            val = random.choice(sampling.get("values", [0]))
        elif strategy == "uniform":
            lo, hi = sampling.get("range", (0, 1))
            val = random.uniform(lo, hi)
        elif strategy == "log_uniform":
            lo, hi = sampling.get("range", (1e-6, 1e6))
            val = 10 ** random.uniform(math.log10(lo), math.log10(hi))
        else:
            val = spec.get("default", 0)
    else:
        val = spec.get("default", None)
        if val is None and spec.get("required", False):
            raise KeyError(f"Required attr '{name}' not found in case and no default")

    coerce = spec.get("coerce", None)
    if coerce == "float":
        return float(val)
    elif coerce == "int":
        return int(val)
    elif coerce == "str":
        return str(val)
    return val


# ── map_case ────────────────────────────────────────────────────────

def map_case(case, rng, sm, model):
    """Map a single case from S2P2_cases.json to a tensor construction config.

    Args:
        case: single case dict from S2P2_cases.json
        rng: random.Random instance
        sm: shape_mapping dict from S2P1_operator_model.json
        model: operator_model dict (inputs + outputs)

    Returns:
        case_output dict with params and tensors
    """
    # 1. Parse dtype
    dtype_param = sm["dtype"]["param"]
    dtype_key = case.get(dtype_param, sm["dtype"].get("default", "float16"))
    dtype_str = DTYPE_MAP.get(dtype_key, dtype_key)

    # 2. Resolve attrs
    attrs = {}
    for name, spec in sm.get("attrs", {}).items():
        val = _sample_attr(case, name, spec)
        if val is not None:
            attrs[name] = val

    # 3. Resolve shape_params
    shape_params = sm["shape_params"]
    resolved_sp = {}
    for pname in shape_params:
        try:
            resolved_sp[pname] = _resolve_param(case, pname, shape_params)
        except KeyError:
            pass

    # 4. Determine ndim
    ndim_spec = sm["ndim"]
    ndim_source = ndim_spec.get("source", "random")
    ndim_range = ndim_spec.get("range", [4, 5])

    if ndim_source == "from_param":
        ndim_param = ndim_spec.get("param", None)
        if ndim_param and ndim_param in case:
            ndim = int(case[ndim_param])
        elif "fallback_range" in ndim_spec:
            ndim = rng.randint(ndim_spec["fallback_range"][0], ndim_spec["fallback_range"][1])
        else:
            ndim = rng.randint(ndim_range[0], ndim_range[1])
    else:
        ndim = rng.randint(ndim_range[0], ndim_range[1])

    # 5. Build input tensor shapes
    inputs_cfg = {}
    input_specs = sm["inputs"]
    tensor_constraints = ndim_spec.get("tensor_constraints", {})

    for iname, ispec in input_specs.items():
        rule = ispec["rule"]
        if rule == "decompose":
            dec = ispec.get("decompose", {})
            leading = dec.get("leading", None)
            trailing_list = dec.get("trailing", [])
            parts_expr_str = dec.get("parts_expr", "ndim - len(trailing)")

            # --- Determine leading_dims_count ---
            # Use a dummy trailing length for parts_expr evaluation
            dummy_trailing_len = len(trailing_list)
            leading_env = {"ndim": ndim, "trailing": tuple([0] * dummy_trailing_len)}
            try:
                leading_dims_count = int(eval(parts_expr_str, {"__builtins__": {}}, leading_env))
            except Exception:
                leading_dims_count = ndim - dummy_trailing_len

            if leading_dims_count < 0:
                leading_dims_count = 0

            # --- Build leading shape ---
            if leading_dims_count == 0:
                leading_shape = ()
            elif leading:
                prod_val = _resolve_param(case, leading["param"], shape_params)
                try:
                    if leading.get("strategy", "balanced") == "balanced_nontrivial":
                        leading_shape = _balanced_decompose_nontrivial(int(prod_val), leading_dims_count)
                    else:
                        leading_shape = _balanced_decompose(int(prod_val), leading_dims_count)
                except (ValueError, ZeroDivisionError):
                    # num=0 case (empty_A): fill with zeros
                    leading_shape = tuple([0] * leading_dims_count)
            else:
                leading_shape = ()

            total_leading_dims = len(leading_shape)

            # --- Build trailing shape ---
            trailing_dims_needed = ndim - total_leading_dims

            if trailing_dims_needed <= 0:
                trailing_shape = ()
            elif len(trailing_list) == 1 and trailing_list[0].get("strategy") == "balanced":
                # Single trailing param with balanced strategy:
                # decompose the param value across trailing_dims_needed parts
                te_param = trailing_list[0]["param"]
                te_val = _resolve_param(case, te_param, shape_params)
                try:
                    trailing_shape = _balanced_decompose(int(te_val), trailing_dims_needed)
                except (ValueError, ZeroDivisionError):
                    trailing_shape = tuple([0] * trailing_dims_needed)
            else:
                # Standard trailing: one trailing element per dim
                trailing_shape = []
                for te in trailing_list:
                    te_param = te["param"]
                    te_val = _resolve_param(case, te_param, shape_params)
                    trailing_shape.append(int(te_val))
                trailing_shape = tuple(trailing_shape)

            shape = list(leading_shape) + list(trailing_shape)
            inputs_cfg[iname] = {"shape": shape, "dtype": dtype_str}

        elif rule == "sync_with":
            target = ispec["sync_with"]
            if target in inputs_cfg:
                inputs_cfg[iname] = copy.deepcopy(inputs_cfg[target])
            else:
                raise KeyError(f"sync_with target '{target}' not yet constructed for '{iname}'")

        elif rule == "fixed":
            inputs_cfg[iname] = {
                "shape": list(ispec.get("shape", [1])),
                "dtype": ispec.get("dtype", dtype_str)
            }

        elif rule == "optional":
            opt_param = ispec.get("optional_param", None)
            present = bool(case.get(opt_param, False)) if opt_param else False
            if present:
                sub_spec = ispec.get("shape_when_present", {})
                sub_rule = sub_spec.get("rule", "fixed")
                if sub_rule == "decompose":
                    sub_dec = sub_spec.get("decompose", {})
                    sub_leading = sub_dec.get("leading", None)
                    sub_trailing_list = sub_dec.get("trailing", [])
                    sub_trailing_shape = []
                    for ste in sub_trailing_list:
                        ste_val = _resolve_param(case, ste["param"], shape_params)
                        sub_trailing_shape.append(int(ste_val))
                    sub_parts = sub_dec.get("parts_expr", "ndim - len(trailing)")
                    sub_env = {"ndim": ndim, "trailing": tuple(sub_trailing_shape)}
                    try:
                        sub_ldc = int(eval(sub_parts, {"__builtins__": {}}, sub_env))
                    except Exception:
                        sub_ldc = ndim - len(sub_trailing_shape)
                    if sub_ldc <= 0:
                        sub_leading_shape = ()
                    elif sub_leading:
                        sub_prod = _resolve_param(case, sub_leading["param"], shape_params)
                        try:
                            sub_leading_shape = _balanced_decompose(int(sub_prod), sub_ldc)
                        except (ValueError, ZeroDivisionError):
                            sub_leading_shape = tuple([0] * sub_ldc)
                    else:
                        sub_leading_shape = ()
                    sub_shape = list(sub_leading_shape) + sub_trailing_shape
                    inputs_cfg[iname] = {"shape": sub_shape, "dtype": dtype_str}
                else:
                    inputs_cfg[iname] = {
                        "shape": list(sub_spec.get("shape", [1])),
                        "dtype": sub_spec.get("dtype", dtype_str)
                    }
            else:
                inputs_cfg[iname] = None

    # 6. Build output tensor shapes
    outputs_cfg = {}
    output_specs = sm["outputs"]

    all_tensor_shapes = {}
    for name, cfg in inputs_cfg.items():
        if cfg is not None:
            all_tensor_shapes[name] = cfg["shape"]

    for oname, ospec in output_specs.items():
        rule = ospec["rule"]
        if rule == "same_as":
            target = ospec["same_as"]
            if target in inputs_cfg and inputs_cfg[target] is not None:
                outputs_cfg[oname] = copy.deepcopy(inputs_cfg[target])
            elif target in outputs_cfg:
                outputs_cfg[oname] = copy.deepcopy(outputs_cfg[target])
            else:
                # Fallback: copy from first available input
                for inp_name, inp_cfg in inputs_cfg.items():
                    if inp_cfg is not None:
                        outputs_cfg[oname] = copy.deepcopy(inp_cfg)
                        break

        elif rule == "derived":
            derived_obj = ospec.get("derived", ospec)
            expr_str = derived_obj.get("expr", None)
            if expr_str:
                shape = _eval_derived_expr(expr_str, all_tensor_shapes)
            else:
                shape = None
            if shape is None:
                fallback_name = next((n for n, c in inputs_cfg.items() if c is not None), None)
                if fallback_name:
                    shape = tuple(inputs_cfg[fallback_name]["shape"])
                else:
                    shape = (1,)
            out_dtype = derived_obj.get("dtype_override", None)
            if out_dtype is None:
                out_dtype = dtype_str
            else:
                out_dtype = DTYPE_MAP.get(out_dtype, out_dtype)
            outputs_cfg[oname] = {"shape": list(shape), "dtype": out_dtype}

        elif rule == "fixed":
            outputs_cfg[oname] = {
                "shape": list(ospec.get("shape", [1])),
                "dtype": ospec.get("dtype", dtype_str)
            }

    # 7. Assemble result
    params = dict(case)
    params.update(resolved_sp)
    params.update(attrs)

    return {
        "params": params,
        "tensors": {
            "inputs": inputs_cfg,
            "outputs": outputs_cfg
        }
    }


# ── validate_config ────────────────────────────────────────────────

def validate_config(cfg, case, sm, model):
    """Validate a mapped config against operator model constraints.
    Returns list of error strings (empty = pass).
    """
    errors = []
    inputs_cfg = cfg["tensors"]["inputs"]
    outputs_cfg = cfg["tensors"]["outputs"]

    # Input dtype validation
    for inp_model in model.get("inputs", []):
        name = inp_model.get("name", "")
        if name not in inputs_cfg or inputs_cfg[name] is None:
            continue
        ts = inputs_cfg[name]
        dtype_vals = inp_model.get("dtype", {}).get("values", [])
        if dtype_vals:
            mapped = DTYPE_MAP.get(ts["dtype"], ts["dtype"])
            if mapped not in dtype_vals:
                # Also check DT_FLOAT naming
                rev = {v: k for k, v in DTYPE_MAP.items()}
                rev_mapped = rev.get(ts["dtype"], ts["dtype"])
                if rev_mapped not in dtype_vals:
                    errors.append(f"Input '{name}' dtype={ts['dtype']} not in allowed {dtype_vals}")

    # Rank validation
    for inp_model in model.get("inputs", []):
        name = inp_model.get("name", "")
        if name not in inputs_cfg or inputs_cfg[name] is None:
            continue
        ts = inputs_cfg[name]
        rank = len(ts["shape"])
        rank_min = inp_model.get("rank", {}).get("min", 1)
        rank_max = inp_model.get("rank", {}).get("max", 999)
        if rank < rank_min or rank > rank_max:
            errors.append(f"Input '{name}' rank={rank} out of range [{rank_min}, {rank_max}]")

    # align_trailing_with validation
    for iname, ispec in sm.get("inputs", {}).items():
        align = ispec.get("align_trailing_with", None)
        if align:
            src = inputs_cfg.get(iname)
            tgt = inputs_cfg.get(align)
            if src is not None and tgt is not None:
                src_shape = src["shape"]
                tgt_shape = tgt["shape"]
                if len(src_shape) > len(tgt_shape):
                    errors.append(f"align_trailing_with: {iname} ndim={len(src_shape)} > {align} ndim={len(tgt_shape)}")
                elif src_shape != tgt_shape[-len(src_shape):]:
                    errors.append(f"align_trailing_with: {iname}.shape={src_shape} != {align}.shape[-{len(src_shape)}:]={tgt_shape[-len(src_shape):]}")

    # Output dtype
    for out_model in model.get("outputs", []):
        name = out_model.get("name", "")
        if name in outputs_cfg and outputs_cfg[name] is not None:
            fixed_dtype = out_model.get("dtype", {}).get("fixed", None)
            if fixed_dtype:
                mapped = DTYPE_MAP.get(outputs_cfg[name]["dtype"], outputs_cfg[name]["dtype"])
                expected = DTYPE_MAP.get(fixed_dtype, fixed_dtype)
                if mapped != expected:
                    errors.append(f"Output '{name}' dtype={mapped} != fixed={expected}")

    return errors


# ── batch mapping ──────────────────────────────────────────────────

def load_mapped_configs(cases_file, model_file, seed=42):
    """Load cases and model, map all cases, validate."""
    with open(cases_file) as f:
        cases = json.load(f)
    with open(model_file) as f:
        data = json.load(f)

    sm = data["shape_mapping"]
    model = {"inputs": data["inputs"], "outputs": data["outputs"]}

    rng = random.Random(seed)
    mapped = []
    val_errors = []

    for i, case in enumerate(cases):
        try:
            cfg = map_case(case, rng, sm, model)
            cfg["id"] = f"case{i:05d}"
            errs = validate_config(cfg, case, sm, model)
            if errs:
                val_errors.append((i, errs))
            mapped.append(cfg)
        except Exception as e:
            val_errors.append((i, [f"Exception: {e}"]))
            mapped.append({
                "id": f"case{i:05d}",
                "params": dict(case),
                "tensors": {"inputs": {}, "outputs": {}}
            })

    return mapped, val_errors


# ── empty tensor supplementation ────────────────────────────────────

def supplement_empty_cases(sm, path_cases):
    """Generate empty tensor variants from path cases.
    Returns list of empty case outputs.
    """
    if not path_cases:
        return []
    empty_cases = []

    template_by_group = {}
    for c in path_cases:
        g = c["params"].get("_group", "unknown")
        if g not in template_by_group:
            template_by_group[g] = c

    # empty_A: all inputs have A=0 → shape [0]
    base_ea = template_by_group.get("empty_A")
    if base_ea:
        x_cfg = base_ea["tensors"]["inputs"].get("x")
        if x_cfg:
            inp_name = "x"
            empty_case = copy.deepcopy(base_ea)
            empty_case["id"] = f"{base_ea['id']}_{inp_name}_empty"
            empty_case["tensors"]["inputs"][inp_name]["shape"] = [0]
            empty_case["params"]["_group"] = "empty_A"
            # Update params to reflect A=0
            empty_case["params"]["A"] = 0
            # Update output shape: (0, ...)
            out_cfg = empty_case["tensors"]["outputs"].get("y")
            if out_cfg:
                out_shape = list(out_cfg["shape"])
                if out_shape:
                    out_shape[0] = 0
                out_cfg["shape"] = out_shape
            empty_cases.append(empty_case)

    # empty_R: trailing dims=0
    base_er = template_by_group.get("empty_R")
    if base_er:
        x_cfg = base_er["tensors"]["inputs"].get("x")
        if x_cfg:
            inp_name = "x"
            empty_case = copy.deepcopy(base_er)
            shape = list(x_cfg["shape"])
            if len(shape) >= 4:
                shape[2] = 0
                shape[3] = 0
            elif len(shape) == 3:
                shape[2] = 0
            elif len(shape) == 2:
                shape[1] = 0
            elif len(shape) == 1:
                shape[0] = 0
            empty_case["tensors"]["inputs"][inp_name]["shape"] = shape
            empty_case["params"]["_group"] = "empty_R"
            empty_case["params"]["R"] = 0
            # Output: trailing dims = 1 always (but original dims are correct)
            out_cfg = empty_case["tensors"]["outputs"].get("y")
            if out_cfg:
                out_shape = list(out_cfg["shape"])
                for d in range(2, len(out_shape)):
                    out_shape[d] = 1
                out_cfg["shape"] = out_shape
            empty_cases.append(empty_case)

    return empty_cases


def set_all_data_range(case, dr):
    """Set _data_range on all input tensors."""
    for spec in case["tensors"]["inputs"].values():
        if spec is None:
            continue
        spec["_data_range"] = dr
    return case


# ── high expansion ─────────────────────────────────────────────────

NON_NORMAL = ["zero", "extreme", "negative", "tiny_pos",
              "all_ones", "near_zero", "with_inf", "with_nan"]


def expand_high(cases):
    """one-hot + 全统一 data_range展开."""
    expanded = []
    for c in cases:
        input_names = [n for n, s in c["tensors"]["inputs"].items() if s is not None]

        nc = copy.deepcopy(c)
        nc["id"] = f"{c['id']}_all_normal"
        set_all_data_range(nc, "normal")
        expanded.append(nc)

        for dr in NON_NORMAL:
            nc = copy.deepcopy(c)
            nc["id"] = f"{c['id']}_all_{dr}"
            set_all_data_range(nc, dr)
            expanded.append(nc)

        for inp in input_names:
            for dr in NON_NORMAL:
                nc = copy.deepcopy(c)
                nc["id"] = f"{c['id']}_{inp}_{dr}"
                for name, spec in nc["tensors"]["inputs"].items():
                    if spec is None:
                        continue
                    spec["_data_range"] = dr if name == inp else "normal"
                expanded.append(nc)

    return expanded


# ── compact JSON output ────────────────────────────────────────────

_COMPACT_KEYS = ("shape", "dtype", "id", "_group", "_data_range")


def _compact_json(text):
    """Compact specific fields in indented JSON to single lines."""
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


# ── network mapping (Step 5b) ─────────────────────────────────────

def map_network_configs(low_configs_path, model_file):
    """Map S2P1_low_configs.json network configs into tensor configurations.

    Network configs have direct shape params (n, c, h, w, d0, d1, d2).
    We construct the tensor shape directly from these values.
    """
    with open(low_configs_path) as f:
        configs = json.load(f)
    with open(model_file) as f:
        data = json.load(f)

    sm = data.get("shape_mapping", {})
    shape_params = sm.get("shape_params", {})

    cases = []
    for i, entry in enumerate(configs):
        cfg = entry["config"]
        dtype_str = cfg.get("dtype", "float16")
        n = int(cfg.get("n", 1))
        c = int(cfg.get("c", 256))
        h = int(cfg.get("h", 7))
        w = int(cfg.get("w", 7))
        p = float(cfg.get("p", 2.0))
        d0 = cfg.get("d0", None)
        d1 = cfg.get("d1", None)
        d2 = cfg.get("d2", None)

        if d0 is not None and d1 is not None and d2 is not None:
            shape = [n, c, int(d0), int(d1), int(d2)]
        else:
            shape = [n, c, h, w]

        A_val = n * c
        R_val = int(math.prod(shape[2:]))

        case = {
            "id": f"network{i:05d}",
            "params": {
                "dtype": dtype_str,
                "A": A_val,
                "R": R_val,
                "p": p,
                "_group": "network",
            },
            "tensors": {
                "inputs": {
                    "x": {"shape": shape, "dtype": dtype_str}
                },
                "outputs": {
                    "y": {"shape": shape[:2] + [1] * len(shape[2:]), "dtype": dtype_str}
                }
            }
        }
        cases.append(case)

    return cases


# ── main (merge and expand) ────────────────────────────────────────

def main():
    """Main entry point for the mapper."""
    base_dir = "/workspace/reduce0613/lppool0615/tests/whitebox"

    cases_file = f"{base_dir}/S2P2_cases.json"
    model_file = f"{base_dir}/S2P1_operator_model.json"

    # ── 5a: Map path cases ───────────────────────────────────────
    print("=== 5a: Mapping path cases (S2P2_cases.json → S5_mapped_cases_path.json) ===")
    mapped, val_errors = load_mapped_configs(cases_file, model_file, seed=42)

    with open(f"{base_dir}/S5_mapped_cases_path.json", "w") as f:
        json.dump({"cases": mapped}, f, indent=2, ensure_ascii=False)
    print(f"  Mapped {len(mapped)} path cases")
    if val_errors:
        print(f"  Validation errors: {len(val_errors)} cases")
        for idx, errs in val_errors[:5]:
            print(f"    case[{idx}]: {'; '.join(errs[:2])}")
        if len(val_errors) > 5:
            print(f"    ... and {len(val_errors) - 5} more")
    else:
        print(f"  All cases passed validation")

    # ── 5b: Map network configs ──────────────────────────────────
    print("\n=== 5b: Mapping network configs (S2P1_low_configs.json → S5_mapped_cases_network.json) ===")
    net_cases = map_network_configs(f"{base_dir}/S2P1_low_configs.json", model_file)
    with open(f"{base_dir}/S5_mapped_cases_network.json", "w") as f:
        json.dump({"cases": net_cases}, f, indent=2, ensure_ascii=False)
    print(f"  Mapped {len(net_cases)} network cases")

    # ── 5c: Reload + filter + empty + merge ──────────────────────
    print("\n=== 5c: Merging → S5_mapped_cases_low.json ===")
    with open(f"{base_dir}/S5_mapped_cases_path.json") as f:
        path_cases = json.load(f)["cases"]

    # Filter: drop cases with any input tensor > 100M elements
    filtered = []
    for c in path_cases:
        over = False
        for v in c["tensors"]["inputs"].values():
            if v is not None and math.prod(v["shape"]) > 100_000_000:
                over = True
                break
        if not over:
            filtered.append(c)
    print(f"  Filtered {len(path_cases) - len(filtered)} over-sized cases")

    # Empty tensor supplement
    with open(model_file) as f:
        sm = json.load(f)["shape_mapping"]
    empty_cases = supplement_empty_cases(sm, filtered)
    print(f"  Generated {len(empty_cases)} empty tensor cases")

    # Merge path + network + empty → low (all normal)
    combined = filtered + net_cases + empty_cases
    low = [set_all_data_range(copy.deepcopy(c), "normal") for c in combined]

    raw = json.dumps({"cases": low}, indent=2, ensure_ascii=False)
    compact = _compact_json(raw)
    with open(f"{base_dir}/S5_mapped_cases_low.json", "w") as f:
        f.write(compact)
    print(f"  Wrote {len(low)} cases to S5_mapped_cases_low.json")

    # ── 5d: High expansion ────────────────────────────────────────
    print("\n=== 5d: Expanding → S5_mapped_cases_high.json ===")
    high_path = expand_high(filtered)
    high_net = expand_high(net_cases)
    # Empty tensor cases stay at normal only (no data_range expansion beyond normal)
    empty_normal = [set_all_data_range(copy.deepcopy(c), "normal") for c in empty_cases]
    high_combined = high_path + empty_normal + high_net
    with open(f"{base_dir}/S5_mapped_cases_high.json", "w") as f:
        json.dump({"cases": high_combined}, f, ensure_ascii=False)
    print(f"  Wrote {len(high_combined)} cases to S5_mapped_cases_high.json")

    print("\n=== Step 5 complete ===")


if __name__ == "__main__":
    main()
