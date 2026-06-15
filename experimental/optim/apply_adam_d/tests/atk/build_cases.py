#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd. CANN Open Software License Agreement Version 2.0.
"""
Generate atk_ApplyAdamD.json — the ATK case set for the experimental ApplyAdamD operator.

Coverage (maps to docs/spec.yaml):
  * dtype_policy.supported_combinations : fp32 / fp16 / bf16  (× use_nesterov {0,1})
  * boundary_conditions                 : rank-2 [2,3], rank-1 [1], rank-0 [], empty [0], rank-4 [2,3,4,5]
  * extreme_inputs                      : grad all-zero, epsilon=1e-12, beta1_power=1e-6
  * numerical_tolerance.per_dtype       : single_bm errors set to spec rtol (2^-13/2^-10/2^-7)
  * use_nesterov branch                 : both var-update branches (denominator uses updated v_new)

The 6 Adam scalar params are passed as fixed valid constants (range mean=[c,c], std=[0,0]) so the
fused math is well-defined; var/m/grad are random; v (2nd moment) is drawn from a strictly-positive
range (mean>=0.5, tiny std) so v_new = beta2*v + (1-beta2)*grad^2 >= 0 and sqrt(v_new) is real
WITHOUT any executor-side input mutation (both backends must consume byte-identical generated data).
NaN-propagation (spec extreme) is intentionally NOT auto-generated here (NaN element-wise compare is
out of scope for the single-benchmark standard); it is covered by the operator's existing
whitebox/st real-machine tests.
"""
import json
import os

# spec.yaml numerical_tolerance.per_dtype (max_relative): fp32 2^-13, fp16 2^-10, bf16 2^-7
STD = {
    "acc": {
        "single_bm": {
            "type": "high_performance",
            "fp32_error": 1.220703125e-04,
            "fp16_error": 9.765625e-04,
            "bf16_error": 7.8125e-03,
        }
    },
    "perf": "not_key",
}


def tensor_in(name, dtype, shape, mean, std):
    return {"name": name, "type": "tensor", "dtype": dtype, "shape": list(shape),
            "range_values": {"name": "nd", "mean": list(mean), "std": list(std)}, "required": True}


def const_in(name, dtype, c):
    return {"name": name, "type": "tensor", "dtype": dtype, "shape": [1],
            "range_values": {"name": "nd", "mean": [c, c], "std": [0, 0]}, "required": True}


def attr_bool(name, val):
    return {"name": name, "type": "attr", "dtype": "bool", "range_values": bool(val), "required": True}


def case(cid, dtype, nes, shape, *, grad_mean=(-0.5, 0.5), grad_std=(0.05, 0.3),
         b1p=0.9, eps=1e-7, v_mean=(0.5, 1.0), v_std=(0.01, 0.05), note=""):
    inputs = [
        tensor_in("var", dtype, shape, (-1, 1), (0.1, 0.5)),
        tensor_in("m", dtype, shape, (-0.5, 0.5), (0.05, 0.2)),
        tensor_in("v", dtype, shape, v_mean, v_std),
        const_in("beta1_power", dtype, b1p),
        const_in("beta2_power", dtype, 0.999),
        const_in("lr", dtype, 0.001),
        const_in("beta1", dtype, 0.9),
        const_in("beta2", dtype, 0.999),
        const_in("epsilon", dtype, eps),
        tensor_in("grad", dtype, shape, grad_mean, grad_std),
        attr_bool("use_nesterov", nes),
    ]
    c = {"id": cid, "name": "ApplyAdamD", "kernel_name": "ApplyAdamD",
         "api_type": "cpu_apply_adam_d", "kernel_api_type": "kernel_apply_adam_d",
         "standard": STD, "inputs": inputs}
    if note:
        c["version"] = note
    return c


def build():
    cases = []
    cid = 0

    def add(**kw):
        nonlocal cid
        cases.append(case(cid, **kw))
        cid += 1

    # --- core dtype x nesterov (shape [4,16]) ---
    for dt in ("fp32", "fp16", "bf16"):
        for nes in (0, 1):
            add(dtype=dt, nes=nes, shape=[4, 16], note="core_%s_nes%d" % (dt, nes))

    # --- boundary shapes ---
    add(dtype="fp32", nes=0, shape=[1], note="rank1_single")
    add(dtype="fp32", nes=1, shape=[2, 3], note="rank2_standard")
    add(dtype="fp32", nes=0, shape=[2, 3, 4, 5], note="rank4_highrank")
    add(dtype="fp32", nes=0, shape=[1024], note="1d_large_multicore")
    add(dtype="fp16", nes=1, shape=[2048], note="fp16_large")
    add(dtype="bf16", nes=0, shape=[2048], note="bf16_large")
    add(dtype="fp32", nes=0, shape=[], note="rank0_scalar")
    add(dtype="fp32", nes=0, shape=[0], note="empty_tensor")

    # --- extreme inputs ---
    add(dtype="fp32", nes=0, shape=[64], grad_mean=(0, 0), grad_std=(0, 0), note="grad_all_zero")
    add(dtype="fp32", nes=0, shape=[64], eps=1e-12, note="epsilon_tiny")
    add(dtype="fp32", nes=0, shape=[64], b1p=1e-6, note="beta1_power_near0")
    add(dtype="fp16", nes=0, shape=[64], grad_mean=(0, 0), grad_std=(0, 0), note="fp16_grad_all_zero")

    return cases


if __name__ == "__main__":
    cases = build()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "atk_ApplyAdamD.json")
    with open(out, "w") as fh:
        json.dump(cases, fh, indent=2)
    print("wrote %d cases -> %s" % (len(cases), out))
