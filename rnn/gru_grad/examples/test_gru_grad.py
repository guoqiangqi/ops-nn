"""
    _   _ _        _              _
  _| |_(_) | __  _| |_ ___   ___ | | ___   ___
 |_  __| | |/ / |_  __/ _ \ / _ \| |/ __/ ____
   | |_| |   <    | || (_) | (_) | |\__ \_  /
    \__|_|_|\_\    \__\___/ \___/|_||___/___/

GRU Backward (GruGrad) precision test — mirrors the forward Gru test.

Strategy
--------
1. Generate forward inputs (x, w_ih, w_hh, init_h) + grads (dy, dh).
2. Run a PyTorch reference GRU forward (no bias, matching the kernel formula in
   gen_test_data.py) under autograd to obtain BOTH:
     - the gate intermediates the op needs as inputs (r, z, n, h_n, output_h)
     - the golden gradients (dx, dh_prev, dw_ih, dw_hh, db_ih, db_hh)
3. Run the `GruGrad` op on NPU via tiktools.
4. Compare the six gradient outputs against the golden.

Kernel formula (gate order r, z, n; weights in kernel layout [I,3H]/[H,3H]):
    gi = x[t]   @ w_ih        # [B, 3H]
    gh = h_prev @ w_hh        # [B, 3H],  h_prev = init_h if t==0 else output_h[t-1]
    ir, iz, in_ = gi.chunk(3, -1)
    hr, hz, hn  = gh.chunk(3, -1)
    r = sigmoid(ir + hr)
    z = sigmoid(iz + hz)
    n = tanh(in_ + r * hn)     # h_n == hn (hidden-side new-gate pre-activation)
    h = (1 - z) * n + z * h_prev

Op I/O (from gru_grad_def.cpp / CheckParamsShape):
    inputs  (12): x, w_input, w_hidden, init_h, output_h,
                  reset_gate(r), update_gate(z), new_gate(n), h_n, dy, dh, batch_sizes(opt)
    outputs (6) : dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden
    attr        : direction = "UNIDIRECTIONAL"

NOTE: the op only supports fixed-length 3D x = [T, B, I]. batch_sizes is passed as
      [B]*T (all steps valid) so all 12 inputs are present (matches the forward test);
      it must share the base dtype because CheckParamsDtype validates it.
NOTE: db_input/db_hidden are declared [I,3H]/[H,3H] but the kernel only writes the
      first 3H floats (the true bias grad); we compare that slice.
"""

from tools.precision_compare import data_compare
import torch
import numpy as np
from tools.init import tiktools

tiktools.yes_list = ["OP Type", "Task Duration(us)", "Block Dim", "aiv_time(us)"]

GATES = 3
DEVICE_ID = 2  # NPU device id (forward test uses 2; cpp example uses 3)


def get_dtype_str(dtype):
    return "float32" if dtype == np.float32 else "float16"


def api_gru_grad(time, batch, input_size, hidden_size,
                 x, w_ih, w_hh, init_h, output_h, r, z, n, h_n, dy, dh, batch_sizes, dtype):
    """Run the GruGrad op on NPU. Returns a list of 6 output numpy arrays:
    [dx, dh_prev, dw_input, dw_hidden, db_input, db_hidden]."""
    dt = get_dtype_str(dtype)
    bs_dt = dt  # batch_sizes must share the base dtype (CheckParamsDtype enforces it)
    three_h = GATES * hidden_size

    inputs_info = [
        {"shape": [time, batch, input_size], "dtype": dt, "format": "ND"},   # 0  x
        {"shape": [input_size, three_h],     "dtype": dt, "format": "ND"},   # 1  w_input
        {"shape": [hidden_size, three_h],    "dtype": dt, "format": "ND"},   # 2  w_hidden
        {"shape": [1, batch, hidden_size],    "dtype": dt, "format": "ND"},   # 3  init_h
        {"shape": [time, batch, hidden_size], "dtype": dt, "format": "ND"},   # 4  output_h
        {"shape": [time, batch, hidden_size], "dtype": dt, "format": "ND"},   # 5  reset_gate (r)
        {"shape": [time, batch, hidden_size], "dtype": dt, "format": "ND"},   # 6  update_gate (z)
        {"shape": [time, batch, hidden_size], "dtype": dt, "format": "ND"},   # 7  new_gate (n)
        {"shape": [time, batch, hidden_size], "dtype": dt, "format": "ND"},   # 8  h_n
        {"shape": [time, batch, hidden_size], "dtype": dt, "format": "ND"},   # 9  dy
        {"shape": [1, batch, hidden_size],    "dtype": dt, "format": "ND"},   # 10 dh
        {"shape": [time],                     "dtype": bs_dt, "format": "ND"},  # 11 batch_sizes
    ]
    input_list = [x, w_ih, w_hh, init_h, output_h, r, z, n, h_n, dy, dh, batch_sizes]

    outputs_info = [
        {"shape": [time, batch, input_size], "dtype": dt, "format": "ND"},   # 0 dx
        {"shape": [1, batch, hidden_size],    "dtype": dt, "format": "ND"},   # 1 dh_prev
        {"shape": [input_size, three_h],     "dtype": dt, "format": "ND"},   # 2 dw_input
        {"shape": [hidden_size, three_h],    "dtype": dt, "format": "ND"},   # 3 dw_hidden
        {"shape": [input_size, three_h],     "dtype": dt, "format": "ND"},   # 4 db_input  (first 3H meaningful)
        {"shape": [hidden_size, three_h],    "dtype": dt, "format": "ND"},   # 5 db_hidden (first 3H meaningful)
    ]

    attr_dict = {"direction": "UNIDIRECTIONAL"}
    return tiktools.run("GruGrad", inputs_info, input_list, outputs_info, attr_dict,
                        device_id=DEVICE_ID)


def golden_grad(time, batch, input_size, hidden_size,
                x_np, w_ih_np, w_hh_np, h0_np, dy_np, dh_np):
    """PyTorch autograd reference. No bias (matches gen_test_data.py / kernel).

    Returns:
        gates  — dict of forward intermediates (r, z, n, h_n, output_h) needed as
                 GruGrad inputs (numpy float32, shape [T,B,H] / output_h [T,B,H]).
        grads  — dict of golden gradients (dx [T,B,I], dh_prev [B,H],
                 dw_ih [I,3H], dw_hh [H,3H], db_ih [3H], db_hh [3H]).
    """
    x = torch.from_numpy(x_np).float().requires_grad_(True)
    w_ih = torch.from_numpy(w_ih_np).float().requires_grad_(True)
    w_hh = torch.from_numpy(w_hh_np).float().requires_grad_(True)
    h0 = torch.from_numpy(h0_np).float().requires_grad_(True)
    dy = torch.from_numpy(dy_np).float()   # [T,B,H]
    dh = torch.from_numpy(dh_np).float()   # [B,H]

    h_prev = h0
    rs, zs, ns, hns, hs, gis, ghs = [], [], [], [], [], [], []
    for t in range(time):
        gi = x[t] @ w_ih                      # [B, 3H]
        gh = h_prev @ w_hh                    # [B, 3H]
        gi.retain_grad()
        gh.retain_grad()
        ir, iz, in_ = gi.chunk(GATES, -1)
        hr, hz, hn = gh.chunk(GATES, -1)
        r = torch.sigmoid(ir + hr)
        z = torch.sigmoid(iz + hz)
        n = torch.tanh(in_ + r * hn)
        h = (1.0 - z) * n + z * h_prev
        rs.append(r); zs.append(z); ns.append(n); hns.append(hn)
        hs.append(h); gis.append(gi); ghs.append(gh)
        h_prev = h

    output_h = torch.stack(hs, 0)            # [T,B,H]
    h_last = hs[-1]                          # [B,H]  (final hidden state)

    # dy is grad w.r.t. every hidden state; dh is grad w.r.t. the final hidden
    # state. They share hs[-1], so autograd accumulates dy[-1] + dh there.
    torch.autograd.backward([output_h, h_last], [dy, dh])

    gates = {
        "r": torch.stack(rs, 0).detach().numpy(),
        "z": torch.stack(zs, 0).detach().numpy(),
        "n": torch.stack(ns, 0).detach().numpy(),
        "h_n": torch.stack(hns, 0).detach().numpy(),
        "output_h": output_h.detach().numpy(),
    }
    grads = {
        "dx": x.grad.detach().numpy(),                                   # [T,B,I]
        "dh_prev": h0.grad.detach().numpy(),                             # [B,H]
        "dw_ih": w_ih.grad.detach().numpy(),                             # [I,3H]
        "dw_hh": w_hh.grad.detach().numpy(),                             # [H,3H]
        "db_ih": torch.cat([g.grad for g in gis], 0).sum(0).numpy(),     # [3H]
        "db_hh": torch.cat([g.grad for g in ghs], 0).sum(0).numpy(),     # [3H]
    }
    return gates, grads


def run_single_test(case_name, time, batch, input_size, hidden_size, dtype):
    is_fp16 = (dtype == np.float16)
    rtol = 0.001 if not is_fp16 else 0.01
    atol = 0.001 if not is_fp16 else 0.01
    dtype_str = get_dtype_str(dtype)
    three_h = GATES * hidden_size

    # ---- generate inputs (fp32 master) ----
    x_np = np.random.uniform(0, 1, [time, batch, input_size]).astype(np.float32)
    w_ih_np = np.random.uniform(0, 1, [input_size, three_h]).astype(np.float32)
    w_hh_np = np.random.uniform(0, 1, [hidden_size, three_h]).astype(np.float32)
    h0_np = np.random.uniform(0, 1, [batch, hidden_size]).astype(np.float32)
    dy_np = np.random.uniform(0, 1, [time, batch, hidden_size]).astype(np.float32)
    dh_np = np.zeros([batch, hidden_size], dtype=np.float32)  # matches gen_test_data.py

    # ---- golden (also yields the forward gates the op needs) ----
    gates, golden = golden_grad(time, batch, input_size, hidden_size,
                                x_np, w_ih_np, w_hh_np, h0_np, dy_np, dh_np)

    # ---- build op inputs (cast to target dtype; init_h/dh must be 3D) ----
    cast = lambda a: a.astype(dtype)
    x_op = cast(x_np)
    w_ih_op = cast(w_ih_np)
    w_hh_op = cast(w_hh_np)
    init_h_op = cast(h0_np)[None, :, :]                  # [1,B,H]
    output_h_op = cast(gates["output_h"])
    r_op = cast(gates["r"])
    z_op = cast(gates["z"])
    n_op = cast(gates["n"])
    h_n_op = cast(gates["h_n"])
    dy_op = cast(dy_np)
    dh_op = cast(dh_np)[None, :, :]                      # [1,B,H]
    batch_sizes_op = np.array([batch] * time, dtype=dtype)

    npu_res = api_gru_grad(time, batch, input_size, hidden_size,
                           x_op, w_ih_op, w_hh_op, init_h_op, output_h_op,
                           r_op, z_op, n_op, h_n_op, dy_op, dh_op, batch_sizes_op, dtype)

    if is_fp16:
        npu_res = [r.astype(np.float32) if r is not None else None for r in npu_res]

    print(f"\n===== [{case_name}] [{dtype_str}] T={time} B={batch} "
          f"I={input_size} H={hidden_size} =====")

    all_pass = [True]

    def check(name, npu, cpu):
        if npu is None:
            print(f"  {name}: FAIL - NPU output is None")
            all_pass[0] = False
            return
        try:
            data_compare(npu, cpu, rtol, atol)
            print(f"  {name}: PASS")
        except Exception as e:
            print(f"  {name}: FAIL - {e}")
            all_pass[0] = False

    check("dx",        npu_res[0], golden["dx"])
    check("dh_prev",   npu_res[1].reshape(batch, hidden_size), golden["dh_prev"])
    check("dw_input",  npu_res[2], golden["dw_ih"])
    check("dw_hidden", npu_res[3], golden["dw_hh"])
    # db outputs are declared [I,3H]/[H,3H] but only the first 3H floats are written.
    check("db_input",  npu_res[4].reshape(-1)[:three_h], golden["db_ih"])
    check("db_hidden", npu_res[5].reshape(-1)[:three_h], golden["db_hh"])

    print(f"  >>> [{case_name}] {'PASSED' if all_pass[0] else 'FAILED'} <<<")
    return all_pass[0]


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    # The op only supports fixed-length 3D x = [T, B, I].
    test_cases = [
        # --- matches the cpp example / gen_test_data.py reference (T,B,I,H = 3,2,4,5) ---
        {"name": "ref 3x2x4x5 FP32",        "time": 3, "batch": 2, "input_size": 4,  "hidden_size": 5,  "dtype": np.float32},
        {"name": "ref 3x2x4x5 FP16",        "time": 3, "batch": 2, "input_size": 4,  "hidden_size": 5,  "dtype": np.float16},

        # --- small ---
        {"name": "small 4x2x16x16 FP32",    "time": 4, "batch": 2, "input_size": 16, "hidden_size": 16, "dtype": np.float32},
        {"name": "small 4x2x16x16 FP16",    "time": 4, "batch": 2, "input_size": 16, "hidden_size": 16, "dtype": np.float16},

        # --- medium ---
        {"name": "medium 8x4x32x32 FP32",   "time": 8, "batch": 4, "input_size": 32, "hidden_size": 32, "dtype": np.float32},
        {"name": "medium 8x4x32x32 FP16",   "time": 8, "batch": 4, "input_size": 32, "hidden_size": 32, "dtype": np.float16},

        # --- hidden 64 / input 64 ---
        {"name": "4x2x64x64 FP32",          "time": 4, "batch": 2, "input_size": 64, "hidden_size": 64, "dtype": np.float32},
        {"name": "4x2x64x64 FP16",          "time": 4, "batch": 2, "input_size": 64, "hidden_size": 64, "dtype": np.float16},

        # --- asymmetric input/hidden ---
        {"name": "4x2x48x16 FP32",          "time": 4, "batch": 2, "input_size": 48, "hidden_size": 16, "dtype": np.float32},
        {"name": "6x3x64x32 FP16",          "time": 6, "batch": 3, "input_size": 64, "hidden_size": 32, "dtype": np.float16},

        # --- odd shapes ---
        {"name": "5x6x17x13 FP32",          "time": 5, "batch": 6, "input_size": 17, "hidden_size": 13, "dtype": np.float32},
        {"name": "5x6x17x13 FP16",          "time": 5, "batch": 6, "input_size": 17, "hidden_size": 13, "dtype": np.float16},

        # --- edge: T=1 / B=1 ---
        {"name": "1x1x16x16 FP32",          "time": 1, "batch": 1, "input_size": 16, "hidden_size": 16, "dtype": np.float32},
        {"name": "1x1x16x16 FP16",          "time": 1, "batch": 1, "input_size": 16, "hidden_size": 16, "dtype": np.float16},

        # --- larger batch / longer seq ---
        {"name": "12x8x32x32 FP32",         "time": 12, "batch": 8, "input_size": 32, "hidden_size": 32, "dtype": np.float32},
        {"name": "12x8x32x32 FP16",         "time": 12, "batch": 8, "input_size": 32, "hidden_size": 32, "dtype": np.float16},

        # --- hidden=5, batch=20 (mirrors a forward stress case) ---
        {"name": "19x20x20x5 FP32",         "time": 19, "batch": 20, "input_size": 20, "hidden_size": 5, "dtype": np.float32},
    ]

    total = len(test_cases)
    passed = 0
    failed_cases = []

    for i, tc in enumerate(test_cases):
        print(f"\n{'='*60}")
        print(f"Test [{i+1}/{total}]: {tc['name']}")
        print(f"{'='*60}")
        try:
            ok = run_single_test(
                case_name=tc["name"],
                time=tc["time"],
                batch=tc["batch"],
                input_size=tc["input_size"],
                hidden_size=tc["hidden_size"],
                dtype=tc["dtype"],
            )
            if ok:
                passed += 1
            else:
                failed_cases.append(tc["name"])
        except Exception as e:
            print(f"  >>> [{tc['name']}] ERROR: {e} <<<")
            failed_cases.append(tc["name"])

    print(f"\n{'='*60}")
    print(f"SUMMARY: {passed}/{total} passed")
    if failed_cases:
        print("Failed cases:")
        for name in failed_cases:
            print(f"  - {name}")
    else:
        print("ALL TESTS PASSED!")
    print(f"{'='*60}")
