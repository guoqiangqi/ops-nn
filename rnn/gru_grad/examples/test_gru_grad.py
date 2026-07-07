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
2. Run a PyTorch reference GRU forward + backward by hand (no autograd), ported
   from /data/fr/gru.py, to obtain BOTH:
     - the gate intermediates the op needs as inputs (r, z, n, h_n, output_h)
     - the golden gradients (dx, dh_prev, dw_ih, dw_hh, db_ih, db_hh)
   The manual form keeps every intermediate (dgi/dgh/grad_h per step) explicit so
   they can be cross-checked against kernel DumpTensor outputs.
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
import sys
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
    """Manual GRU backward reference — ported from /data/fr/gru.py (no autograd;
    explicit per-step formulas) so intermediates are visible for debugging.

    No bias; gate order r, z, n; weights in kernel layout [I,3H]/[H,3H].
      dy = [T,B,H]  grad w.r.t. each hidden state
      dh = [B,H]    grad w.r.t. the final hidden state

    Returns:
        gates : r, z, n, h_n, output_h as [T,B,H] numpy in NATURAL time order
                (t0..t_{T-1}) — these are the op's gate inputs.
        grads : dx      [TB, I]   in KERNEL time order [t2,t1,t0] (matches gru.py
                            and the kernel's reversed dxGm layout — see NOTE)
                dh_prev [B, H]
                dw_ih   [3H, I]   (= (x^T @ dgi)^T; compare vs kernel [I,3H] transposed)
                dw_hh   [3H, H]   (= (hp^T @ dgh)^T; compare vs kernel [H,3H] transposed)
                db_ih   [3H]
                db_hh   [3H]
                dgi_all [TB, 3H], dgh_all [TB, 3H]  (debug, order [t2,t1,t0])

    NOTE on dx ordering: gru.py iterates the backward loop t = T-1..0 and appends,
    so dgi_all/dx come out in [t2,t1,t0] order. The kernel stores dGiGm/dxGm the
    same reversed way (slot 0 == last step), so npu dx [T,B,I] reshaped to [TB,I]
    lines up with golden dx directly — no time flip needed.
    """
    x = torch.from_numpy(x_np).float()        # [T,B,I]
    w_ih = torch.from_numpy(w_ih_np).float()  # [I,3H]
    w_hh = torch.from_numpy(w_hh_np).float()  # [H,3H]
    h0 = torch.from_numpy(h0_np).float()      # [B,H]
    dy = torch.from_numpy(dy_np).float()      # [T,B,H]
    dh = torch.from_numpy(dh_np).float()      # [B,H]

    # ---- forward (also yields the gate intermediates) ----
    h_cur = h0
    rs, zs, ns, hns, hs = [], [], [], [], []
    for t in range(time):
        gi = x[t] @ w_ih; gh = h_cur @ w_hh
        ir, iz, in_ = gi.chunk(GATES, 1); hr, hz, hn = gh.chunk(GATES, 1)
        r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz); n = torch.tanh(in_ + r * hn)
        h_next = (1 - z) * n + z * h_cur
        rs.append(r); zs.append(z); ns.append(n); hns.append(hn); hs.append(h_next); h_cur = h_next

    gates = {
        "r": torch.stack(rs, 0).numpy(),
        "z": torch.stack(zs, 0).numpy(),
        "n": torch.stack(ns, 0).numpy(),
        "h_n": torch.stack(hns, 0).numpy(),
        "output_h": torch.stack(hs, 0).numpy(),
    }

    # ---- backward (verbatim from gru.py) ----
    grad_h = dh
    dgi_list, dgh_list, x_list, hp_list = [], [], [], []
    for t in reversed(range(time)):
        hp = h0 if t == 0 else hs[t - 1]
        ght = dy[t] + grad_h
        dn = ght * (1 - zs[t])
        dz_raw = ght * (hp - ns[t])
        dhph = ght * zs[t]
        di_n = dn * (1 - ns[t] ** 2)
        drh = di_n * rs[t]
        dr = (di_n * hns[t]) * rs[t] * (1 - rs[t])
        dz = dz_raw * zs[t] * (1 - zs[t])
        dgi = torch.cat([dr, dz, di_n], 1)
        dgh = torch.cat([dr, dz, drh], 1)
        grad_h = dgh @ w_hh.T + dhph
        dgi_list.append(dgi); dgh_list.append(dgh); x_list.append(x[t]); hp_list.append(hp)

    # Kernel order: [t2,t1,t0] — no reverse (kernel and Python both iterate this way).
    dgi_all = torch.cat(dgi_list, 0)   # [TB, 3H]
    dgh_all = torch.cat(dgh_list, 0)   # [TB, 3H]
    x_all = torch.cat(x_list, 0)       # [TB, I]
    hp_all = torch.cat(hp_list, 0)     # [TB, H]

    dx = dgi_all @ w_ih.T              # [TB, I]
    dh_prev = grad_h                   # [B, H]
    dw_ih = dgi_all.T @ x_all          # [3H, I]
    dw_hh = dgh_all.T @ hp_all         # [3H, H]
    db_ih = dgi_all.sum(dim=0)         # [3H]
    db_hh = dgh_all.sum(dim=0)         # [3H]

    grads = {
        "dx": dx.numpy(),
        "dh_prev": dh_prev.numpy(),
        "dw_ih": dw_ih.numpy(),
        "dw_hh": dw_hh.numpy(),
        "db_ih": db_ih.numpy(),
        "db_hh": db_hh.numpy(),
        "dgi_all": dgi_all.numpy(),    # debug
        "dgh_all": dgh_all.numpy(),    # debug
    }
    return gates, grads


def print_golden_vector(time, batch, input_size, hidden_size, n=16):
    """打印 ProcessVector 阶段的 golden 输出, 供单独核对 ProcessVector 精度.

    kernel 侧 ProcessVector 的直接 GM 输出是 dGiGm / dGhGm(workspace), Process()
    已用 DumpTensor 把它们 dump 出来:
        desc 910 = dGiGm  [TB, 3H], 行序 [t2,t1,t0], 每行 [d_reset | d_update | d_i_new]
        desc 912 = dGhGm  [TB, 3H], 行序 [t2,t1,t0], 每行 [d_reset | d_update | drh]
    golden 的 dgi_all / dgh_all 与之完全同布局(gru.py 也是 [t2,t1,t0] + 同 gate 序),
    可逐元素比对. 用法: python3 test_gru_grad.py vec T B I H
    """
    np.random.seed(42)
    torch.manual_seed(42)
    three_h = GATES * hidden_size
    x_np = np.random.uniform(0, 1, [time, batch, input_size]).astype(np.float32)
    w_ih_np = np.random.uniform(0, 1, [input_size, three_h]).astype(np.float32)
    w_hh_np = np.random.uniform(0, 1, [hidden_size, three_h]).astype(np.float32)
    h0_np = np.random.uniform(0, 1, [batch, hidden_size]).astype(np.float32)
    dy_np = np.random.uniform(0, 1, [time, batch, hidden_size]).astype(np.float32)
    dh_np = np.zeros([batch, hidden_size], dtype=np.float32)
    _, golden = golden_grad(time, batch, input_size, hidden_size,
                            x_np, w_ih_np, w_hh_np, h0_np, dy_np, dh_np)

    def show(name, arr):
        flat = arr.reshape(-1)
        print(f"{name} shape={arr.shape} (flat len={flat.size})")
        print(f"  first {n}: {flat[:n]}")
        print(f"  last  {n}: {flat[-n:]}")

    print(f"===== golden ProcessVector outputs  T={time} B={batch} "
          f"I={input_size} H={hidden_size} (seed=42) =====")
    show("dgi_all (== dGiGm, desc 910)", golden["dgi_all"])
    show("dgh_all (== dGhGm, desc 912)", golden["dgh_all"])
    show("dh_prev (final, == AccumulateDhPrev 结果)", golden["dh_prev"])


def run_single_test(case_name, time, batch, input_size, hidden_size, dtype):
    is_fp16 = (dtype == np.float16)
    rtol = 0.001 if not is_fp16 else 0.01
    atol = 0.001 if not is_fp16 else 0.01
    dtype_str = get_dtype_str(dtype)
    three_h = GATES * hidden_size
    # ---- generate inputs (fp32 master) ----
    # 零均值 + 按 1/sqrt(fan_in) 缩放, 使前激活保持 O(1), 避免 tanh/sigmoid 饱和
    # (否则大 H 时 gh=h@w_hh 方差 ~H, n 饱和到 ±1, 反向梯度全 0, 测不出精度).
    x_np = np.random.uniform(-1, 1, [time, batch, input_size]).astype(np.float32)
    h0_np = np.random.uniform(-1, 1, [batch, hidden_size]).astype(np.float32)
    dy_np = np.random.uniform(-1, 1, [time, batch, hidden_size]).astype(np.float32)
    w_ih_np = (np.random.uniform(-1, 1, [input_size, three_h]) / np.sqrt(input_size)).astype(np.float32)
    w_hh_np = (np.random.uniform(-1, 1, [hidden_size, three_h]) / np.sqrt(hidden_size)).astype(np.float32)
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

    tb = time * batch
    # Align kernel outputs to the gru.py golden layouts:
    #  - dx: kernel dxGm is stored reversed ([t2,t1,t0]); reshape [T,B,I]->[TB,I]
    #    lines up with golden dx (same order) directly.
    #  - dw_ih/dw_hh: gru.py gives [3H,I]/[3H,H] = (correct)^T, so transpose to the
    #    kernel's [I,3H]/[H,3H] output layout. (This is the matmul-transpose area
    #    under active debug.)
    #  - db_*: declared [I,3H]/[H,3H] but only the first 3H floats are written.
    check("dx",        npu_res[0].reshape(tb, input_size), golden["dx"])
    check("dh_prev",   npu_res[1].reshape(batch, hidden_size), golden["dh_prev"])
    check("dw_input",  npu_res[2], np.ascontiguousarray(golden["dw_ih"].T))
    check("dw_hidden", npu_res[3], np.ascontiguousarray(golden["dw_hh"].T))
    check("db_input",  npu_res[4].reshape(-1)[:three_h], golden["db_ih"])
    check("db_hidden", npu_res[5].reshape(-1)[:three_h], golden["db_hh"])

    print(f"  >>> [{case_name}] {'PASSED' if all_pass[0] else 'FAILED'} <<<")
    return all_pass[0]


if __name__ == "__main__":
    np.random.seed(42)
    torch.manual_seed(42)

    # 单独核对 ProcessVector 精度: python3 test_gru_grad.py vec T B I H
    # 打印 golden dgi_all/dgh_all(与 kernel DumpTensor desc 910/912 同布局), 供比对.
    if len(sys.argv) >= 2 and sys.argv[1] == "vec":
        t, b, i, h = [int(a) for a in sys.argv[2:6]]
        print_golden_vector(t, b, i, h)
        sys.exit(0)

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
