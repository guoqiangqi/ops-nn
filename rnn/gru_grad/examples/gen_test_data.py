#!/usr/bin/env python3
"""Generate binary test data for GRU backward operator.
Usage: python3 gen_test_data.py T B I H
"""
import torch, numpy as np, os, sys
T, B, I, H = [int(a) for a in sys.argv[1:5]]
G = 3
torch.manual_seed(42)
x = torch.randn(T, B, I)
h0 = torch.randn(B, H)
w_ih = torch.randn(I, G * H)
w_hh = torch.randn(H, G * H)
dy = torch.ones(T, B, H)
dh = torch.zeros(1, B, H)

# Forward pass
h_cur = h0
rs, zs, ns, hns, hs = [], [], [], [], []
for t in range(T):
    gi = x[t] @ w_ih; gh = h_cur @ w_hh
    ir, iz, in_ = gi.chunk(3, 1); hr, hz, hn = gh.chunk(3, 1)
    r = torch.sigmoid(ir + hr); z = torch.sigmoid(iz + hz); n = torch.tanh(in_ + r * hn)
    h_next = (1 - z) * n + z * h_cur
    rs.append(r); zs.append(z); ns.append(n); hns.append(hn); hs.append(h_next)
    h_cur = h_next

# Backward pass (reference)
grad_h = dh[0]
dgl, xl, hpl = [], [], []
for t in reversed(range(T)):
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
    dgl.append(dgi); xl.append(x[t]); hpl.append(hp)

dgi_all = torch.cat(dgl, 0)
x_all = torch.cat(xl, 0)
hp_all = torch.cat(hpl, 0)
dgh_all = torch.cat([dgl[2], dgl[1], dgl[0]], 0)

dx = dgi_all @ w_ih.T
dw_ih = dgi_all.T @ x_all
dw_hh = dgh_all.T @ hp_all
db_ih = dgi_all.sum(0)
db_hh = dgh_all.sum(0)

# Print reference values
vals = [dx.flatten()[:8], grad_h.flatten()[:8], dw_ih.flatten()[:8],
        dw_hh.flatten()[:8], db_ih.flatten()[:8], db_hh.flatten()[:8]]
names = ["dx", "dh_prev", "dw_ih", "dw_hh", "db_ih", "db_hh"]
for n, v in zip(names, vals):
    print("{}: {}".format(n, ["{:.6f}".format(float(x)) for x in v]))

# Save binary files
out_dir = "test_data"
os.makedirs(out_dir, exist_ok=True)
tensors = [("x", x), ("h0", h0.unsqueeze(0)), ("w_ih", w_ih), ("w_hh", w_hh),
           ("r", torch.stack(rs)), ("z", torch.stack(zs)), ("n", torch.stack(ns)),
           ("hn", torch.stack(hns)), ("h_out", torch.stack(hs)), ("dy", dy), ("dh", dh)]
for name, data in tensors:
    path = os.path.join(out_dir, name + ".bin")
    data.numpy().astype(np.float32).tofile(path)
    print("Saved {}: {} bytes".format(path, os.path.getsize(path)))
