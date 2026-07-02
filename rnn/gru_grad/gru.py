"""
GRU backward reference — T=3, B=32, I=4, H=5
Matches: /data/fr/ops-nn/rnn/gru_grad/examples/test_aclnn_gru_backward.cpp
"""
import torch, numpy as np
np.set_printoptions(precision=8, suppress=True, linewidth=200, threshold=100000)
torch.manual_seed(42)

T, B, I, H, G = 3, 2, 4, 1280, 3

x = torch.randn(T, B, I)
h0 = torch.randn(B, H)
w_ih = torch.randn(I, G*H)
w_hh = torch.randn(H, G*H)
dy = torch.ones(T, B, H)
dh = torch.zeros(1, B, H)

# Forward
h_cur = h0
rs, zs, ns, hns, hs = [], [], [], [], []
for t in range(T):
    gi = x[t] @ w_ih; gh = h_cur @ w_hh
    ir, iz, in_ = gi.chunk(3, 1); hr, hz, hn = gh.chunk(3, 1)
    r = torch.sigmoid(ir+hr); z = torch.sigmoid(iz+hz); n = torch.tanh(in_+r*hn)
    h_next = (1-z)*n + z*h_cur
    rs.append(r); zs.append(z); ns.append(n); hns.append(hn); hs.append(h_next); h_cur = h_next

# Backward
grad_h = dh[0]
dgi_list, dgh_list, x_list, hp_list = [], [], [], []
for t in reversed(range(T)):
    hp = h0 if t == 0 else hs[t-1]
    ght = dy[t] + grad_h
    dn = ght * (1 - zs[t])
    dz_raw = ght * (hp - ns[t])
    dhph = ght * zs[t]
    di_n = dn * (1 - ns[t]**2)
    drh = di_n * rs[t]
    dr = (di_n * hns[t]) * rs[t] * (1 - rs[t])
    dz = dz_raw * zs[t] * (1 - zs[t])
    dgi = torch.cat([dr, dz, di_n], 1)
    dgh = torch.cat([dr, dz, drh], 1)
    grad_h = dgh @ w_hh.T + dhph
    dgi_list.append(dgi); dgh_list.append(dgh); x_list.append(x[t]); hp_list.append(hp)

# Kernel order: [t2,t1,t0]
# No reverse: kernel and Python both use natural iteration order [t2,t1,t0]
dgi_all = torch.cat(dgi_list, 0)    # [TB, 3H]
dgh_all = torch.cat(dgh_list, 0)    # [TB, 3H]
x_all = torch.cat(x_list, 0)         # [TB, I]
hp_all = torch.cat(hp_list, 0)       # [TB, H]

dx = dgi_all @ w_ih.T               # [TB, I]
dh_prev = grad_h                     # [B, H]
dw_ih = dgi_all.T @ x_all            # [3H, I]
dw_hh = dgh_all.T @ hp_all           # [3H, H]
db_ih = dgi_all.sum(dim=0)           # [3H]
db_hh = dgh_all.sum(dim=0)           # [3H]

print("=" * 60)
print(f"GRU Backward Reference (T={T}, B={B}, I={I}, H={H})")
print("=" * 60)
print(f"dx:       {[f'{v:.6f}' for v in dx.numpy().flatten()[:8]]}")
print(f"dh_prev:  {[f'{v:.6f}' for v in dh_prev.numpy().flatten()[:8]]}")
print(f"dw_ih:    {[f'{v:.6f}' for v in dw_ih.numpy().flatten()[:8]]}")
print(f"dw_hh:    {[f'{v:.6f}' for v in dw_hh.numpy().flatten()[:8]]}")
print(f"db_ih:    {[f'{v:.6f}' for v in db_ih.numpy().flatten()[:8]]}")
print(f"db_hh:    {[f'{v:.6f}' for v in db_hh.numpy().flatten()[:8]]}")

# Print C++ data
def cpp_arr(name, data):
    flat = data.detach().numpy().flatten()
    print(f"float {name}Data[] = {{")
    for i in range(0, len(flat), 8):
        vals = ", ".join(f"{v}f" for v in flat[i:i+8])
        comma = "," if i + 8 < len(flat) else ""
        print(f"    {vals}{comma}")
    print("};")

print("\n// === C++ Arrays ===")
print(f"// T={T}, B={B}, I={I}, H={H}, G={G}")
cpp_arr("x", x)
cpp_arr("h0", h0.unsqueeze(0))
cpp_arr("wIh", w_ih)
cpp_arr("wHh", w_hh)
r_all = torch.stack(rs); z_all = torch.stack(zs); n_all = torch.stack(ns)
hn_all = torch.stack(hns); h_out_all = torch.stack(hs)
cpp_arr("r", r_all)
cpp_arr("z", z_all)
cpp_arr("n", n_all)
cpp_arr("hn", hn_all)
cpp_arr("hOut", h_out_all)
cpp_arr("dy", dy)
cpp_arr("dh", dh)
