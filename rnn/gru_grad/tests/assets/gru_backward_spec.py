"""TTK TestSpec for aclnnGRUBackward — gates-as-inputs golden (与 golden_gates.py 同语义,
已与 CPU packed autograd 及算子仓 atk executor 互证)。golden 按输入 dtype 计算(与
atk executor 的 compute_dtype=input.dtype 一致, CSV tolerance 语义基准)。"""
import torch

__spec__ = {"aclnnGRUBackward": "GRUBackwardTestSpec"}


def _golden_grad_layer(time, batch, x, w_ih, w_hh, h0, dy, dh, rs, zs, ns, hns, hs):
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
        grad_h = dgh @ w_hh + dhph
        dgi_list.append(dgi)
        dgh_list.append(dgh)
        x_list.append(x[t])
        hp_list.append(hp)
    dgi_all = torch.cat(dgi_list, 0)
    dgh_all = torch.cat(dgh_list, 0)
    x_all = torch.cat(x_list, 0)
    hp_all = torch.cat(hp_list, 0)
    dx = dgi_all @ w_ih
    dw_ih = dgi_all.T @ x_all
    dw_hh = dgh_all.T @ hp_all
    db_ih = dgi_all.sum(0)
    db_hh = dgh_all.sum(0)
    return dx, grad_h, dw_ih, dw_hh, db_ih, db_hh


def _multi_layer(time, batch, input_size, hidden_size, x_t, params, hx_t, dy_t, dh_t,
                 gates, num_layers, bidirectional, has_bias):
    D = 2 if bidirectional else 1
    H = hidden_size
    grads_per_layer = {}
    cur_dy = dy_t
    layer_output_cache = {}
    for layer_idx in range(num_layers):
        idx_fwd = layer_idx * D + 0
        h_fwd = gates["h"][idx_fwd]
        if D == 2:
            h_bwd = gates["h"][layer_idx * D + 1]
            layer_out = torch.cat([h_fwd, h_bwd], dim=-1)
        else:
            layer_out = h_fwd
        layer_output_cache[layer_idx] = layer_out
    for layer_idx in reversed(range(num_layers)):
        if layer_idx == 0:
            x_layer = x_t
            cur_in_size = input_size
        else:
            x_layer = layer_output_cache[layer_idx - 1]
            cur_in_size = H * D
        dx_accum = None
        for d in range(D):
            idx = layer_idx * D + d
            p_off = idx * (4 if has_bias else 2)
            w_ih = params[p_off + 0]
            w_hh = params[p_off + 1]
            h0_layer = hx_t[idx]
            gate_r = gates["r"][idx]
            gate_z = gates["z"][idx]
            gate_n = gates["n"][idx]
            gate_hn = gates["h_n"][idx]
            gate_h = gates["h"][idx]
            if bidirectional and d == 1:
                gate_r = torch.flip(gate_r, [0])
                gate_z = torch.flip(gate_z, [0])
                gate_n = torch.flip(gate_n, [0])
                gate_hn = torch.flip(gate_hn, [0])
                gate_h = torch.flip(gate_h, [0])
                x_layer_d = torch.flip(x_layer, [0])
                dy_dir = cur_dy[:, :, d * H:(d + 1) * H]
                dh_dir = dh_t[idx]
                dy_dir = torch.flip(dy_dir, [0])
                g = _golden_grad_layer(time, batch, x_layer_d, w_ih, w_hh, h0_layer,
                                       dy_dir, dh_dir, gate_r, gate_z, gate_n, gate_hn, gate_h)
                dx_accum = g[0] if dx_accum is None else dx_accum + g[0]
            else:
                dy_dir = cur_dy if D == 1 else cur_dy[:, :, :H]
                dh_dir = dh_t[idx]
                g = _golden_grad_layer(time, batch, x_layer, w_ih, w_hh, h0_layer,
                                       dy_dir, dh_dir, gate_r, gate_z, gate_n, gate_hn, gate_h)
                dx_fwd = g[0].reshape(time, batch, -1)
                dx_fwd = torch.flip(dx_fwd, [0]).reshape(time * batch, -1)
                dx_accum = dx_fwd if dx_accum is None else dx_accum + dx_fwd
            grads_per_layer[idx] = g
        cur_dy = dx_accum.reshape(time, batch, -1)
    dx_out = cur_dy.reshape(time * batch, input_size)
    dh_prev_list, dw_ih_list, dw_hh_list, db_ih_list, db_hh_list = [], [], [], [], []
    for layer_idx in range(num_layers):
        for d in range(D):
            idx = layer_idx * D + d
            g = grads_per_layer[idx]
            if bidirectional and d == 1:
                dh_prev_list.append(g[1].unsqueeze(0))
            else:
                dh_prev_list.append(g[1].unsqueeze(0))
            dw_ih_list.append(g[2])
            dw_hh_list.append(g[3])
            db_ih_list.append(g[4])
            db_hh_list.append(g[5])
    dh_prev_out = torch.cat(dh_prev_list, 0)
    return dx_out, dh_prev_out, dw_ih_list, dw_hh_list, db_ih_list, db_hh_list


class GRUBackwardTestSpec:
    @staticmethod
    def golden(*args, **kwargs):
        # TTK 位置传全部输入+属性; 按 aclnn 形参名重排
        names = ["input", "params", "hx", "dy", "dh", "r", "z", "n", "h_n", "h",
                 "batchSizes", "hasBias", "numLayers", "bidirection", "batchFirst"]
        got = {}
        for i, a in enumerate(args):
            got[names[i] if i < len(names) else f"arg{i}"] = a
        got.update(kwargs)
        return GRUBackwardTestSpec._golden_impl(
            got["input"], got["params"], got["hx"], got["dy"], got["dh"],
            got["r"], got["z"], got["n"], got["h_n"], got["h"],
            got.get("batchSizes"), got.get("hasBias", True), got.get("numLayers", 1),
            got.get("bidirection", False), got.get("batchFirst", False))

    @staticmethod
    def _golden_impl(input, params, hx, dy, dh, r, z, n, h_n, h, batchSizes=None,
                     hasBias=True, numLayers=1, bidirection=False, batchFirst=False):
        # fp16 输入上抛 fp32 计算(golden 精度): fp16 逐步累积使 golden 自身失真
        # (76 例 fp16 TTK-FAIL vs 脚本 fp64 golden PASS 交叉实证)。
        compute_dtype = torch.float32 if input.dtype == torch.float16 else input.dtype
        x_f = input.to(compute_dtype)
        dy_f = dy.to(compute_dtype)
        dh_f = dh.to(compute_dtype)
        if batchFirst:
            x_f = x_f.transpose(0, 1)
            dy_f = dy_f.transpose(0, 1)
        time = x_f.shape[0]
        batch = x_f.shape[1]
        input_size = x_f.shape[2]
        hx_f = hx.to(compute_dtype)
        H = hx_f.shape[-1]
        D = 2 if bidirection else 1
        param_list = [p.to(compute_dtype) for p in params]
        gates = {
            "r": [g.to(compute_dtype) for g in r],
            "z": [g.to(compute_dtype) for g in z],
            "n": [g.to(compute_dtype) for g in n],
            "h_n": [g.to(compute_dtype) for g in h_n],
            "h": [g.to(compute_dtype) for g in h],
        }
        dx_out, dh_prev_out, dw_ih_l, dw_hh_l, db_ih_l, db_hh_l = _multi_layer(
            time, batch, input_size, H, x_f, param_list, hx_f, dy_f, dh_f, gates,
            numLayers, bidirection, hasBias)
        dx = dx_out.reshape(time, batch, input_size)
        if batchFirst:
            dx = dx.transpose(0, 1)
        dparams = []
        num_params_per = 4 if hasBias else 2
        for i in range(num_params_per * D * numLayers):
            idx_frac = i // num_params_per
            idx_mod = i % num_params_per
            if idx_mod == 0:
                dparams.append(dw_ih_l[idx_frac])
            elif idx_mod == 1:
                dparams.append(dw_hh_l[idx_frac])
            elif idx_mod == 2:
                dparams.append(db_ih_l[idx_frac])
            else:
                dparams.append(db_hh_l[idx_frac])
        return (dx, dh_prev_out) + tuple(dparams)

    tolerance = {
        "float32": {"standard": "mix_tolerance"},
        "float16": {"standard": "mix_tolerance"},
    }
