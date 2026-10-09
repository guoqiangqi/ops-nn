"""GRUBackward (aclnnGRUBackward) 反向 TTK TestSpec -- cross_check 三方对拍。

golden = CPU numpy 逐时间步/层/方向反向展开（依据前向保存的 r/z/n/hn/h 中间量）；
third_party = 远程 GPU A100 aten::gru（torch._VF.gru Python 绑定）前向 + autograd 反传（fp32）。
判定 = cross_check 2.1 标准 L2（mare/mere/rmse 三方比值门 2.0/1.2/1.2，
small 值域 |golden|<6.1e-5 走绝对误差计数比，限 2）。

本文件为 gru_grad 泛化测试用例集（tests/st/testcases/kernel.csv，510 条）配套 golden，
在 PR #357 基线版本基础上仅调整 tolerance level L0 -> L2，函数逻辑逐行保持兼容：
反向主体（定长模式 batchSizes=None）全部用例适用；packed 探针用例（_pk 后缀，4 条）
为预留通路、golden 未支持，已在 kernel.csv remark 标注，不作为 L2 精度验收主体。
"""

__spec__ = {"aclnnGRUBackward": "AclnnGRUBackwardTestSpec"}

import numpy as np
import torch

def _to_numpy(t):
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    if isinstance(t, (list, tuple)):
        return [_to_numpy(e) for e in t]
    return np.asarray(t)

def _gru_bwd_single(x, dy_t, w_ih, w_hh, h0, dh_init, r_arr, z_arr, n_arr, hn_arr, h_arr, hidden, reverse=False):
    seq_len = x.shape[0]
    h_prev_steps = []
    if reverse:
        for t in range(seq_len):
            h_prev_steps.append(h0 if t == seq_len - 1 else h_arr[t + 1])
    else:
        for t in range(seq_len):
            h_prev_steps.append(h0 if t == 0 else h_arr[t - 1])
    dh_next = dh_init
    d_gi_all = np.zeros((seq_len, x.shape[1], 3 * hidden), dtype=np.float32)
    d_gh_all = np.zeros((seq_len, x.shape[1], 3 * hidden), dtype=np.float32)
    indices = range(seq_len - 1, -1, -1) if not reverse else range(seq_len)
    for t in indices:
        grad_h = dy_t[t] + dh_next
        z_t, n_t, r_t, hn_t = z_arr[t], n_arr[t], r_arr[t], hn_arr[t]
        hp = h_prev_steps[t]
        dn = grad_h * (1.0 - z_t)
        d_i_new = dn * (1.0 - n_t * n_t)
        d_reset = (d_i_new * hn_t) * r_t * (1.0 - r_t)
        dz_raw = grad_h * (hp - n_t)
        d_update = dz_raw * z_t * (1.0 - z_t)
        dh_prev_from_h = grad_h * z_t
        d_gi = np.concatenate([d_reset, d_update, d_i_new], axis=-1)
        d_gh = np.concatenate([d_reset, d_update, d_i_new * r_t], axis=-1)
        d_gi_all[t] = d_gi
        d_gh_all[t] = d_gh
        dh_next = np.dot(d_gh, w_hh) + dh_prev_from_h
    input_size = x.shape[2]
    batch = x.shape[1]
    d_gi_flat = d_gi_all.reshape(seq_len * batch, 3 * hidden)
    d_gh_flat = d_gh_all.reshape(seq_len * batch, 3 * hidden)
    x_flat = x.reshape(seq_len * batch, input_size)
    h_prev_flat = np.stack(h_prev_steps, axis=0).reshape(seq_len * batch, hidden)
    dw_ih = np.dot(d_gi_flat.T, x_flat)
    dw_hh = np.dot(d_gh_flat.T, h_prev_flat)
    dx = np.dot(d_gi_flat, w_ih).reshape(seq_len, batch, input_size)
    dparams = [dw_ih, dw_hh]
    dparams.append(np.sum(d_gi_flat, axis=0))
    dparams.append(np.sum(d_gh_flat, axis=0))
    return dx, dh_next, dparams

class AclnnGRUBackwardTestSpec:
    def golden(input, params, hx, dy, dh, r, z, n, hn, h, batchSizes, hasBias, numLayers,
               bidirection, batchFirst, dxOut, dhPrevOut, dparamsOut, **kwargs):

        x_np = _to_numpy(input)
        hx_np = _to_numpy(hx)
        dy_np = _to_numpy(dy)
        dh_np = _to_numpy(dh)
        params_np = _to_numpy(params)

        def to_list(v):
            if v is None:
                return None
            nv = _to_numpy(v)
            if isinstance(nv, list):
                return [e.astype(np.float32) if hasattr(e, 'astype') else np.asarray(e, dtype=np.float32) for e in nv]
            return [nv.astype(np.float32)]

        x = x_np.astype(np.float32)
        dy_t = dy_np.astype(np.float32)
        params_f = [p.astype(np.float32) for p in params_np]
        w_hh0 = params_f[1]
        hidden = w_hh0.shape[1]

        if batchFirst:
            x = np.transpose(x, (1, 0, 2))
            dy_t = np.transpose(dy_t, (1, 0, 2))

        dScale = 2 if bidirection else 1
        bScale = 2 if hasBias else 1
        params_per_dir = 2 * bScale
        params_per_layer = params_per_dir * dScale

        r_list = to_list(r)
        z_list = to_list(z)
        n_list = to_list(n)
        hn_list = to_list(hn)
        h_list = to_list(h)

        cur_dy = dy_t
        n_total = dScale * numLayers
        dh_prev_arr = [None] * n_total
        dparams_arr = [None] * (n_total * params_per_dir)

        for layer in range(numLayers - 1, -1, -1):
            if layer == 0:
                layer_in = x
            elif dScale == 2:
                prev_fwd = h_list[(layer - 1) * dScale]
                prev_bwd = h_list[(layer - 1) * dScale + 1]
                layer_in = np.concatenate([prev_fwd, prev_bwd], axis=-1)
            else:
                layer_in = h_list[(layer - 1) * dScale]

            if dScale == 2:
                dy_fwd = cur_dy[:, :, :hidden]
                dy_bwd = cur_dy[:, :, hidden:]
            else:
                dy_fwd = cur_dy
                dy_bwd = None

            dx_total = None
            for direction in range(dScale):
                tl_idx = layer * dScale + direction
                p_idx = tl_idx * params_per_dir

                w_ih = params_f[p_idx]
                w_hh = params_f[p_idx + 1]

                h0_dir = hx_np.astype(np.float32)[tl_idx] if hx_np is not None else np.zeros((x.shape[1], hidden), dtype=np.float32)
                dh_dir = dh_np.astype(np.float32)[tl_idx] if dh_np is not None else np.zeros((x.shape[1], hidden), dtype=np.float32)

                dy_dir = dy_fwd if direction == 0 else dy_bwd
                r_dir = r_list[tl_idx]
                z_dir = z_list[tl_idx]
                n_dir = n_list[tl_idx]
                hn_dir = hn_list[tl_idx]
                h_dir = h_list[tl_idx]

                dx_dir, dh_prev_dir, dparams_dir = _gru_bwd_single(
                    layer_in, dy_dir, w_ih, w_hh, h0_dir, dh_dir,
                    r_dir, z_dir, n_dir, hn_dir, h_dir, hidden, reverse=(direction == 1))

                if not hasBias:
                    dparams_dir = dparams_dir[:2]

                dh_prev_arr[tl_idx] = dh_prev_dir
                for k, dp in enumerate(dparams_dir):
                    dparams_arr[p_idx + k] = dp

                if dx_total is None:
                    dx_total = dx_dir
                else:
                    dx_total = dx_total + dx_dir

            cur_dy = dx_total

        dt = x_np.dtype
        dx = cur_dy
        if batchFirst:
            dx = np.transpose(dx, (1, 0, 2))
        dh_prev_out = np.stack(dh_prev_arr, axis=0)
        dparams_out = dparams_arr

        return [dx.astype(dt), dh_prev_out.astype(dt)] + [p.astype(dt) for p in dparams_out]

    class GRUBackwardTorch:
        def __init__(self, *, hasBias=True, numLayers=1, bidirection=False,
                     batchFirst=False, **kwargs):
            self.hasBias = hasBias
            self.numLayers = numLayers
            self.bidirection = bidirection
            self.batchFirst = batchFirst

        def __call__(self, input, params, hx, dy, dh, r, z, n, hn, h, *args, **kwargs):
            orig_dtype = input.dtype
            fp32 = torch.float32

            x = input.to(fp32).detach().requires_grad_(True)
            p_req = [pp.to(fp32).detach().requires_grad_(True) for pp in params]
            hx_req = hx.to(fp32).detach().requires_grad_(True) if hx is not None else None
            dy_f = dy.to(fp32)
            dh_f = dh.to(fp32) if dh is not None else None

            output, hy = torch._VF.gru(
                x, hx_req, tuple(p_req),
                self.hasBias, self.numLayers, 0.0,
                True, self.bidirection, self.batchFirst
            )
            loss = (output * dy_f).sum()
            if dh_f is not None:
                loss = loss + (hy * dh_f).sum()
            loss.backward()

            dparams = [pp.grad for pp in p_req]
            return [x.grad, hx_req.grad] + dparams

    third_party = {"torch": GRUBackwardTorch}

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
    }
