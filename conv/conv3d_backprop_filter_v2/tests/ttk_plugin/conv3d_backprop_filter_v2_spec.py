# -*- coding: UTF-8 -*-
"""conv3d_backprop_filter_v2 ttk TestSpec：numpy golden（kernel 流程）。

y[c0,c1,dk,hk,wk] = Σ_{n,dout,ho,wo} dedy[n,c0,dout,ho,wo] × x[n,c1,di,hi,wi]
di = dout*sd - pad_f + dk*dd（pad 语义：pads=[f,b,u,d,l,r]，越界位置由 pad 零贡献）
"""

import numpy

__spec__ = {"conv3d_backprop_filter_v2": "Conv3DBackpropFilterV2TestSpec"}


class Conv3DBackpropFilterV2TestSpec:
    def golden(x, filter_size, out_backprop, *, strides=None, pads=None, dilations=None, groups=1,
               data_format="NCDHW", **kwargs):
        strides = [int(v) for v in strides] if strides is not None else [1] * 5
        pads = [int(v) for v in pads] if pads is not None else [1] * 6
        dilations = [int(v) for v in dilations] if dilations is not None else [1] * 5
        cout, cin, dk, hk, wk = (int(v) for v in filter_size)
        sd, sh, sw = strides[2], strides[3], strides[4]
        pf, pb, pu, pd, pl, pr = pads
        dd, dh, dw = dilations[2], dilations[3], dilations[4]

        xf = x.astype(numpy.float32)
        df = out_backprop.astype(numpy.float32)
        n = xf.shape[0]
        dout, ho, wo = df.shape[2], df.shape[3], df.shape[4]

        xp = numpy.pad(xf, ((0, 0), (0, 0), (pf, pb), (pu, pd), (pl, pr)))
        y = numpy.zeros((cout, cin, dk, hk, wk), dtype=numpy.float32)
        di_idx = numpy.arange(dout) * sd + numpy.arange(dk)[:, None] * dd  # [dk, dout]
        hi_idx = numpy.arange(ho) * sh + numpy.arange(hk)[:, None] * dh  # [hk, ho]
        wi_idx = numpy.arange(wo) * sw + numpy.arange(wk)[:, None] * dw  # [wk, wo]
        # groups：filter_size 的 cin 为每组通道；x 通道 = groups×cin
        n_groups = max(1, xf.shape[1] // cin) if cin > 0 else 1
        cout_pg = cout // n_groups
        # 归约轴 (n,dout,ho,wo) 提到末尾再展平——A/B 行序一致
        a_all = df.transpose(0, 2, 3, 4, 1)  # [n,dout,ho,wo,cout]
        for d in range(dk):
            for h in range(hk):
                for w in range(wk):
                    b = xp[:, :, di_idx[d]][:, :, :, hi_idx[h]][:, :, :, :, wi_idx[w]]
                    b_all = b.transpose(0, 2, 3, 4, 1)  # [n,dout,ho,wo,cin_total]
                    for g in range(n_groups):
                        a_flat = a_all[:, :, :, :, g * cout_pg:(g + 1) * cout_pg].reshape(-1, cout_pg)
                        b_flat = b_all[:, :, :, :, g * cin:(g + 1) * cin].reshape(-1, cin)
                        y[g * cout_pg:(g + 1) * cout_pg, :, d, h, w] = a_flat.T @ b_flat
        return [y]
