"""GRU (aclnnGRU) TTK TestSpec。

golden: output/hy 定长/packed 统一走 torch.nn.GRU（forward 内部即
_VF.gru，与直调逐位一致；packed 经 pack_padded_sequence 重建——
CANN batchSizes 为 NPU 专有，PyTorch 无直接等价 API）；门控
r/z/n/hn/h 用小算子按第一层×正向递推（nn.GRU 不暴露门控，
TTK TensorList 仅采集首元素）。dtype 由框架管理，不做手动变换。

third_party: _VF.gru（定长）/ nn.GRU+pack_padded_sequence（packed）。

注册: aclnnGRU（两段式）、torch.nn.GRU（e2e，依赖 sitecustomize.py）。
拒绝域（T=0/负维/非 3 倍数等）由 NPU 接口承载，golden 不模拟——
异常输入经底层接口自然失败（GOLDEN_FAILURE→用例 FAIL）。空输入
（T>0 且 B=0 或 I=0）回填全 0。
"""

__spec__ = {"aclnnGRU": "AclnnGRUTestSpec",
            "torch.nn.GRU": "TorchGRUForwardTestSpec"}
import torch


def _tt(x):
    """numpy→torch passthrough（TTK Promote 模式传入 numpy.ndarray）。"""
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [_tt(e) for e in x]
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)


def _build_gru(params, has_biases, num_layers, bidirectional, batch_first,
               device, dtype):
    """从 params 列表构建 nn.GRU 模块并装配权重。
    保留原因：nn.GRU 无外置权重接口（权重只能经命名参数持有），packed
    通路（PackedSequence 仅模块 forward 可接受）与 e2e 适配均依赖此装配。"""
    I, H = params[0].shape[1], params[1].shape[1]
    gru = torch.nn.GRU(I, H, num_layers=num_layers, bias=has_biases,
                        batch_first=batch_first, bidirectional=bidirectional,
                        dropout=0.0, device=device, dtype=dtype)
    per = 2 * (2 if has_biases else 1)
    D = 2 if bidirectional else 1
    with torch.no_grad():
        for layer in range(num_layers):
            for d in range(D):
                p = (layer * D + d) * per
                suf = "l%d" % layer if d == 0 else "l%d_reverse" % layer
                getattr(gru, "weight_ih_" + suf).copy_(params[p])
                getattr(gru, "weight_hh_" + suf).copy_(params[p + 1])
                if has_biases:
                    getattr(gru, "bias_ih_" + suf).copy_(params[p + 2])
                    getattr(gru, "bias_hh_" + suf).copy_(params[p + 3])
    return gru


# torch.nn.GRU e2e 函数式适配。保留原因：TTK e2e 按函数式调用被测 API，
# 而 nn.GRU 是模块类（构造收 int 超参、forward 收张量），直接调用必错位；
# 此 patch 按首参类型分发（int→真构造器，张量→组装模块再前向），是 e2e
# 通路验证 torch.nn.GRU 公开 API 的唯一可行形态。仅在本插件被 --plugin
# 加载的 worker 进程内生效；反向算子的补丁经 _gru_e2e_real 挂接。
_RealGRU = getattr(torch.nn, "GRU", None)
if _RealGRU is not None and not getattr(torch.nn, "_GRU_E2E_PATCHED", False):

    def _gru_e2e(*args, **kwargs):
        if args and isinstance(args[0], int):
            return _RealGRU(*args, **kwargs)
        names = ("input", "hx", "params", "has_biases", "num_layers",
                 "dropout", "train", "bidirectional", "batch_first")
        bound = dict(zip(names, args))
        kw = {k: v for k, v in kwargs.items() if k not in bound}
        kw.update(bound)
        input = kw["input"]
        has_biases = kw.get("has_biases", True)
        num_layers = kw.get("num_layers", 1)
        bidirectional = kw.get("bidirectional", False)
        batch_first = kw.get("batch_first", False)
        module = _build_gru(list(kw["params"]), has_biases, num_layers,
                             bidirectional, batch_first, input.device,
                             input.dtype)
        module.train(bool(kw.get("train", True)))
        hx = kw.get("hx")
        if hx is None:
            B = input.shape[1] if not batch_first else input.shape[0]
            hx = torch.zeros(num_layers * (2 if bidirectional else 1), B,
                             module.hidden_size, dtype=input.dtype,
                             device=input.device)
        return module(input, hx)

    _gru_e2e._gru_e2e_real = _RealGRU  # gru_grad.py 反向补丁使用
    _bw = getattr(_RealGRU, "backward", None)
    if _bw is not None:
        _gru_e2e.backward = _bw
    torch.nn.GRU = _gru_e2e
    torch.nn._GRU_E2E_PATCHED = True


def _vf_gru(x, params, hx, has_bias, num_layers, bidirection,
            batch_first=False):
    """torch.nn.GRU。直通形态（batch_first=True）吃 (B,T,I)；归一形态吃
    (T,B,I)。forward 内部即 _VF.gru，数值与直调逐位一致。"""
    gru = _build_gru(params, has_bias, num_layers, bidirection, batch_first,
                     x.device, x.dtype)
    with torch.no_grad():
        return gru(x, hx)


def _vf_gru_packed(x, params, hx, bs, has_bias, num_layers, bidirection):
    """packed 重建：CANN batchSizes 为 NPU 专有，PyTorch 无直接等价 API，
    用 padded → nn.GRU → pack_padded_sequence 等价重建。"""
    import torch.nn.utils.rnn as rnn
    T_p, B = len(bs), int(bs[0])
    I = x.shape[1]
    prefix = [0]
    for c in bs[:-1]:
        prefix.append(prefix[-1] + c)
    padded = torch.zeros(B, T_p, I, dtype=x.dtype, device=x.device)
    idx_b, idx_t = [], []
    for t, c in enumerate(bs):
        for b in range(int(c)):
            idx_b.append(b)
            idx_t.append(t)
    row = 0
    for t, c in enumerate(bs):
        padded[torch.as_tensor(idx_b[row:row + c]),
               torch.as_tensor(idx_t[row:row + c]), :] = \
            x[prefix[t]:prefix[t] + c]
        row += c
    gru = _build_gru(params, has_bias, num_layers, bidirection, True,
                     x.device, x.dtype)
    lengths = [sum(1 for c in bs if c > b) for b in range(B)]
    packed_in = rnn.pack_padded_sequence(
        padded, torch.as_tensor(lengths), batch_first=True, enforce_sorted=True)
    with torch.no_grad():
        out_packed, h_n = gru(packed_in, hx)
    return out_packed.data, h_n


def _gates_first_dir(x, w_ih, w_hh, b_ih, b_hh, h0, H, bs=None):
    """第一层×正向门控递推（golden 与 third_party 共用）。
    定长（bs=None）：x (T,B,I)，返回各 (T,B,H)；
    packed：x (sum(bs),I) 行主序，返回各 (sum(bs),H)——逐时刻仅前
    bs[t] 行有效。"""
    packed = bs is not None
    prefix = [0]
    if packed:
        for c in bs[:-1]:
            prefix.append(prefix[-1] + c)
        steps = [(t, slice(prefix[t], prefix[t] + int(bs[t])), int(bs[t]))
                 for t in range(len(bs))]
    else:
        steps = [(t, t, x.shape[1]) for t in range(x.shape[0])]
    h_prev = h0.clone()
    bufs = [x.new_zeros((x.shape[0], H)) if packed else [] for _ in range(5)]
    for t, rows, cur_b in steps:
        # matmul+bias 分离实现（分离 GEMM + 逐元素加）：GPU 侧走独立 gemm 内核，
        # 舍入尾部比 F.linear 融合路径更细（实测 max 4.75e-6 vs 9.35e-6），
        # 作三方锚点更接近真值
        gi = torch.add(torch.matmul(x[rows], w_ih.t()), b_ih)
        gh = torch.add(torch.matmul(h_prev[:cur_b], w_hh.t()), b_hh)
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z_ = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        hn = gh[:, 2 * H:]
        h_new = (1 - z_) * n + z_ * h_prev[:cur_b]
        if packed:
            r_buf, z_buf, n_buf, hn_buf, h_buf = bufs
            r_buf[rows], z_buf[rows] = r, z_
            n_buf[rows], hn_buf[rows] = n, hn
            h_buf[rows] = h_new
        else:
            for buf, v in zip(bufs, (r, z_, n, hn, h_new)):
                buf.append(v)
        h_prev = h_prev.clone()
        h_prev[:cur_b] = h_new
    if packed:
        return tuple(bufs)
    return tuple(torch.stack(b) for b in bufs)


def _forward_all(x, params, hx, bs, has_bias, num_layers, bidirection,
                 batch_first, train):
    """golden/third_party 共用的前向编排。x 已是调用方传入的原始布局；返回与 aclnnGRU 契约同序的
    [output, hy, r, z, n, hn, h]（train=False 仅前两项）。
    推理+batchFirst 走直通（(B,T,I) 原生 batch_first，免两次转置）；
    其余场景归一 (T,B,I)（门控递推契约布局）。"""
    packed = bs is not None and x.dim() == 2
    D = 2 if bidirection else 1
    H = params[1].shape[1]
    direct_bf = not packed and batch_first and not train

    # batchFirst 进/出转置——CANN 独有场景：train 模式下同一调用需同时产出
    # output（batchFirst 时 (B,T,·)）与 5 个门控输出（契约固定 (T,B,H)、
    # batchFirst 不改变门控排布）的混合布局。竞品（torch）无门控输出，仅
    # 需协调 output 单一布局，_VF.gru 内部 batch_first 重排即可覆盖，不存在
    # 该场景。此处镜像 aclnnGRU 编排层（aclnn_gru.cpp:1220/1311）同款逻辑：
    # x 归一 (T,B,I) 供 _vf_gru 与 _gates_first_dir 递推，out 还原 (B,T,·)。
    # 推理+bf 无门控，走 direct_bf 直通免两次转置；本侧 transpose 为 O(1)
    # 视图，NPU 侧为真实 Transpose_AiCore kernel。
    if not packed and batch_first and not direct_bf:
        x = x.transpose(0, 1)

    if packed:
        out, hy = _vf_gru_packed(x, params, hx, bs, has_bias, num_layers,
                                 bidirection)
    else:
        out, hy = _vf_gru(x, params, hx, has_bias, num_layers, bidirection,
                          batch_first=direct_bf)

    if not packed and batch_first and not direct_bf:
        out = out.transpose(0, 1)  # 混合布局出口：output 还原 (B,T,·)，门控保持 (T,B,H)

    if not train:
        return [out, hy]

    b_ih = params[2] if has_bias else torch.zeros(3 * H, dtype=x.dtype,
                                                  device=x.device)
    b_hh = params[3] if has_bias else torch.zeros(3 * H, dtype=x.dtype,
                                                  device=x.device)
    r, z_, n, hn, h = _gates_first_dir(
        x, params[0], params[1], b_ih, b_hh, hx[0], H, bs=bs)
    return [out, hy, r, z_, n, hn, h]


class AclnnGRUTestSpec:
    @staticmethod
    def golden(input, params, hx, batchSizes, hasBias, numLayers, dropout, train,
               bidirection, batchFirst, output, hy, rOut, zOut, nOut, hnOut, hOut,
               **kwargs):
        """CPU 参考：output/hy = nn.GRU；门控 = 第一层×正向小算子递推。"""
        x = _tt(input)
        params = _tt(params)
        hx = _tt(hx)
        batchSizes = _tt(batchSizes)
        packed = batchSizes is not None and x.dim() == 2
        D = 2 if bidirection else 1
        H = params[1].shape[1]
        bs = [int(v) for v in batchSizes] if packed else None

        if not packed and batchFirst:
            B, T = x.shape[0], x.shape[1]
        else:
            B, T = (bs[0] if packed else x.shape[1]), x.shape[0]

        if (not packed and (B == 0 or x.shape[2] == 0)) or \
           (packed and x.shape[1] == 0):
            if not packed:
                out_s = (B, T, D * H) if batchFirst else (T, B, D * H)
            else:
                out_s = (x.shape[0], D * H)
            zeros = [x.new_zeros(s) for s in
                     [out_s, (numLayers * D, B, H)] + [(T, B, H)] * 5]
            return zeros

        if hx is None:
            hx = torch.zeros(numLayers * D, B, H, dtype=x.dtype,
                             device=x.device)

        return _forward_all(x, params, hx, bs, hasBias, numLayers,
                            bidirection, batchFirst, train)

    class GRUForwardTorch:
        """third_party（GPU 竞品通路）。"""

        def __init__(self, *, hasBias=True, numLayers=1, dropout=0.0, train=True,
                     bidirection=False, batchFirst=False, **kwargs):
            self.hasBias = hasBias
            self.numLayers = numLayers
            self.bidirection = bidirection
            self.batchFirst = batchFirst
            self.train_flag = train

        def __call__(self, input, params, hx, batchSizes=None, *args, **kwargs):
            if batchSizes is None and len(args) > 0:
                batchSizes = args[0]
            if isinstance(batchSizes, bool):
                batchSizes = None
            x = _tt(input)
            params = _tt(params)
            hx = _tt(hx)
            D = 2 if self.bidirection else 1
            H = params[1].shape[1]
            packed = batchSizes is not None and x.dim() == 2
            bs = None
            if packed:
                bs = [int(v) for v in batchSizes.tolist()]
                B = bs[0]
            else:
                B = x.shape[1] if not self.batchFirst else x.shape[0]
            if hx is None:
                hx = torch.zeros(self.numLayers * D, B, H, dtype=x.dtype,
                                 device=x.device)
            # third_party 无 batchFirst 直通需求（GPU 沙箱统一归一布局）
            return _forward_all(x, params, hx, bs, self.hasBias,
                                self.numLayers, self.bidirection,
                                self.batchFirst, self.train_flag)

    third_party = {"torch": GRUForwardTorch}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
    }


class TorchGRUForwardTestSpec:
    """torch.nn.GRU e2e 通路 spec（golden/third_party 复用 ACLNN 实现；
    torch 接口无 batchSizes 参数，packed 不适用此通路）。"""

    @staticmethod
    def golden(input, hx, params, has_biases=True, num_layers=1, dropout=0.0,
               train=True, bidirectional=False, batch_first=False, **kwargs):
        outs = AclnnGRUTestSpec.golden(
            input, tuple(params), hx, None, has_biases, num_layers, dropout,
            train, bidirectional, batch_first,
            None, None, None, None, None, None, None, **kwargs)
        return outs[:2]

    class _ThirdParty:
        def __init__(self, **kwargs):
            self._impl = AclnnGRUTestSpec.GRUForwardTorch(**{
                'hasBias': kwargs.get('has_biases', True),
                'numLayers': kwargs.get('num_layers', 1),
                'train': kwargs.get('train', True),
                'bidirection': kwargs.get('bidirectional', False),
                'batchFirst': kwargs.get('batch_first', False)})

        def __call__(self, input, hx=None, params=None, **kwargs):
            return self._impl(input, list(params) if params else [], hx, None)

    third_party = {"torch": _ThirdParty}
    tolerance = AclnnGRUTestSpec.tolerance

