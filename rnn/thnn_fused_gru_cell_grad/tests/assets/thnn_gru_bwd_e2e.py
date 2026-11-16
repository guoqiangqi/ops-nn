"""thnn_gru_bwd_e2e — ThnnFusedGruCellGrad E2E 执行包装（linear 固定 CPU 版，2026-11-16 用户裁定设计）。

链路设计（消除平台 GEMM 变量，融合段直比）：

    ① linear 固定 CPU（三后端同数值）: gi0 = x@w_ih^T, gh0 = hx@w_hh^T（不带 bias）
    ② workspace 三后端统一由 CPU 固定门控公式重建（消除各后端前向实现差异
       ——NPU composite 逐算子半精度舍入 vs CUDA 融合 kernel fp32 中间域——
       经 ws 传播进反向链；前向 hy 按裁定不在本算子比对面）
       —— 反向因此成为同输入纯 kernel 比对（C3 隔离已证 NPU/CUDA 逐位一致）
    ④ 我们的融合反向（被测设备）: _thnn_fused_gru_cell_backward(go, ws, has_bias)
       → (gg0, gg1, ghx, db_ih, db_hh)——ThnnFusedGruCellGrad 五路输出全部直比
    ⑤ 反向 linear 固定 CPU: dx = gg0@w_ih, dw_ih = gg0^T@x, dw_hh = gg1^T@hx

三后端同一代码（CPU golden 侧 ②③ 用公开小算子公式实现——CPU 无融合 kernel）。
设备侧融合算子按其 aten 注册名调用（被测对象本体入口，对照正向参考 golden
third_party 字符串同款拼写）。

返回（has_bias=True）: (gg0, gg1, ghx, db_ih, db_hh, dx, dw_ih, dw_hh) 8 路；
     （has_bias=False）: (gg0, gg1, ghx, dx, dw_ih, dw_hh) 6 路。
"""

import torch

__spec__ = {"thnn_gru_bwd_e2e.gru_cell_backward": "ThnnGruCellBwdE2ETestSpec"}

_FUSED_FWD = torch.ops.aten._thnn_fused_gru_cell
_FUSED_BWD = torch.ops.aten._thnn_fused_gru_cell_backward


def _gate_ws_hy(gi0, gh0, hx, b1, b2):
    """CPU 公式链（公开小算子；显式 1/(1+exp) 对齐求值形式）→ (hy, ws)。"""
    H = hx.shape[-1]
    zero = torch.zeros(3 * H, dtype=gi0.dtype)
    b1 = b1 if b1 is not None else zero
    b2 = b2 if b2 is not None else zero
    gi_r, gi_z, gi_n = gi0[:, :H], gi0[:, H:2 * H], gi0[:, 2 * H:]
    gh_r, gh_z, gh_n = gh0[:, :H], gh0[:, H:2 * H], gh0[:, 2 * H:]
    b1_r, b1_z, b1_n = b1[:H], b1[H:2 * H], b1[2 * H:]
    b2_r, b2_z, b2_n = b2[:H], b2[H:2 * H], b2[2 * H:]
    rg = 1.0 / (1.0 + torch.exp(-(gi_r + gh_r + b1_r + b2_r)))
    zg = 1.0 / (1.0 + torch.exp(-(gi_z + gh_z + b1_z + b2_z)))
    ng = torch.tanh(gi_n + b1_n + rg * (gh_n + b2_n))
    hy = ng + zg * (hx - ng)
    ws = torch.cat((rg, zg, ng, hx, gh_n + b2_n), dim=1)
    return hy, ws


def _fused_backward_cpu(go, ws, has_bias):
    """CPU 公式版融合反向（公开小算子；golden.py 同数学）。"""
    H = ws.shape[-1] // 5
    r, z, n, hx, hn = (ws[:, i * H:(i + 1) * H] for i in range(5))
    gin = go * (1 - z) * (1 - n * n)
    gig = go * (hx - n) * (1 - z) * z
    grg = gin * hn * (1 - r) * r
    gg0 = torch.cat((grg, gig, gin), dim=1)
    gg1 = torch.cat((grg, gig, gin * r), dim=1)
    ghx = go * z
    if not has_bias:
        return gg0, gg1, ghx, None, None
    return gg0, gg1, ghx, gg0.sum(0), gg1.sum(0)


def gru_cell_backward(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy,
                      has_bias=None, **kwargs):
    """linear 固定 CPU + 融合段在被测设备的 GRU cell 训练步比对链。"""
    if has_bias is None:
        # 不依赖跨线属性（实测 e2e 三方请求可能丢 scalar attr）：按 bias 槽是否
        # 非空本地推断——no-bias 用例的 CSV bias 槽为 (0,) 空张量。
        has_bias = (bias_ih is not None and bias_ih.numel() > 0) or \
                   (bias_hh is not None and bias_hh.numel() > 0)
    has_bias = bool(has_bias)
    dev = weight_ih.device
    is_cpu = dev.type == "cpu"
    cpu = lambda t: t.detach().to("cpu")
    # ① linear 固定 CPU（不带 bias；bias 归融合段）
    gi0 = torch.mm(cpu(input), cpu(weight_ih).t())
    gh0 = torch.mm(cpu(hx), cpu(weight_hh).t())
    b1 = cpu(bias_ih) if has_bias else None
    b2 = cpu(bias_hh) if has_bias else None
    # ③ workspace 三后端统一由 CPU 固定门控公式重建（逐位一致）：消除各后端
    #    前向实现差异（NPU composite 逐算子 fp16 舍入 vs CUDA 融合 kernel fp32
    #    中间域单次舍入）经 ws 传播进反向链——反向因此成为同输入纯 kernel 比对
    #    （C3 隔离已证 NPU/CUDA 误差统计逐位一致）。
    _, ws = _gate_ws_hy(gi0, gh0, cpu(hx), b1, b2)
    if is_cpu:
        # CPU golden：融合段全公式（CPU 无融合 kernel）
        gg0, gg1, ghx, db1, db2 = _fused_backward_cpu(cpu(grad_hy), ws, has_bias)
    else:
        go = grad_hy.detach().to(dev)
        gg0, gg1, ghx, db1, db2 = _FUSED_BWD(go, ws.to(dev), has_bias)
        empty = torch.zeros(0, dtype=go.dtype, device=dev)
        db1 = db1 if db1 is not None else empty
        db2 = db2 if db2 is not None else torch.zeros(0, dtype=go.dtype, device=dev)
        gg0, gg1, ghx, db1, db2 = (t.detach() for t in (gg0, gg1, ghx, db1, db2))
    # ⑤ 反向 linear 固定 CPU
    dx = torch.mm(gg0.to("cpu"), cpu(weight_ih))
    dwi = torch.mm(gg0.to("cpu").t(), cpu(input))
    dwh = torch.mm(gg1.to("cpu").t(), cpu(hx))
    outs = [gg0, gg1, ghx]
    if has_bias:
        outs += [db1, db2]
    outs += [dx, dwi, dwh]
    return tuple(outs)


def _golden(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=None, **kwargs):
    """CPU 参考真值：同款链路（linear CPU + 融合公式 + 反向 linear CPU）。"""
    return gru_cell_backward(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy,
                             has_bias=has_bias)


class ThnnGruCellBwdE2ETestSpec:
    """E2E 测试规范（linear 固定 CPU 消除平台 GEMM 变量；cross_check L2）。"""

    golden = staticmethod(_golden)

    # 三方竞品标杆 = 同一链路在 GPU 上执行（字符串声明；融合段为竞品 CUDA kernel）。
    third_party = {"torch": "thnn_gru_bwd_e2e.gru_cell_backward"}

    # 精度标准：torch 接口通路 cross_check L2（2026-11-16 用户裁定不降档；
    # 平台 GEMM 变量经 linear-CPU 固定消除）。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L2"},
        "float16": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }
