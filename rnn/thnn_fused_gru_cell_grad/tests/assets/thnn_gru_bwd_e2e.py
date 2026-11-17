"""thnn_gru_bwd_e2e — ThnnFusedGruCellGrad E2E 三方比对包装（真实链路拦截版，2026-11-17 用户裁定设计）。

三腿结构（比对面 = 用户级链路梯度，非算子段内输出）：

    CPU golden: 真 nn 层链路 torch._VF.gru_cell + autograd.grad
                → (dx, dhx, dw_ih, dw_hh[, db_ih, db_hh])，零拼接、零 aten
    GPU 三方:   同一真 nn 层链路在 CUDA 上完整执行（linear 腿 CUDA gemm +
                融合段竞品 kernel，均由 autograd 自动调度）
    NPU 被测:   CPU 真实链路前向（TorchDispatchMode 拦截小算子，抓取
                r/z/n/gh_n 原张量 cat 成 workspace，零重算）
                → 融合反向按 aten 注册名调用（has_bias=False，对齐真实链路：
                bias 在 linear）→ CPU 公开算子补全链路 → 用户级梯度

ws 五段 [r|z|n|hx|gh_n] 均为 CPU 复合链路自身产出的张量对象（eager 下
autograd 保存的正是这些前向输出本身）；golden 与被测腿共享同一份数值。
链路拦截依赖 CPU 复合实现的算子序列（t/addmm/unsafe_split/sigmoid_/tanh_），
序列不符时显式报错，不静默降级。

返回（has_bias=True）: (dx, dhx, dw_ih, dw_hh, db_ih, db_hh) 6 路；
     （has_bias=False）: (dx, dhx, dw_ih, dw_hh) 4 路。
"""

import torch
from torch.utils._python_dispatch import TorchDispatchMode

__spec__ = {"thnn_gru_bwd_e2e.gru_cell_backward": "ThnnGruCellBwdE2ETestSpec"}

_FUSED_BWD = torch.ops.aten._thnn_fused_gru_cell_backward


def _capture_ws(input, hx, weight_ih, weight_hh, bias_ih, bias_hh):
    """跑一遍 CPU 复合前向，拦截小算子，抓真实 workspace 五段（零重算）。"""
    if hx.shape[-1] == 0:
        # H=0：链路张量全空（split 用 unsafe_split_with_sizes 且空视图
        # ptr/offset 退化相同，无法按位识别），ws 为 (B, 0) 纯形状
        return hx.new_empty((hx.shape[0], 0))
    st = {}

    class _Cap(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            name = str(func)
            if not (args and isinstance(args[0], torch.Tensor)):
                return out
            # 中间张量跨算子会重新包 Python 对象（is 不稳），视图一律用
            # data_ptr 匹配；复合链把 r/z 原地写进 gh 的 r/z 腿视图。
            if name.startswith("aten.t."):
                if args[0] is weight_hh:
                    st["wt_hh"] = out
            elif name.startswith("aten.addmm.") or name.startswith("aten.mm."):
                if any(a is st.get("wt_hh") for a in args if isinstance(a, torch.Tensor)):
                    st["gh"] = out
            elif name.startswith("aten.unsafe_split."):
                if args[0] is st.get("gh"):
                    st["gh_views"] = out
                    # gh_n 视图随后被 mul_ 原地改写，必须在改写前克隆
                    st["gh_n"] = out[2].clone()
            elif name.startswith("aten.sigmoid_."):
                views = st.get("gh_views")
                if views is not None:
                    # 空张量 data_ptr 同为 0，须加 storage_offset 区分腿
                    key = (args[0].data_ptr(), args[0].storage_offset())
                    if key == (views[0].data_ptr(), views[0].storage_offset()):
                        st["r"] = out.clone()
                    elif key == (views[1].data_ptr(), views[1].storage_offset()):
                        st["z"] = out.clone()
            elif name.startswith("aten.tanh_."):
                st["n"] = out.clone()
            return out

    with torch.no_grad(), _Cap():
        if bias_ih is not None and bias_ih.numel() > 0:
            torch._VF.gru_cell(input, hx, weight_ih, weight_hh, bias_ih, bias_hh)
        else:
            torch._VF.gru_cell(input, hx, weight_ih, weight_hh)
    missing = [k for k in ("r", "z", "n", "gh_n") if k not in st]
    if missing:
        raise RuntimeError(f"ws 拦截失败（CPU 复合链算子序列与预期不符）: 缺 {missing}")
    return torch.cat((st["r"], st["z"], st["n"], hx, st["gh_n"]), dim=1)


def _nn_chain_grads(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias):
    """真 nn 层链路：GRUCell 前向 + autograd 反向 → 用户级梯度（零拼接零 aten）。"""
    leaf = [t.detach().clone().requires_grad_(True)
            for t in (input, hx, weight_ih, weight_hh)]
    if has_bias:
        leaf += [bias_ih.detach().clone().requires_grad_(True),
                 bias_hh.detach().clone().requires_grad_(True)]
    y = torch._VF.gru_cell(*leaf)
    grads = torch.autograd.grad(y, leaf, grad_hy)
    return tuple(g.detach() for g in grads)


def gru_cell_backward(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy,
                      has_bias=None, **kwargs):
    """E2E 统一入口：CPU=golden 同构真 nn 链；CUDA=竞品完整真链；NPU=拦截 ws+融合反向+CPU 补全。"""
    has_bias = bool((bias_ih is not None and bias_ih.numel() > 0) or
                    (bias_hh is not None and bias_hh.numel() > 0))
    dev = weight_ih.device
    if dev.type != "npu":
        to_dev = lambda t: t.detach().to(dev)
        grads = _nn_chain_grads(to_dev(input), to_dev(hx), to_dev(weight_ih), to_dev(weight_hh),
                                to_dev(bias_ih) if has_bias else None,
                                to_dev(bias_hh) if has_bias else None,
                                to_dev(grad_hy), has_bias)
        return tuple(g.detach().cpu() for g in grads)
    cpu = lambda t: t.detach().to("cpu")
    xc, hxc, wic, whc = cpu(input), cpu(hx), cpu(weight_ih), cpu(weight_hh)
    ws = _capture_ws(xc, hxc, wic, whc,
                     cpu(bias_ih) if has_bias else None,
                     cpu(bias_hh) if has_bias else None)
    gg0, gg1, ghx = (t.detach().cpu() for t in
                     _FUSED_BWD(grad_hy.to(dev), ws.to(dev), False)[:3])
    dx = torch.mm(gg0, wic)
    dhx = ghx + torch.mm(gg1, whc)
    dwi = torch.mm(gg0.t(), xc)
    dwh = torch.mm(gg1.t(), hxc)
    outs = [dx, dhx, dwi, dwh]
    if has_bias:
        outs += [gg0.sum(0), gg1.sum(0)]
    return tuple(outs)


def _golden(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, has_bias=None, **kwargs):
    """CPU 参考真值：真 nn 层链路（GRUCell + autograd）。"""
    return gru_cell_backward(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy,
                             has_bias=has_bias)


class ThnnGruCellBwdE2ETestSpec:
    """E2E 测试规范（真实链路拦截版；cross_check L2）。"""

    golden = staticmethod(_golden)

    # 三方竞品标杆 = 同一真 nn 层链路在 GPU 上完整执行（字符串声明）。
    third_party = {"torch": "thnn_gru_bwd_e2e.gru_cell_backward"}

    # 精度标准：torch 接口通路 cross_check L2（用户裁定不降档）。
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L2"},
        "float16": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }
