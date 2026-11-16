"""thnn_gru_bwd_e2e — ThnnFusedGruCellGrad E2E（框架上层接口）执行包装：torch.nn.GRUCell 训练步。

对照正向算子参考 golden（thnn_fused_gru_cell.py v2，2026-11-13 用户裁定）的 E2E 模式
（ThnnGruCellE2ETestSpec + thnn_gru_e2e.gru_cell）与仓内先例
lstm_training_e2e_golden.lstm_train：三后端同走用户真实调用链
    cell = torch.nn.GRUCell(input_size, hidden_size, bias); cell(input, hx)
    (hy * grad_hy).sum().backward()
- NPU（api_name）：nn.GRUCell → aten::gru_cell → aten::_thnn_fused_gru_cell +
  aten::_thnn_fused_gru_cell_backward（PrivateUse1，被测算子）；
- GPU（third_party）：同一函数在 CUDA 上执行——nn.GRUCell 反向内部即竞品
  CUDA 融合反向 kernel；
- CPU（golden）：同款 nn.GRUCell 同 dtype 计算（与用户真实调用完全一致，
  对齐正向参考 E2E 口径；参照 LSTM 先例亦可升 fp64，本处按用户参考取同 dtype）。
golden 文件内零直调 aten（third_party 为本模块路径的字符串声明）。

返回值（比对物，全后端一致）：(hy, dx, dhx, dw_ih, dw_hh, db_ih, db_hh)
—— 前向输出 + 六路参数/输入梯度，梯度顺序与 nn.GRUCell.parameters()/入参一致。

部署：本文件位于 tests/assets/（--plugin 目录即 sys.path，api_name 可 import）；
XPU 服务器需将本文件置于其 import 路径（三方腿按模块路径 __import__ 解析）。

TTK e2e 模式按位置把 CSV 张量映射到形参；bias 用例全给（e2e 看护用户训练路径，
no-bias 通路由 aclnn/kernel 腿与 pytest nn 套件覆盖）。
"""

import torch

__spec__ = {"thnn_gru_bwd_e2e.gru_cell_backward": "ThnnGruCellBwdE2ETestSpec"}


def gru_cell_backward(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, **kwargs):
    """GRU cell 训练步：torch._VF.gru_cell forward + (hy*grad_hy).sum() 反向。

    直接经 ``torch._VF.gru_cell``（nn.GRUCell.forward 的同一上层入口，参考
    golden v2 的三方声明同款），不构造 nn.Module——模块构造的 reset_parameters
    会走 CUDA RNG（uniform_），在 XPU 服务 forkserver 子进程中实测 SIGFPE
    （libtorch_cuda 整数除零，faulthandler 栈定位 rnn.__init__→uniform_）；
    _VF 入口无权重随机初始化、无 RNG 依赖，NPU/CPU/CUDA 三后端同一代码。
    返回 (hy, dx, dhx, dw_ih, dw_hh[, db_ih, db_hh])；**kwargs 吞框架元信息。
    """
    has_bias = bias_ih is not None or bias_hh is not None
    ts = [t.detach().clone().requires_grad_(True)
          for t in ((input, hx, weight_ih, weight_hh) + ((bias_ih, bias_hh) if has_bias else ()))]
    with torch.enable_grad():
        hy = torch._VF.gru_cell(
            ts[0], ts[1], ts[2], ts[3],
            ts[4] if has_bias else None, ts[5] if has_bias else None)
        (hy * grad_hy.to(hy.dtype)).sum().backward()
    return (hy.detach(), *[t.grad for t in ts])


def _golden(input, hx, weight_ih, weight_hh, bias_ih, bias_hh, grad_hy, **kwargs):
    """CPU 参考真值：同款 nn.GRUCell 同 dtype（与用户真实调用完全一致）。"""
    to_cpu = lambda t: None if t is None else t.detach().cpu()
    return gru_cell_backward(
        to_cpu(input), to_cpu(hx), to_cpu(weight_ih), to_cpu(weight_hh),
        to_cpu(bias_ih), to_cpu(bias_hh), to_cpu(grad_hy),
    )


class ThnnGruCellBwdE2ETestSpec:
    """E2E（nn.GRUCell 训练步）测试规范：三后端同一上层接口，cross_check L2。"""

    golden = staticmethod(_golden)

    # 三方竞品标杆 = 同一上层入口在 GPU 上的执行（字符串声明，v2 模式；零 aten）。
    third_party = {"torch": "thnn_gru_bwd_e2e.gru_cell_backward"}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L2"},
        "float16": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }
