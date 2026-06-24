import torch
import torch_npu
import ascend_ops_nn
import logging

logging.basicConfig(level=logging.INFO)

# out = LayerNorm(x) * (1 + scale) + shift
# LayerNorm(x) = (x - E(x)) / sqrt(Var(x) + epsilon) * weight + bias  （沿最后一维 H，总体方差）
epsilon = 1e-5
batch_size = 2
seq_len = 8
hidden_dim = 64
supported_dtypes = {torch.bfloat16, torch.float16, torch.float32}

for dtype in supported_dtypes:
    logging.info(f"start testing dtype : {dtype}")
    x = torch.randn(batch_size, seq_len, hidden_dim).to(dtype)
    weight = torch.randn(hidden_dim).to(dtype)
    bias = torch.randn(hidden_dim).to(dtype)
    scale = torch.randn(batch_size, 1, hidden_dim).to(dtype)  # 在 S 维广播
    shift = torch.randn(batch_size, 1, hidden_dim).to(dtype)
    out = torch.empty_like(x)

    # golden (CPU, fp32)
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = xf.var(dim=-1, unbiased=False, keepdim=True)
    ln = (xf - mean) / torch.sqrt(var + epsilon) * weight.float() + bias.float()
    out_cpu = (ln * (1.0 + scale.float()) + shift.float()).to(dtype)

    out_npu = out.npu()
    torch.ops.ascend_ops_nn.ada_layer_norm_v3(
        epsilon, x.npu(), weight.npu(), bias.npu(), scale.npu(), shift.npu(), out_npu)

    abs_error = torch.abs(out_npu.cpu().float() - out_cpu.float())
    rel_error = abs_error / (torch.abs(out_cpu.float()) + epsilon)
    logging.info(f"out max absolute error: {abs_error.max().item():.8f}")
    logging.info(f"out max relative error: {rel_error.max().item():.8f}")
