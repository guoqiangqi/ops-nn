import torch
import torch_npu
import ascend_ops_nn
import logging

logging.basicConfig(level=logging.INFO)

# GemmaRmsNorm(x_i) = (1 / Rms(x)) * x_i * (1 + gamma_i)
# Rms(x) = sqrt((1/n) * sum_i x_i^2 + epsilon)
epsilon = 1e-6
batch_size = 4
hidden_dim = 64
supported_dtypes = {torch.bfloat16, torch.float16, torch.float32}

for dtype in supported_dtypes:
    logging.info(f"start testing dtype : {dtype}")
    x = torch.randn(batch_size, hidden_dim).to(dtype)
    gamma = torch.randn(hidden_dim).to(dtype)
    y = torch.empty_like(x)
    rstd = torch.empty(batch_size, 1, dtype=torch.float32)

    # golden (CPU, fp32 累加)
    x_fp32 = x.float()
    mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    rstd_cpu = torch.rsqrt(mean_square + epsilon)
    y_cpu = (x_fp32 * rstd_cpu * (1.0 + gamma.float())).to(dtype)

    x_npu = x.npu()
    gamma_npu = gamma.npu()
    y_npu = y.npu()
    rstd_npu = rstd.npu()
    torch.ops.ascend_ops_nn.gemma_rms_norm_v2(epsilon, x_npu, gamma_npu, y_npu, rstd_npu)

    abs_error = torch.abs(y_npu.cpu().float() - y_cpu.float())
    rel_error = abs_error / (torch.abs(y_cpu.float()) + epsilon)
    logging.info(f"y max absolute error: {abs_error.max().item():.8f}")
    logging.info(f"y max relative error: {rel_error.max().item():.8f}")
    rstd_err = torch.abs(rstd_npu.cpu() - rstd_cpu)
    logging.info(f"rstd max absolute error: {rstd_err.max().item():.8f}")
