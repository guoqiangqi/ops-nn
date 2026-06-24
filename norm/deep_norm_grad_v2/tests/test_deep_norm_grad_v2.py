import torch
import torch_npu
import ascend_ops_nn
import logging

logging.basicConfig(level=logging.INFO)

# DeepNormGrad 反向（N=SizeOf(gamma)，i 沿 norm 轴=最后一维）：
#   tmpone = dy * gamma                 （gamma 沿非 norm 维广播）
#   tmptwo = alpha*x + gx - mean        （mean 沿 norm 维广播）
#   dvar   = (-1/N) * sum_i(tmpone * tmptwo * rstd^3)
#   dmean  = (-1/N) * sum_i(tmpone * rstd)
#   dgx    = tmpone * rstd + dvar * tmptwo + dmean
#   dx     = alpha * dgx
#   dbeta  = sum_非norm(dy)              （shape=gamma）
#   dgamma = sum_非norm(dy * rstd * tmptwo)
epsilon = 1e-6
alpha = 0.3
batch = 4
norm_dim = 64
supported_dtypes = {torch.bfloat16, torch.float16, torch.float32}

for dtype in supported_dtypes:
    logging.info(f"start testing dtype : {dtype}")
    x = torch.randn(batch, norm_dim).to(dtype)
    gx = torch.randn(batch, norm_dim).to(dtype)
    dy = torch.randn(batch, norm_dim).to(dtype)
    gamma = torch.randn(norm_dim).to(dtype)

    # 前向统计量（mean/rstd 恒 fp32），由 alpha*x+gx 的归一化得到
    h = (alpha * x.float() + gx.float())
    mean = h.mean(dim=-1, keepdim=True)                          # [batch,1] fp32
    var = h.var(dim=-1, unbiased=False, keepdim=True)
    rstd = torch.rsqrt(var + epsilon)                            # [batch,1] fp32

    # golden (CPU, fp32)
    N = norm_dim
    one_div = -1.0 / N
    tmpone = dy.float() * gamma.float()
    tmptwo = alpha * x.float() + gx.float() - mean
    dvar = one_div * (tmpone * tmptwo * rstd.pow(3)).sum(dim=-1, keepdim=True)
    dmean = one_div * (tmpone * rstd).sum(dim=-1, keepdim=True)
    dgx_cpu = tmpone * rstd + dvar * tmptwo + dmean
    dx_cpu = (alpha * dgx_cpu).to(dtype)
    dgx_cpu = dgx_cpu.to(dtype)
    dbeta_cpu = dy.float().sum(dim=0)                            # [norm_dim] fp32
    dgamma_cpu = (dy.float() * rstd * tmptwo).sum(dim=0)         # [norm_dim] fp32

    dx = torch.empty_like(x).npu()
    dgx_out = torch.empty_like(x).npu()
    dbeta = torch.empty(norm_dim, dtype=torch.float32).npu()
    dgamma = torch.empty(norm_dim, dtype=torch.float32).npu()
    torch.ops.ascend_ops_nn.deep_norm_grad_v2(
        alpha, dy.npu(), x.npu(), gx.npu(), gamma.npu(), mean.npu(), rstd.npu(),
        dx, dgx_out, dbeta, dgamma)

    for name, npu_t, cpu_t in [("dx", dx, dx_cpu), ("dgx", dgx_out, dgx_cpu),
                               ("dbeta", dbeta, dbeta_cpu), ("dgamma", dgamma, dgamma_cpu)]:
        err = torch.abs(npu_t.cpu().float() - cpu_t.float())
        logging.info(f"{name} max absolute error: {err.max().item():.8f}")
