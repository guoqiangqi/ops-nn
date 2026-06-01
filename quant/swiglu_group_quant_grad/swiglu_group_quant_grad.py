import torch

def swiglu_group_quant_backward(grad_y, x, topk_weight=None, y_origin=None, group_index=None, clamp_value=0.0):
    """
    SwiGLU Group Quant 反向传播
    
    Args:
        grad_y: [tokens, H] 或 [B, S, H], dtype: float16/bfloat16/float32
        x: [tokens, 2H] 或 [B, S, 2H], dtype: float16/bfloat16/float32
        topk_weight: Optional[[tokens, 1] 或 [B, S, 1]], dtype: float32
        y_origin: Optional[[tokens, H] 或 [B, S, H]], dtype: float32
        group_index: Optional[[G]], dtype: int64
        clamp_value: float
    
    Returns:
        grad_x: [tokens, 2H] 或 [B, S, 2H], dtype: same as x
        grad_weight: Optional[[tokens, 1] 或 [B, S, 1]], dtype: float32
    """
    # 输入数据类型校验
    supported_dtypes = [torch.float16, torch.bfloat16, torch.float32]
    
    if grad_y.dtype not in supported_dtypes:
        raise ValueError(f"grad_y dtype must be float16/bfloat16/float32, got {grad_y.dtype}")
    if x.dtype not in supported_dtypes:
        raise ValueError(f"x dtype must be float16/bfloat16/float32, got {x.dtype}")
    
    if topk_weight is not None and topk_weight.dtype != torch.float32:
        raise ValueError(f"topk_weight dtype must be float32, got {topk_weight.dtype}")
    if y_origin is not None and y_origin.dtype not in supported_dtypes:
        raise ValueError(f"y_origin dtype must be float16/bfloat16/float32, got {y_origin.dtype}")
    if group_index is not None and group_index.dtype != torch.int64:
        raise ValueError(f"group_index dtype must be int64, got {group_index.dtype}")
    
    # 保存原始数据类型
    input_dtype = x.dtype
    
    # 为了数值稳定性，转换为 float32 进行计算
    grad_y = grad_y.float()
    x = x.float()
    if y_origin is not None:
        y_origin = y_origin.float()
    
    grad_weight = None
    
    if group_index is not None:
        trunc = int(torch.sum(group_index).item())
    
    if topk_weight is not None:
        grad_weight = torch.sum(grad_y * y_origin, dim=-1, keepdim=True)
        
        if group_index is not None:
            num_rows = grad_weight.shape[0]
            row = torch.arange(num_rows, device=grad_weight.device)
            mask = (row < trunc).unsqueeze(-1).float()
            grad_weight = grad_weight * mask
        
        grad_y0 = grad_y * topk_weight.float()
    else:
        grad_y0 = grad_y
    
    original_shape = x.shape
    x = x.reshape([-1, x.shape[-1]])
    H = x.shape[-1] // 2
    x0 = x[:, :H]
    x1 = x[:, H:]
    
    x0_truncated = x0
    x1_truncated = x1
    
    if clamp_value != 0:
        x0 = torch.clamp(x0, max=clamp_value)
        x1 = torch.clamp(x1, -clamp_value, clamp_value)
    
    sigmoid_x0 = torch.sigmoid(x0)
    silu_x0 = x0 * sigmoid_x0
    silu_grad_x0 = sigmoid_x0 * (1 + x0 * (1 - sigmoid_x0))
    
    grad_y0_flat = grad_y0.reshape([-1, H])
    grad_x0 = grad_y0_flat * x1 * silu_grad_x0
    grad_x1 = grad_y0_flat * silu_x0
    
    if clamp_value != 0:
        mask_x0 = (x0_truncated < clamp_value).float()
        mask_x1 = ((-clamp_value < x1_truncated) & (x1_truncated < clamp_value)).float()
        grad_x0 = grad_x0 * mask_x0
        grad_x1 = grad_x1 * mask_x1
    
    if group_index is not None:
        num_rows = grad_x0.shape[0]
        row = torch.arange(num_rows, device=grad_x0.device)
        mask = (row < trunc).unsqueeze(-1).float()
        grad_x0 = grad_x0 * mask
        grad_x1 = grad_x1 * mask
    
    grad_x = torch.cat([grad_x0, grad_x1], dim=-1)
    grad_x = grad_x.reshape(original_shape)
    
    # 转换回原始数据类型
    grad_x = grad_x.to(input_dtype)
    
    return grad_x, grad_weight
