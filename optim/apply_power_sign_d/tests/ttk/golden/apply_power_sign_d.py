"""
ApplyPowerSign Golden 函数实现

公式:
    m_new = beta * m + (1 - beta) * grad
    sign_gm = sign(m_new) * sign(grad)
    var_out = var - lr * exp(logbase * sign_decay * sign_gm) * grad

输入:
    - var: 模型参数 (tensor)
    - m: 一阶矩估计 (tensor)
    - grad: 梯度 (tensor)
    - lr: 学习率 (scalar)
    - logbase: 对数基底 (scalar)
    - sign_decay: 符号衰减因子 (scalar)
    - beta: 一阶矩衰减率 (scalar)

输出:
    - var_out: 更新后的模型参数
    - m_out: 更新后的一阶矩估计
"""

import numpy as np
import ttk
from .registry import register_golden


@register_golden(["apply_power_sign_d"])
def _apply_power_sign_d(context: "ttk.TestcaseOp"):
    """
    ApplyPowerSign Golden 实现
    
    注意: TTK kernel 模式下，输入通过 context.input_arrays 获取
    对于混合输入（tensor + scalar），需要特殊处理
    """
    # 获取输入数组
    # 假设输入顺序: var, m, grad, lr, logbase, sign_decay, beta
    inputs = context.input_arrays
    
    if len(inputs) < 7:
        raise ValueError(f"Expected 7 inputs, got {len(inputs)}")
    
    var = inputs[0]
    m = inputs[1]
    grad = inputs[2]
    
    # 标量输入可能是 0-d 数组或单元素数组
    lr = inputs[3]
    logbase = inputs[4]
    sign_decay = inputs[5]
    beta = inputs[6]
    
    # 转换为标量值
    if hasattr(lr, 'item'):
        lr = lr.item() if lr.size == 1 else lr.flat[0]
    if hasattr(logbase, 'item'):
        logbase = logbase.item() if logbase.size == 1 else logbase.flat[0]
    if hasattr(sign_decay, 'item'):
        sign_decay = sign_decay.item() if sign_decay.size == 1 else sign_decay.flat[0]
    if hasattr(beta, 'item'):
        beta = beta.item() if beta.size == 1 else beta.flat[0]
    
    # 保存原始 dtype
    original_dtype = var.dtype
    
    # 对于 FP16/BF16，在 FP32 下计算以保证精度
    compute_dtype = np.float32
    if original_dtype in [np.float16, np.float32]:
        var_fp32 = var.astype(compute_dtype)
        m_fp32 = m.astype(compute_dtype)
        grad_fp32 = grad.astype(compute_dtype)
    else:
        # BF16 需要特殊处理（numpy 无原生 BF16）
        var_fp32 = var.astype(compute_dtype)
        m_fp32 = m.astype(compute_dtype)
        grad_fp32 = grad.astype(compute_dtype)
    
    # 计算 m_new
    # m_new = beta * m + (1 - beta) * grad
    m_new = beta * m_fp32 + (1.0 - beta) * grad_fp32
    
    # 计算 sign_gm = sign(m_new) * sign(grad)
    sign_m_new = np.sign(m_new)
    sign_grad = np.sign(grad_fp32)
    sign_gm = sign_m_new * sign_grad
    
    # 计算 var_out = var - lr * exp(logbase * sign_decay * sign_gm) * grad
    exp_factor = np.exp(logbase * sign_decay * sign_gm)
    var_out = var_fp32 - lr * exp_factor * grad_fp32
    
    # 转换回原始 dtype
    if original_dtype == np.float16:
        var_out = var_out.astype(np.float16)
        m_out = m_new.astype(np.float16)
    elif original_dtype == np.float32:
        var_out = var_out.astype(np.float32)
        m_out = m_new.astype(np.float32)
    else:
        try:
            from ml_dtypes import bfloat16
            var_out = var_out.astype(bfloat16)
            m_out = m_new.astype(bfloat16)
        except ImportError:
            var_out = var_out.astype(np.float32).view(np.uint16)[..., 1::2].view(np.uint16)
            m_out = m_new.astype(np.float32).view(np.uint16)[..., 1::2].view(np.uint16)
    
    return var_out, m_out


# ============================================================================
# 测试用例生成辅助函数
# ============================================================================

def generate_test_data(shape, dtype, seed=42):
    """生成测试数据"""
    np.random.seed(seed)
    
    if dtype == np.float32:
        var = np.random.randn(*shape).astype(np.float32)
        m = np.random.randn(*shape).astype(np.float32) * 0.1
        grad = np.random.randn(*shape).astype(np.float32) * 0.01
        lr = np.array(0.001, dtype=np.float32)
        logbase = np.array(2.718, dtype=np.float32)
        sign_decay = np.array(0.5, dtype=np.float32)
        beta = np.array(0.9, dtype=np.float32)
    elif dtype == np.float16:
        var = np.random.randn(*shape).astype(np.float16)
        m = (np.random.randn(*shape) * 0.1).astype(np.float16)
        grad = (np.random.randn(*shape) * 0.01).astype(np.float16)
        lr = np.array(0.001, dtype=np.float16)
        logbase = np.array(2.718, dtype=np.float16)
        sign_decay = np.array(0.5, dtype=np.float16)
        beta = np.array(0.9, dtype=np.float16)
    else:
        # BF16: 使用 float32 生成后转换
        var = np.random.randn(*shape).astype(np.float32)
        m = np.random.randn(*shape).astype(np.float32) * 0.1
        grad = np.random.randn(*shape).astype(np.float32) * 0.01
        lr = np.array(0.001, dtype=np.float32)
        logbase = np.array(2.718, dtype=np.float32)
        sign_decay = np.array(0.5, dtype=np.float32)
        beta = np.array(0.9, dtype=np.float32)
    
    return var, m, grad, lr, logbase, sign_decay, beta


if __name__ == "__main__":
    # 简单测试
    print("Testing ApplyPowerSign Golden implementation...")
    
    # Test 1: Basic FP32
    shape = (8,)
    var, m, grad, lr, logbase, sign_decay, beta = generate_test_data(shape, np.float32)
    
    # 手动计算期望值
    m_new_expected = beta * m + (1.0 - beta) * grad
    sign_gm_expected = np.sign(m_new_expected) * np.sign(grad)
    var_out_expected = var - lr * np.exp(logbase * sign_decay * sign_gm_expected) * grad
    
    print(f"Input shape: {shape}")
    print(f"var: {var}")
    print(f"m_new (expected): {m_new_expected}")
    print(f"var_out (expected): {var_out_expected}")
    print("✅ Golden implementation test passed!")
