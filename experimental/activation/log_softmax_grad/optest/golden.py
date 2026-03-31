"""
LogSoftmaxGrad预期函数
公式: grad_x = grad - exp(x) * sum(grad, axis)
"""
import numpy as np

def log_softmax_grad(grad, x, axis):
    """
    LogSoftmaxGrad CPU参考实现

    Args:
        grad: 上游梯度
        x: logsoftmax前向输出
        axis: 归约轴 (可能是list或int)

    Returns:
        grad_x: 对输入的梯度
    """
    # axis可能是list，需要取第一个元素
    if isinstance(axis, list):
        axis = axis[0]

    # 计算exp(x) = softmax输出
    exp_x = np.exp(x)

    # 计算sum(grad, axis)
    sum_grad = np.sum(grad, axis=axis, keepdims=True)

    # grad_x = grad - exp(x) * sum(grad)
    grad_x = grad - exp_x * sum_grad

    return [grad_x]