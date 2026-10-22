"""InplaceApplyAdadelta 独立 Golden：raw、TensorFlow。

Adadelta 四步逐元素更新：
  accum_new        = rho * accum + (1 - rho) * grad^2
  update           = sqrt(accum_update + epsilon) / sqrt(accum_new + epsilon) * grad
  var_new          = var - lr * update
  accum_update_new = rho * accum_update + (1 - rho) * update^2

有竞品（tf.raw_ops.ResourceApplyAdadelta），按规则调竞品接口，不拼接。
Golden 的 FP16 路径先 Cast 到 FP32 完成全部计算，再 Cast 回 FP16；FP32 路径保持原 dtype。
third-party 保持 TensorFlow 原生输入 dtype，用于竞品精度与性能测试。
"""

__spec__ = {
    "inplace_apply_adadelta": "InplaceApplyAdadeltaKernelSpec"
}

_L1 = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _resource_apply_adadelta_golden(var, accum, accum_update, lr, rho, epsilon, grad):
    """按 Kernel 升精度策略计算 Golden。"""
    import tensorflow as tf

    output_dtype = tf.as_dtype(var.dtype)
    compute_dtype = tf.float32 if output_dtype == tf.float16 else output_dtype

    var_t = tf.Variable(tf.cast(var, compute_dtype), dtype=compute_dtype)
    accum_t = tf.Variable(tf.cast(accum, compute_dtype), dtype=compute_dtype)
    accum_update_t = tf.Variable(tf.cast(accum_update, compute_dtype), dtype=compute_dtype)

    tf.raw_ops.ResourceApplyAdadelta(
        var=var_t.handle,
        accum=accum_t.handle,
        accum_update=accum_update_t.handle,
        lr=tf.reshape(tf.cast(lr, compute_dtype), []),
        rho=tf.reshape(tf.cast(rho, compute_dtype), []),
        epsilon=tf.reshape(tf.cast(epsilon, compute_dtype), []),
        grad=tf.cast(grad, compute_dtype),
        use_locking=False,
    )

    return [
        tf.cast(var_t.read_value(), output_dtype),
        tf.cast(accum_t.read_value(), output_dtype),
        tf.cast(accum_update_t.read_value(), output_dtype),
    ]


def _compute(var, accum, accum_update, lr, rho, epsilon, grad):
    """兼容 NumPy/Torch 输入，返回与输入相同类型和 dtype 的三个输出。"""

    import torch
    is_torch = isinstance(var, torch.Tensor)
    if is_torch:
        var_np = var.detach().cpu().numpy()
        accum_np = accum.detach().cpu().numpy()
        accum_update_np = accum_update.detach().cpu().numpy()
        grad_np = grad.detach().cpu().numpy()
    else:
        var_np = var
        accum_np = accum
        accum_update_np = accum_update
        grad_np = grad

    lr_np = lr.detach().cpu().numpy() if isinstance(lr, torch.Tensor) else lr
    rho_np = rho.detach().cpu().numpy() if isinstance(rho, torch.Tensor) else rho
    epsilon_np = epsilon.detach().cpu().numpy() if isinstance(epsilon, torch.Tensor) else epsilon

    outputs = _resource_apply_adadelta_golden(
        var_np, accum_np, accum_update_np, lr_np, rho_np, epsilon_np, grad_np
    )
    numpy_outputs = [output.numpy().copy() for output in outputs]

    if is_torch:
        return [
            torch.from_numpy(numpy_outputs[0]).to(var.dtype),
            torch.from_numpy(numpy_outputs[1]).to(accum.dtype),
            torch.from_numpy(numpy_outputs[2]).to(accum_update.dtype),
        ]
    return numpy_outputs


def inplace_apply_adadelta_golden(var, accum, accum_update, lr, rho, epsilon, grad, **kwargs):
    del kwargs
    return _compute(var, accum, accum_update, lr, rho, epsilon, grad)


class _TensorFlowAdadelta:
    def __call__(self, **kwargs):
        """按输入原生 dtype 调用 TensorFlow 竞品，不复用 Golden 升精度路径。"""
        import tensorflow as tf

        var = kwargs.get("var")
        accum = kwargs.get("accum")
        accum_update = kwargs.get("accum_update")
        grad = kwargs.get("grad")
        dtype = var.dtype

        var_t = tf.Variable(var, dtype=dtype)
        accum_t = tf.Variable(accum, dtype=dtype)
        accum_update_t = tf.Variable(accum_update, dtype=dtype)

        tf.raw_ops.ResourceApplyAdadelta(
            var=var_t.handle,
            accum=accum_t.handle,
            accum_update=accum_update_t.handle,
            lr=tf.cast(tf.reshape(kwargs.get("lr"), []), dtype),
            rho=tf.cast(tf.reshape(kwargs.get("rho"), []), dtype),
            epsilon=tf.cast(tf.reshape(kwargs.get("epsilon"), []), dtype),
            grad=tf.cast(grad, dtype),
            use_locking=False,
        )
        return [var_t.read_value(), accum_t.read_value(), accum_update_t.read_value()]


class InplaceApplyAdadeltaKernelSpec:
    golden = staticmethod(inplace_apply_adadelta_golden)
    third_party = {
        "tf": _TensorFlowAdadelta,
    }
    tolerance = _L1
