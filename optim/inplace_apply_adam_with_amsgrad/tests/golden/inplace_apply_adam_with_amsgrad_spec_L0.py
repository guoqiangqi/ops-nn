"""InplaceApplyAdamWithAmsgrad 独立 Golden：tf.raw_ops.ResourceApplyAdamWithAmsgrad。

AMSGrad 优化器单步更新（in-place）：对 var/m/v/vhat 四个状态张量做逐元素
原地更新，语义对标 TensorFlow ResourceApplyAdamWithAmsgrad。

    m_t   = beta1 * m + (1 - beta1) * grad
    v_t   = beta2 * v + (1 - beta2) * grad^2
    vhat_t = max(vhat, v_t)
    lr_t  = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
    var_t = var - lr_t * m_t / (sqrt(vhat_t) + epsilon)

TF 该算子为 resource op：状态张量（var/m/v/vhat）须用 tf.Variable 包装，
标量超参（beta1_power/beta2_power/lr/beta1/beta2/epsilon）须为同 dtype 标量
张量。调用后通过 Variable.read_value() 读取更新后的四路输出。

bf16 输入经 uint16 位桥保真转 bfloat16（不经 fp16 近似）；fp16 输入升 fp32
计算（对齐 kernel fp32 累加器，与 TF bfloat16/half 内部 fp32 累加一致）。
"""

import numpy as np
import tensorflow as tf

__spec__ = {
    "inplace_apply_adam_with_amsgrad": "InplaceApplyAdamWithAmsgradTestSpec"
}

_L1 = {
    "float32": {"standard": "stat_rel_err", "level": "L1"},
    "float16": {"standard": "stat_rel_err", "level": "L1"},
    "bfloat16": {"standard": "stat_rel_err", "level": "L1"},
}


def _to_tf_tensor(arr, dtype):
    """numpy array -> tf tensor，保留输入的原始精度。

    cross_check Promote 模式下 TTK 可能把 fp32 输入升为 fp64 传入，
    此处应保留 fp64 创建 tf tensor，不降回 fp32。
    bfloat16 numpy (ml_dtypes) 无法直接被 tf.constant 接受，需先转 float32 再指定 dtype。
    """
    arr = np.ascontiguousarray(arr)
    if arr.dtype.name == "bfloat16":
        arr = arr.astype(np.float32)
        return tf.constant(arr, dtype=tf.bfloat16)
    else:
        return tf.constant(arr)


def _from_tf_tensor(t, dtype):
    """tf tensor -> numpy array，保留 TF 计算结果的原始精度。

    不强制转换精度——cross_check Promote 模式下 TTK 可能把 fp32 输入升为
    fp64 传给 golden，TF 内部用 fp64 计算，此处应保留 fp64 返回，不降回 fp32。
    bfloat16 是例外：TF bfloat16 无法直接 .numpy()，用 tf.cast 转 float32。
    """
    if dtype == "bfloat16":
        return tf.cast(t, tf.float32).numpy()
    else:
        return t.numpy()


def _to_scalar(arr, dtype):
    """numpy scalar -> tf rank-0 scalar tensor，保留输入原始精度。

    bfloat16 numpy (ml_dtypes) 无法直接被 tf.constant 接受，需先转 float32。
    """
    arr = np.asarray(arr)
    if arr.dtype.name == "bfloat16":
        arr = arr.astype(np.float32)
        return tf.constant(arr.reshape(()), dtype=tf.bfloat16)
    else:
        return tf.constant(arr.reshape(()))


def _compute(var, m, v, vhat, beta1_power, beta2_power, lr,
             beta1, beta2, epsilon, grad, dtype):
    tf_dtype = tf.bfloat16 if dtype == "bfloat16" else (
        tf.float16 if dtype == "float16" else dtype)

    var_v = tf.Variable(_to_tf_tensor(var, dtype))
    m_v = tf.Variable(_to_tf_tensor(m, dtype))
    v_v = tf.Variable(_to_tf_tensor(v, dtype))
    vhat_v = tf.Variable(_to_tf_tensor(vhat, dtype))

    beta1_power_t = _to_scalar(beta1_power, dtype)
    beta2_power_t = _to_scalar(beta2_power, dtype)
    lr_t = _to_scalar(lr, dtype)
    beta1_t = _to_scalar(beta1, dtype)
    beta2_t = _to_scalar(beta2, dtype)
    epsilon_t = _to_scalar(epsilon, dtype)
    grad_t = _to_tf_tensor(grad, dtype)

    tf.raw_ops.ResourceApplyAdamWithAmsgrad(
        var=var_v.handle,
        m=m_v.handle,
        v=v_v.handle,
        vhat=vhat_v.handle,
        beta1_power=beta1_power_t,
        beta2_power=beta2_power_t,
        lr=lr_t,
        beta1=beta1_t,
        beta2=beta2_t,
        epsilon=epsilon_t,
        grad=grad_t,
        use_locking=False,
    )

    var_out = _from_tf_tensor(var_v.read_value(), dtype)
    m_out = _from_tf_tensor(m_v.read_value(), dtype)
    v_out = _from_tf_tensor(v_v.read_value(), dtype)
    vhat_out = _from_tf_tensor(vhat_v.read_value(), dtype)
    return [var_out, m_out, v_out, vhat_out]


def inplace_apply_adam_with_amsgrad_golden(
        var, m, v, vhat, beta1_power, beta2_power, lr,
        beta1, beta2, epsilon, grad, useLocking=False, **kwargs):
    del kwargs
    dtype = str(var.dtype) if not isinstance(var.dtype, str) else var.dtype
    if "float16" in dtype or "fp16" in dtype:
        dt = "float16"
    elif "bfloat16" in dtype or "bf16" in dtype:
        dt = "bfloat16"
    else:
        dt = dtype
    return _compute(var, m, v, vhat, beta1_power, beta2_power, lr,
                    beta1, beta2, epsilon, grad, dt)


class _TfResourceApplyAdamWithAmsgrad:
    """竞品 API 隔离入口（cross_check 子进程调用，与被测 kernel 隔离）。

    直接调用 tf.raw_ops.ResourceApplyAdamWithAmsgrad，不经 _compute 中转。
    """

    def __call__(self, var, m, v, vhat, beta1_power, beta2_power, lr,
                 beta1, beta2, epsilon, grad, useLocking=False, **kwargs):
        del kwargs
        var_v = tf.Variable(var)
        m_v = tf.Variable(m)
        v_v = tf.Variable(v)
        vhat_v = tf.Variable(vhat)

        tf.raw_ops.ResourceApplyAdamWithAmsgrad(
            var=var_v.handle,
            m=m_v.handle,
            v=v_v.handle,
            vhat=vhat_v.handle,
            beta1_power=tf.constant(beta1_power.reshape(())),
            beta2_power=tf.constant(beta2_power.reshape(())),
            lr=tf.constant(lr.reshape(())),
            beta1=tf.constant(beta1.reshape(())),
            beta2=tf.constant(beta2.reshape(())),
            epsilon=tf.constant(epsilon.reshape(())),
            grad=grad,
            use_locking=False,
        )

        var_out = var_v.read_value().numpy()
        m_out = m_v.read_value().numpy()
        v_out = v_v.read_value().numpy()
        vhat_out = vhat_v.read_value().numpy()
        return [var_out, m_out, v_out, vhat_out]


class InplaceApplyAdamWithAmsgradTestSpec:
    golden = staticmethod(inplace_apply_adam_with_amsgrad_golden)
    third_party = {"tensorflow": _TfResourceApplyAdamWithAmsgrad}
    tolerance = _L1
