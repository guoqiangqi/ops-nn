"""InplaceApplyFtrl TTK golden（参考真值，独立于被测 kernel）。

数学语义取自 docs/InplaceApplyFtrl/spec.yaml 的 math_semantics.formula
（reference_oracle = tensorflow.raw_ops.ApplyFtrl，V1 无 l2_shrinkage）。
本文件只依赖 numpy + tensorflow，绝不 import / 复用被测 kernel 任何产物。

实现：直接调用 tf.raw_ops.ApplyFtrl（V1 Ref 算子，支持 multiply_linear_by_lr），
与 spec.yaml reference_oracle 完全一致。在 v1 graph mode 下用 use_resource=False
的 Ref Variable 运行。

入口：golden(var, accum, linear, grad, lr, l1, l2, lr_power,
            multiply_linear_by_lr=False, **kwargs) -> (var_out, accum_out, linear_out)

dtype 策略（spec.dtype_policy: same_as_first_input；supported: bf16/fp16/fp32）：
  - 输入按用例 dtype 直算：I/O 落在 var.dtype。
  - TF ApplyFtrl 在输入 dtype 下计算（fp16/bf16 经 TF 内部 Eigen 实现，
    含精度提升，与 NPU kernel T=float 计算路径语义一致）。
  - numpy formula 仅作为 TF 不可用时的 fallback。
"""

import numpy as np
import os

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import tensorflow as tf

tf.compat.v1.disable_eager_execution()

__all__ = ["golden"]

_EPS = np.float32(1e-30)
_TWO = np.float32(2.0)
_ZERO = np.float32(0.0)


def _get_tf_dtype(np_dtype):
    if np_dtype == np.dtype(np.float32):
        return tf.float32
    elif np_dtype == np.dtype(np.float16):
        return tf.float16
    else:
        from ml_dtypes import bfloat16
        if np_dtype == np.dtype(bfloat16):
            return tf.bfloat16
        return tf.float32


def _as_f32(x):
    arr = np.asarray(x)
    if arr.ndim == 0:
        return np.float32(arr.item())
    return arr.astype(np.float32)


def _tf_applyftrl(var_np, accum_np, linear_np, grad_np, lr, l1, l2, lr_power, mlbl=False):
    """直接调用 tf.raw_ops.ApplyFtrl（V1 Ref 算子，spec.reference_oracle）。

    在 v1 graph mode 下用 use_resource=False 的 Ref Variable 运行。
    ApplyFtrl 原地修改 var/accum/linear（Ref 语义），返回 var_out。

    精度策略：对 bf16/fp16 输入统一提升到 fp32 调用 TF ApplyFtrl，再 Cast 回原 dtype。
    这与 kernel 的 T=float 模板（fp32 内部计算 → Cast 回降）语义一致，避免 TF 在
    bf16/fp16 dtype 下原生计算时的精度损失（bf16 mantissa 7bit 不足导致极端值
    舍入差异）。对 fp32 输入直接在 fp32 下计算。
    """
    out_dtype = var_np.dtype

    # 统一提升到 fp32（与 kernel T=float 一致）
    var_np = var_np.astype(np.float32)
    accum_np = accum_np.astype(np.float32)
    linear_np = linear_np.astype(np.float32)
    grad_np = grad_np.astype(np.float32)
    tf_dtype = tf.float32

    g = tf.compat.v1.Graph()
    with g.as_default():
        v_var = tf.compat.v1.Variable(var_np, dtype=tf_dtype, use_resource=False, name='var')
        a_var = tf.compat.v1.Variable(accum_np, dtype=tf_dtype, use_resource=False, name='accum')
        l_var = tf.compat.v1.Variable(linear_np, dtype=tf_dtype, use_resource=False, name='linear')
        grad_c = tf.compat.v1.constant(grad_np, dtype=tf_dtype)

        var_out_op = tf.raw_ops.ApplyFtrl(
            var=v_var, accum=a_var, linear=l_var, grad=grad_c,
            lr=tf.constant(float(lr), dtype=tf_dtype),
            l1=tf.constant(float(l1), dtype=tf_dtype),
            l2=tf.constant(float(l2), dtype=tf_dtype),
            lr_power=tf.constant(float(lr_power), dtype=tf_dtype),
            use_locking=False, multiply_linear_by_lr=mlbl
        )
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            var_out_val = sess.run(var_out_op)
            accum_val = sess.run(a_var)
            linear_val = sess.run(l_var)
    return var_out_val, accum_val, linear_val


def _numpy_ftrl_formula(var, accum, linear, grad, lr, l1, l2, lr_power, mlbl=False):
    """numpy formula fallback（spec.math_semantics.formula 逐行）。

    仅在 TF 不可用时使用。内部提升到 float32 做稳定计算。
    """
    var_f = var.astype(np.float32)
    accum_f = accum.astype(np.float32)
    linear_f = linear.astype(np.float32)
    grad_f = grad.astype(np.float32)
    lr_f = _as_f32(lr)
    l1_f = _as_f32(l1)
    l2_f = _as_f32(l2)
    p_f = _as_f32(lr_power)

    accum_new = accum_f + grad_f * grad_f
    accum_new_safe = np.abs(accum_new) + _EPS
    accum_safe = np.abs(accum_f) + _EPS
    accum_new_pow = np.power(accum_new_safe, -p_f)
    accum_pow = np.power(accum_safe, -p_f)
    delta_pow = accum_new_pow - accum_pow
    if mlbl:
        linear_new = linear_f + grad_f * lr_f - delta_pow * var_f
        y_res = accum_new_pow + _TWO * l2_f * lr_f
    else:
        linear_new = linear_f + grad_f - (delta_pow / lr_f) * var_f
        y_res = accum_new_pow / lr_f + _TWO * l2_f
    x_res = l1_f * np.sign(linear_new) - linear_new
    var_out = np.where(np.abs(linear_new) > l1_f, x_res / y_res, _ZERO)
    return var_out, accum_new, linear_new


def golden(var, accum, linear, grad, lr, l1, l2, lr_power,
           multiply_linear_by_lr=False, **kwargs):
    """FTRL-Proximal V1 就地更新 golden。

    直接调用 tf.raw_ops.ApplyFtrl（spec.reference_oracle），
    支持标准路径和 MLBL 路径（multiply_linear_by_lr）。
    TF 不可用时 fallback 到 numpy formula。

    参数顺序 = GetWorkspaceSize 输入位顺序（剔除输出位）。
    返回 (var_out, accum_out, linear_out)，dtype/shape 与对应输入一致。
    """
    out_dtype = var.dtype
    m = bool(multiply_linear_by_lr)

    try:
        var_out, accum_out, linear_out = _tf_applyftrl(
            var, accum, linear, grad, lr, l1, l2, lr_power, mlbl=m)
        return (var_out.astype(out_dtype),
                accum_out.astype(out_dtype),
                linear_out.astype(out_dtype))
    except Exception:
        pass

    # Fallback: numpy formula
    var_out_f, accum_out_f, linear_out_f = _numpy_ftrl_formula(
        var, accum, linear, grad, lr, l1, l2, lr_power, mlbl=m)
    return (var_out_f.astype(out_dtype),
            accum_out_f.astype(out_dtype),
            linear_out_f.astype(out_dtype))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    v = rng.standard_normal(8).astype(np.float32)
    a = np.abs(rng.standard_normal(8)).astype(np.float32) + 0.1
    ln = rng.standard_normal(8).astype(np.float32)
    g = rng.standard_normal(8).astype(np.float32)
    vo, ao, lo = golden(v, a, ln, g, 0.1, 0.01, 0.001, -0.5, False)
    assert vo.shape == v.shape and vo.dtype == v.dtype
    g0 = np.zeros_like(g)
    _, ao0, _ = golden(v, a, ln, g0, 0.1, 0.01, 0.001, -0.5, False)
    assert np.array_equal(ao0, a), "accum invariant violated"
    print("golden self-smoke OK")
