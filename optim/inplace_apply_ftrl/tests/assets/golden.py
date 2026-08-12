"""InplaceApplyFtrl TestSpec (kernel / GEIR pathway).

FTRL-Proximal V1 就地更新，支持标准路径和 MLBL 路径（multiply_linear_by_lr）。

精度策略：
  - golden：FP16/BF16 输入在计算前统一升精度到 FP32，计算完成后降回原精度。
    升精度在所有计算之前一次性完成，不在计算过程中逐步升精度。
    计算调用 tf.raw_ops.ApplyFtrl（与 kernel 核对过的参考真值），通过子进程
    隔离避免 TF 与 CANN/NPU 同进程冲突。
  - ThirdPartyImpl：调用 TF ApplyFtrl 在原生 dtype 下计算，不做升精度操作。
"""

__spec__ = {"inplace_apply_ftrl": "InplaceApplyFtrlTestSpec"}

import os
import sys
import pickle
import subprocess
import numpy as np

_PY = sys.executable

_ENV = dict(os.environ)
_ENV.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
_ENV.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

try:
    import tensorflow as tf
    tf.compat.v1.disable_eager_execution()
except ImportError:
    tf = None


def _to_scalar(x):
    arr = np.asarray(x)
    return float(arr.item()) if arr.size == 1 else float(arr.flat[0])


def _np_to_tf_dtype(np_dtype):
    if np_dtype == np.dtype(np.float32):
        return tf.float32
    if np_dtype == np.dtype(np.float16):
        return tf.float16
    from ml_dtypes import bfloat16
    if np_dtype == np.dtype(bfloat16):
        return tf.bfloat16
    return tf.float32


_SUBPROC_SCRIPT = r'''
import sys, os, pickle, numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import tensorflow as tf; tf.compat.v1.disable_eager_execution()

def _to_scalar(x):
    arr = np.asarray(x)
    return float(arr.item()) if arr.size == 1 else float(arr.flat[0])

raw = sys.stdin.buffer.read()
args, kwargs = pickle.loads(raw)
var, accum, linear, grad, lr, l1, l2, lr_power = args
mlbl = bool(kwargs.get("multiply_linear_by_lr", False))

g = tf.compat.v1.Graph()
with g.as_default():
    v = tf.compat.v1.Variable(var, dtype=tf.float32, use_resource=False)
    a = tf.compat.v1.Variable(accum, dtype=tf.float32, use_resource=False)
    l = tf.compat.v1.Variable(linear, dtype=tf.float32, use_resource=False)
    gd = tf.compat.v1.constant(grad, dtype=tf.float32)
    var_op = tf.raw_ops.ApplyFtrl(
        var=v, accum=a, linear=l, grad=gd,
        lr=tf.constant(_to_scalar(lr), dtype=tf.float32),
        l1=tf.constant(_to_scalar(l1), dtype=tf.float32),
        l2=tf.constant(_to_scalar(l2), dtype=tf.float32),
        lr_power=tf.constant(_to_scalar(lr_power), dtype=tf.float32),
        use_locking=False, multiply_linear_by_lr=mlbl)
    init = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session() as sess:
        sess.run(init)
        var_val = sess.run(var_op)
        accum_val = sess.run(a)
        linear_val = sess.run(l)
sys.stdout.buffer.write(pickle.dumps(
    (np.asarray(var_val), np.asarray(accum_val), np.asarray(linear_val))))
sys.stdout.buffer.flush()
'''


class InplaceApplyFtrlTestSpec:
    """InplaceApplyFtrl kernel TestSpec (GEIR pathway)."""

    def golden(var, accum, linear, grad, lr, l1, l2, lr_power,
               multiply_linear_by_lr=False, **kwargs):
        """FTRL-Proximal V1 就地更新 golden。

        FP16/BF16 输入在计算前统一升精度到 FP32，计算完成后降回原精度。
        返回 [var_new, accum_new, linear_new]。
        """
        out_dtype = var.dtype

        if out_dtype != np.dtype(np.float32):
            var = var.astype(np.float32)
            accum = accum.astype(np.float32)
            linear = linear.astype(np.float32)
            grad = grad.astype(np.float32)
            lr = np.asarray(lr).astype(np.float32)
            l1 = np.asarray(l1).astype(np.float32)
            l2 = np.asarray(l2).astype(np.float32)
            lr_power = np.asarray(lr_power).astype(np.float32)

        payload = pickle.dumps(
            ((var, accum, linear, grad, lr, l1, l2, lr_power),
             {"multiply_linear_by_lr": bool(multiply_linear_by_lr)}))
        proc = subprocess.run(
            [_PY, "-c", _SUBPROC_SCRIPT],
            input=payload, capture_output=True, env=_ENV, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(
                f"golden subprocess failed (rc={proc.returncode}): "
                f"{proc.stderr.decode('utf-8', errors='replace')[-500:]}")
        var_new, accum_new, linear_new = pickle.loads(proc.stdout)

        return [var_new.astype(out_dtype),
                accum_new.astype(out_dtype),
                linear_new.astype(out_dtype)]

    class ThirdPartyImpl:
        """TF ApplyFtrl reference — computes in native dtype, no FP32 promotion."""

        def __init__(self, *, multiply_linear_by_lr=False, use_locking=False, **kwargs):
            self.mul_linear_by_lr = bool(multiply_linear_by_lr)
            self.use_locking = bool(use_locking)

        def __call__(self, var, accum, linear, grad, lr, l1, l2, lr_power, **kwargs):
            if tf is None:
                raise RuntimeError(
                    "tensorflow is required for InplaceApplyFtrl ThirdPartyImpl")

            def to_np(t):
                if hasattr(t, "numpy"):
                    try:
                        return t.numpy()
                    except (TypeError, RuntimeError):
                        pass
                if hasattr(t, "detach"):
                    t = t.detach().cpu()
                if hasattr(t, "float") and str(getattr(t, "dtype", "")) == "torch.bfloat16":
                    return t.float().numpy()
                return np.asarray(t)

            var_np = to_np(var)
            accum_np = to_np(accum)
            linear_np = to_np(linear)
            grad_np = to_np(grad)
            lr_np = to_np(lr)
            l1_np = to_np(l1)
            l2_np = to_np(l2)
            lr_power_np = to_np(lr_power)

            tf_dtype = _np_to_tf_dtype(var_np.dtype)

            feed_var = var_np.astype(np.float32) if var_np.dtype != np.dtype(np.float32) else var_np
            feed_accum = accum_np.astype(np.float32) if accum_np.dtype != np.dtype(np.float32) else accum_np
            feed_linear = linear_np.astype(np.float32) if linear_np.dtype != np.dtype(np.float32) else linear_np
            feed_grad = grad_np.astype(np.float32) if grad_np.dtype != np.dtype(np.float32) else grad_np

            g = tf.compat.v1.Graph()
            with g.as_default():
                v_var = tf.compat.v1.Variable(feed_var, dtype=tf_dtype, use_resource=False, name="var")
                a_var = tf.compat.v1.Variable(feed_accum, dtype=tf_dtype, use_resource=False, name="accum")
                l_var = tf.compat.v1.Variable(feed_linear, dtype=tf_dtype, use_resource=False, name="linear")
                grad_c = tf.compat.v1.constant(feed_grad, dtype=tf_dtype)

                var_op = tf.raw_ops.ApplyFtrl(
                    var=v_var, accum=a_var, linear=l_var, grad=grad_c,
                    lr=tf.constant(_to_scalar(lr_np), dtype=tf_dtype),
                    l1=tf.constant(_to_scalar(l1_np), dtype=tf_dtype),
                    l2=tf.constant(_to_scalar(l2_np), dtype=tf_dtype),
                    lr_power=tf.constant(_to_scalar(lr_power_np), dtype=tf_dtype),
                    use_locking=self.use_locking,
                    multiply_linear_by_lr=self.mul_linear_by_lr,
                )
                init = tf.compat.v1.global_variables_initializer()
                with tf.compat.v1.Session() as sess:
                    sess.run(init)
                    var_val = sess.run(var_op)
                    accum_val = sess.run(a_var)
                    linear_val = sess.run(l_var)

            return [np.asarray(var_val), np.asarray(accum_val), np.asarray(linear_val)]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    v = rng.standard_normal(8).astype(np.float32)
    a = np.abs(rng.standard_normal(8)).astype(np.float32) + 0.1
    ln = rng.standard_normal(8).astype(np.float32)
    g = rng.standard_normal(8).astype(np.float32)
    vo, ao, lo = InplaceApplyFtrlTestSpec.golden(v, a, ln, g, 0.1, 0.01, 0.001, -0.5, False)
    assert vo.shape == v.shape and vo.dtype == v.dtype
    g0 = np.zeros_like(g)
    _, ao0, _ = InplaceApplyFtrlTestSpec.golden(v, a, ln, g0, 0.1, 0.01, 0.001, -0.5, False)
    assert np.array_equal(ao0, a), "accum invariant violated"
    print("golden self-smoke OK")
