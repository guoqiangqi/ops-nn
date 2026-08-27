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

仅支持 GEIR（e2e）通路测试，不支持 aclnn 通路。
"""

import numpy as np

__spec__ = {
    "aclnnInplaceApplyAdamWithAmsgrad": "InplaceApplyAdamWithAmsgradTestSpec",
    "InplaceApplyAdamWithAmsgrad": "InplaceApplyAdamWithAmsgradTestSpec",
    "inplace_apply_adam_with_amsgrad": "InplaceApplyAdamWithAmsgradTestSpec",
}

_L1 = {
    "float32": {"standard": "stat_rel_err", "level": "L1"},
    "float16": {"standard": "stat_rel_err", "level": "L1"},
    "bfloat16": {"standard": "stat_rel_err", "level": "L1"},
}


def _to_tf_tensor(arr, dtype):
    """numpy array -> tf tensor of specified dtype."""
    tf = __import__("tensorflow")
    if dtype == "bfloat16":
        return tf.constant(np.ascontiguousarray(arr).astype(np.float32), dtype=tf.bfloat16)
    elif dtype == "float16":
        return tf.constant(np.ascontiguousarray(arr).astype(np.float16))
    else:
        return tf.constant(np.ascontiguousarray(arr).astype(np.float32))


def _from_tf_tensor(t, dtype):
    """tf tensor -> numpy array of specified dtype.

    bf16 直接返回 ml_dtypes.bfloat16 numpy（与 NPU 输出 dtype 一致，
    TTK __normalize_goldens 会统一 bfloat16 类型后比对）。
    """
    if dtype == "bfloat16":
        import ml_dtypes
        return t.numpy().astype(ml_dtypes.bfloat16)
    elif dtype == "float16":
        return t.numpy().astype(np.float16)
    else:
        return t.numpy().astype(np.float32)


def _to_scalar(arr, dtype):
    """numpy scalar array -> tf rank-0 scalar tensor of specified dtype."""
    tf = __import__("tensorflow")
    if dtype == "bfloat16":
        return tf.constant(np.asarray(arr).astype(np.float32).reshape(()), dtype=tf.bfloat16)
    elif dtype == "float16":
        return tf.constant(np.asarray(arr).astype(np.float16).reshape(()))
    else:
        return tf.constant(np.asarray(arr).astype(np.float32).reshape(()))


def _compute(var, m, v, vhat, beta1_power, beta2_power, lr,
             beta1, beta2, epsilon, grad, dtype):
    """numpy 入参转 tf resource op 计算，返回四路输出的 numpy list。"""
    tf = __import__("tensorflow")
    tf_dtype = tf.bfloat16 if dtype == "bfloat16" else (
        tf.float16 if dtype == "float16" else tf.float32)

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
    if "float32" in dtype or "fp32" in dtype:
        dt = "float32"
    elif "float16" in dtype or "fp16" in dtype:
        dt = "float16"
    elif "bfloat16" in dtype or "bf16" in dtype:
        dt = "bfloat16"
    else:
        dt = "float32"
    return _compute(var, m, v, vhat, beta1_power, beta2_power, lr,
                    beta1, beta2, epsilon, grad, dt)


class _TfResourceApplyAdamWithAmsgrad:
    """竞品 API 隔离入口（cross_check 子进程调用，与被测 kernel 隔离）。"""

    def __call__(self, var, m, v, vhat, beta1_power, beta2_power, lr,
                 beta1, beta2, epsilon, grad, useLocking=False, **kwargs):
        del kwargs
        dtype = str(var.dtype) if not isinstance(var.dtype, str) else var.dtype
        if "float32" in dtype or "fp32" in dtype:
            dt = "float32"
        elif "float16" in dtype or "fp16" in dtype:
            dt = "float16"
        elif "bfloat16" in dtype or "bf16" in dtype:
            dt = "bfloat16"
        else:
            dt = "float32"
        return _compute(var, m, v, vhat, beta1_power, beta2_power, lr,
                        beta1, beta2, epsilon, grad, dt)


class InplaceApplyAdamWithAmsgradTestSpec:
    third_party = {"tensorflow": _TfResourceApplyAdamWithAmsgrad}
    tolerance = _L1


# ---- TTK e2e __golden__ 包装（子进程隔离，解决 CANN+TF 共存 SIGSEGV） ----
# TTK e2e worker 进程已加载 torch_npu（触发 NPU runtime 初始化），同进程内
# 调 TF resource op 必 SIGSEGV。解法：__golden__ 包装把 golden 调用转发到
# 全新 exec 的子进程（不继承父进程已 dlopen 的 CANN 库），TF 在子进程内
# 独立运行。golden 逻辑不变。
import os as _os, sys as _sys, pickle as _pkl, subprocess as _sp, threading as _th
import inspect as _inspect

_sig_golden = _inspect.signature(inplace_apply_adam_with_amsgrad_golden)
_accepts_kwargs_golden = any(p.kind == p.VAR_KEYWORD for p in _sig_golden.parameters.values())
_OUTPUT_IDX = frozenset()  # in-place：输出即输入，不剔除任何位


def _arr_pack(a):
    a = np.asarray(a)
    if a.dtype.name == "bfloat16":
        return (a.view(np.int16).tobytes(), "bfloat16", a.shape)
    return (a.tobytes(), a.dtype.name, a.shape)


def _arr_unpack(blob):
    data, dtname, shape = blob
    if dtname == "bfloat16":
        import ml_dtypes
        return np.frombuffer(data, np.int16).astype(np.int16).reshape(shape).view(ml_dtypes.bfloat16)
    return np.frombuffer(data, np.dtype(dtname)).reshape(shape).copy()


def _to_np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu()
            if x.dtype == torch.bfloat16:
                import ml_dtypes
                return x.contiguous().view(torch.int16).numpy().view(ml_dtypes.bfloat16)
            return x.numpy()
    except ImportError:
        pass
    return x


def _to_torch(x):
    import torch
    if isinstance(x, torch.Tensor):
        return x
    x = np.asarray(x)
    if x.dtype.name == "bfloat16":
        return torch.from_numpy(x.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(x)


def _norm_attr(v):
    if isinstance(v, np.ndarray):
        return v.item() if v.size == 1 else v
    return v


_CHILD_SRC = r'''
import pickle as _pkl, sys as _sys, importlib.util as _ilu, numpy as _np
_in = getattr(_sys.stdin, "buffer", None) or _sys.stdin
_out = getattr(_sys.stdout, "buffer", None) or _sys.stdout
_cfg = _pkl.load(_in)
_spec = _ilu.spec_from_file_location("_g", _cfg["path"])
_g = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_g)
_fn = getattr(_g, _cfg["fn"])
def _unpack(b):
    if b is None: return None
    if isinstance(b, tuple) and len(b) == 3 and isinstance(b[0], (bytes, bytearray)):
        data, dtname, shape = b
        if dtname == "bfloat16":
            import ml_dtypes
            return _np.frombuffer(data, _np.int16).astype(_np.int16).reshape(shape).view(ml_dtypes.bfloat16)
        return _np.frombuffer(data, _np.dtype(dtname)).reshape(shape).copy()
    return b
while True:
    try:
        req = _pkl.load(_in)
    except (EOFError, BrokenPipeError):
        break
    if req is None:
        break
    try:
        args = [_unpack(a) for a in req["args"]]
        out = _fn(*args, **req["kwargs"])
        if not isinstance(out, (tuple, list)):
            out = [out]
        packed = []
        for o in out:
            o = _np.asarray(o)
            if o.dtype.name == "bfloat16":
                packed.append((o.view(_np.int16).tobytes(), "bfloat16", o.shape))
            else:
                packed.append((o.tobytes(), o.dtype.name, o.shape))
        _pkl.dump(("OK", packed), _out)
    except Exception:
        import traceback as _tb
        _pkl.dump(("ERR", _tb.format_exc()), _out)
    _out.flush()
'''

_lock = _th.Lock()
_proc = None


def _get_proc():
    global _proc
    if _proc is None or _proc.poll() is not None:
        env = dict(_os.environ)
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        _proc = _sp.Popen([_sys.executable, "-c", _CHILD_SRC],
                          stdin=_sp.PIPE, stdout=_sp.PIPE, env=env)
        _pkl.dump({"path": __file__, "fn": "inplace_apply_adam_with_amsgrad_golden"}, _proc.stdin)
        _proc.stdin.flush()
    return _proc


def _golden_wrap(*positions, **kwargs):
    inputs = [p for i, p in enumerate(positions) if i not in _OUTPUT_IDX]
    np_ins = [_to_np(t) for t in inputs]
    call_kwargs = kwargs if _accepts_kwargs_golden else {k: v for k, v in kwargs.items() if k in _sig_golden.parameters}
    call_kwargs = {k: _norm_attr(v) for k, v in call_kwargs.items()}
    packed_args = [_arr_pack(a) if isinstance(a, np.ndarray) else a for a in np_ins]
    with _lock:
        proc = _get_proc()
        _pkl.dump({"args": packed_args, "kwargs": call_kwargs}, proc.stdin)
        proc.stdin.flush()
        status, payload = _pkl.load(proc.stdout)
    if status == "ERR":
        raise RuntimeError("golden subprocess failed:\n" + payload)
    # 返回 numpy array（而非 torch tensor），让 TTK __normalize_goldens 正常处理 bf16
    return tuple(_arr_unpack(b) for b in payload)


__golden__ = {
    "kernel": {"InplaceApplyAdamWithAmsgrad": "_golden_wrap", "inplace_apply_adam_with_amsgrad": "_golden_wrap"},
    "geir": {"InplaceApplyAdamWithAmsgrad": "_golden_wrap", "inplace_apply_adam_with_amsgrad": "_golden_wrap"},
    "e2e": {"InplaceApplyAdamWithAmsgrad": "_golden_wrap"},
    "aclnn": {"aclnnInplaceApplyAdamWithAmsgrad": "_golden_wrap"},
}
