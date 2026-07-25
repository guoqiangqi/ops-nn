#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
TF ApplyAdadelta 子进程 worker（被 golden_plugin_inplace_apply_adadelta_tf.py 调用）。

为什么需要子进程隔离：
  TTK 的 golden 与 NPU kernel 在同一 worker 进程内执行，该进程已加载 CANN/ACL
  native 运行时。在此进程内 import + 运行 TensorFlow 会触发 native 冲突段错误
  (exit code -11)。将 TF 计算放到独立子进程执行，TF 与 ACL 运行时不共享地址空间，
  规避段错误。

调用约定：
  python3 _tf_adadelta_worker.py <in.npz> <out.npz>
  in.npz:  var, accum, au, grad（保持原始 dtype）+ lr, rho, eps（同 dtype 标量）
  out.npz: var, accum, au（保持原始 dtype）—— TF ResourceApplyAdadelta in-place 三输出
"""

import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    d = np.load(in_path)
    var = np.ascontiguousarray(d["var"])
    accum = np.ascontiguousarray(d["accum"])
    au = np.ascontiguousarray(d["au"])
    grad = np.ascontiguousarray(d["grad"])
    dtype = var.dtype
    if any(x.dtype != dtype for x in (accum, au, grad)):
        raise TypeError("var/accum/accum_update/grad must have the same dtype")
    lr = np.asarray(d["lr"], dtype=dtype).reshape(())
    rho = np.asarray(d["rho"], dtype=dtype).reshape(())
    eps = np.asarray(d["eps"], dtype=dtype).reshape(())

    import tensorflow as tf

    tf_dtype = tf.as_dtype(dtype)
    var_t = tf.Variable(var.copy(), dtype=tf_dtype)
    accum_t = tf.Variable(accum.copy(), dtype=tf_dtype)
    au_t = tf.Variable(au.copy(), dtype=tf_dtype)

    # ResourceApplyAdadelta：eager 兼容的资源变量版，语义等价 Ref 版 ApplyAdadelta。
    # 返回值只暴露 var，但内部 in-place 更新 accum/accum_update，读回三个 Variable。
    tf.raw_ops.ResourceApplyAdadelta(
        var=var_t.handle,
        accum=accum_t.handle,
        accum_update=au_t.handle,
        lr=tf.constant(lr, dtype=tf_dtype),
        rho=tf.constant(rho, dtype=tf_dtype),
        epsilon=tf.constant(eps, dtype=tf_dtype),
        grad=tf.constant(grad, dtype=tf_dtype),
        use_locking=False,
    )

    np.savez(
        out_path,
        var=np.asarray(var_t.numpy(), dtype=dtype),
        accum=np.asarray(accum_t.numpy(), dtype=dtype),
        au=np.asarray(au_t.numpy(), dtype=dtype),
    )


if __name__ == "__main__":
    main()
