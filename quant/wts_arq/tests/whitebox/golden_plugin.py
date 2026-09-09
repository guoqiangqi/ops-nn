# -*- coding: utf-8 -*-
"""golden_plugin.py -- wts_arq TTK kernel 模式 golden 函数（自生成）。

编写依据：算子 README.md 计算公式节 + op_kernel/arch35/wts_arq_kernel.h（同源语义）：

  范围修正（必须先做）: w_min = min(w_min, 0), w_max = max(w_max, 0)
  offset_flag=false（默认，非对称 abs-max）:
      scale = max(|w_min|/128, w_max/127)
  offset_flag=true（对称带偏移）:
      scale = w_max/255 - w_min/255 （先除后减）
      offset = -rint(w_min/scale) - 128
  除零保护: scale < 1.1920929e-07 (float32 eps) -> scale = 1.0
  伪量化:  q = clamp(rint(w/scale) [+ offset], -128, 127) [- offset]
  反量化:  y = q * scale

rint 为 round-to-nearest half-to-even（kernel CAST_RINT），与 np.rint 一致。
w_min/w_max 与 w 同 rank、每维 1 或等于 w 对应维（受限广播），逐元素计算前
broadcast 到 w.shape。中间计算用 float32，最终输出转回 w.dtype（y dtype==w dtype）。
"""
import numpy as np

SCALE_EPS = 1.1920929e-07  # float32 eps，与 tiling 字段 eps 一致


def __golden_wts_arq(w, w_min, w_max, **kwargs):
    offset_flag = bool(kwargs.get("offset_flag", False))
    out_dtype = w.dtype

    w32 = np.asarray(w, dtype=np.float32)
    mn32 = np.broadcast_to(np.asarray(w_min, dtype=np.float32), w32.shape).copy()
    mx32 = np.broadcast_to(np.asarray(w_max, dtype=np.float32), w32.shape).copy()

    # 范围修正（TBE/spec formula 第一步，不可省略）：w_min=min(w_min,0), w_max=max(w_max,0)
    mn32 = np.minimum(mn32, np.float32(0.0))
    mx32 = np.maximum(mx32, np.float32(0.0))

    if offset_flag:
        scale = mx32 / 255.0 - mn32 / 255.0
    else:
        scale = np.maximum(np.abs(mn32) / 128.0, mx32 / 127.0)
    # 除零保护（scale < eps -> 1.0；nan 比较为 False，nan 自然透传）
    scale = np.where(scale < SCALE_EPS, np.float32(1.0), scale)

    q = np.rint(w32 / scale)
    if offset_flag:
        offset = -np.rint(mn32 / scale) - 128.0
        q = np.clip(q + offset, -128.0, 127.0) - offset
    else:
        q = np.clip(q, -128.0, 127.0)
    y = q * scale
    return [y.astype(out_dtype)]


__golden__ = {
    "kernel": {
        "wts_arq": "__golden_wts_arq"
    }
}
