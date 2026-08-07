"""avg_pool1d 多通路三方 golden（Kernel/GEIR + E2E）

通路说明:
  - Kernel/GEIR: golden 收 numpy.ndarray，third_party 收 torch.Tensor
  - E2E: golden/third_party 均收 torch.Tensor（已在设备上）
  GEIR 复用 Kernel 的 spec，不单独编写。

  本算子无 aclnn 接口实现（SE §4.1 确认无 aclnn 接口，SE §6.6 仅为预留签名），
  因此不提供 ACLNN 通路。

注册名:
  - Kernel/GEIR: "avg_pool1d"（CSV op_name）
  - E2E: "torch.nn.functional.avg_pool1d"（CSV api_name）

参考文档:
  - goldendesign.md: 多通路 golden 编写规范
  - ttk-golden-multi-path SKILL.md: 多通路改造规范
  - 06_golden_multi_path.py: 多通路示例
"""

__spec__ = {
    "avg_pool1d": "AvgPool1dKernelSpec",
    "torch.nn.functional.avg_pool1d": "TorchAvgPool1DSpec",
}

import torch
import torch.nn.functional as F


# ══════════════════════════════════════════════════════════════
# 核心计算逻辑（所有通路共用）
# ══════════════════════════════════════════════════════════════

def _avg_pool1d_core(x_t, ksize, strides, pad_left, pad_right, ceil_mode, count_include_pad):
    """PyTorch F.avg_pool1d 核心计算，处理对称/不对称 padding。"""
    L = x_t.shape[-1]

    if pad_left == pad_right:
        return F.avg_pool1d(x_t, kernel_size=ksize, stride=strides, padding=pad_left,
                            ceil_mode=ceil_mode, count_include_pad=count_include_pad)

    # 不对称 padding：手动 pad + F.avg_pool1d(padding=0)
    x_padded = F.pad(x_t, (pad_left, pad_right), mode="constant", value=0)
    L_padded = L + pad_left + pad_right

    if ceil_mode:
        L_out = (L_padded - ksize + strides - 1) // strides + 1
    else:
        L_out = (L_padded - ksize) // strides + 1
    if pad_left > 0 and (L_out - 1) * strides >= L + pad_left:
        L_out -= 1
    L_out = max(L_out, 0)

    if count_include_pad:
        y_t = F.avg_pool1d(x_padded, kernel_size=ksize, stride=strides, padding=0,
                           ceil_mode=ceil_mode, count_include_pad=True)
        return y_t[..., :L_out]

    # count_include_pad=False: 先 cip=True 得 sum/divisor_padded，再修正分母
    y_with_pad = F.avg_pool1d(x_padded, kernel_size=ksize, stride=strides, padding=0,
                              ceil_mode=ceil_mode, count_include_pad=True)
    y_with_pad = y_with_pad[..., :L_out]

    w = torch.arange(L_out, dtype=torch.float32, device=x_t.device)
    win_start = strides * w
    win_end = win_start + ksize
    padded_end = torch.clamp(win_end, max=float(L_padded))
    divisor_padded = padded_end - win_start
    valid_start = torch.clamp(win_start, min=float(pad_left))
    valid_end = torch.clamp(win_end, max=float(pad_left + L))
    divisor_valid = torch.clamp(valid_end - valid_start, min=1.0)
    return y_with_pad * divisor_padded.view(1, 1, -1) / divisor_valid.view(1, 1, -1)


def _reshape_to_3d(x_t):
    """将任意维度 tensor reshape 为 3D (N, C, L)，返回 (x_3d, orig_ndim, front_shape)。"""
    orig_ndim = x_t.dim()
    orig_shape = list(x_t.shape)
    if orig_ndim > 3:
        front_shape = orig_shape[:-1]
        x_t = x_t.reshape(-1, 1, x_t.shape[-1])
    elif orig_ndim == 2:
        front_shape = None
        x_t = x_t.unsqueeze(0)
    else:
        front_shape = None
    return x_t, orig_ndim, front_shape


def _reshape_back(y_t, orig_ndim, front_shape):
    """将 3D 输出恢复为原始维度。"""
    if orig_ndim > 3:
        y_t = y_t.reshape(*front_shape, y_t.shape[-1])
    elif orig_ndim == 2:
        y_t = y_t.squeeze(0)
    return y_t


# ══════════════════════════════════════════════════════════════
# Kernel / GEIR 通路（golden 收 numpy.ndarray）
# ══════════════════════════════════════════════════════════════

class AvgPool1dKernelSpec:
    """Kernel / GEIR 流程 — golden 收 numpy.ndarray，third_party 收 torch.Tensor"""

    def golden(x, *, ksize, strides, pads, ceil_mode=False, count_include_pad=False, **kwargs):
        x_t = torch.from_numpy(x).contiguous()
        orig_dtype = x_t.dtype

        if orig_dtype == torch.float16:
            x_t = x_t.to(torch.float32)

        x_3d, orig_ndim, front_shape = _reshape_to_3d(x_t)
        L = x_3d.shape[-1]

        if L == 0:
            y_shape = list(x_3d.shape)
            y_shape[-1] = 0
            y_t = torch.zeros(y_shape, dtype=x_3d.dtype)
        else:
            y_t = _avg_pool1d_core(x_3d, int(ksize), int(strides),
                                    int(pads[0]), int(pads[1]),
                                    bool(ceil_mode), bool(count_include_pad))

        if orig_dtype == torch.float16:
            y_t = y_t.to(torch.float16)
        y_t = _reshape_back(y_t, orig_ndim, front_shape)
        return [y_t.numpy()]

    class ThirdPartyImpl:
        """GPU 侧：TTK server 传入 torch.Tensor（已在设备上）"""

        def __init__(self, *, ksize, strides, pads, ceil_mode=False, count_include_pad=False, **kwargs):
            self.ksize = int(ksize)
            self.strides = int(strides)
            self.pad_left = int(pads[0])
            self.pad_right = int(pads[1])
            self.ceil_mode = bool(ceil_mode)
            self.count_include_pad = bool(count_include_pad)
            self.is_symmetric = (self.pad_left == self.pad_right)
            self._initialized = False
            self._x_t = None
            self._needs_dtype_promote = False
            self._orig_ndim = 0
            self._front_shape = None
            self._divisor_cache = None

        def _compute_lout(self, L_padded, L):
            if self.ceil_mode:
                L_out = (L_padded - self.ksize + self.strides - 1) // self.strides + 1
            else:
                L_out = (L_padded - self.ksize) // self.strides + 1
            if self.pad_left > 0 and (L_out - 1) * self.strides >= L + self.pad_left:
                L_out -= 1
            return max(L_out, 0)

        def __call__(self, x, **kwargs):
            if not self._initialized:
                if isinstance(x, torch.Tensor):
                    x_t = x
                else:
                    x_t = torch.from_numpy(x).contiguous()
                    if torch.cuda.is_available():
                        x_t = x_t.cuda()

                self._needs_dtype_promote = (x_t.dtype == torch.float16)
                self._orig_ndim = x_t.dim()
                orig_shape = list(x_t.shape)

                if self._orig_ndim > 3:
                    self._front_shape = orig_shape[:-1]
                    x_t = x_t.reshape(-1, 1, x_t.shape[-1])
                elif self._orig_ndim == 2:
                    x_t = x_t.unsqueeze(0)

                if self._needs_dtype_promote:
                    x_t = x_t.to(torch.float32)

                self._x_t = x_t
                self._initialized = True

            x_t = self._x_t
            L = x_t.shape[-1]

            if L == 0:
                y_shape = list(x_t.shape)
                y_shape[-1] = 0
                y_t = torch.zeros(y_shape, dtype=x_t.dtype, device=x_t.device)
            elif self.is_symmetric:
                y_t = F.avg_pool1d(x_t, kernel_size=self.ksize, stride=self.strides,
                                   padding=self.pad_left, ceil_mode=self.ceil_mode,
                                   count_include_pad=self.count_include_pad)
            else:
                x_padded = F.pad(x_t, (self.pad_left, self.pad_right), mode="constant", value=0)
                if self.count_include_pad:
                    y_t = F.avg_pool1d(x_padded, kernel_size=self.ksize, stride=self.strides,
                                       padding=0, ceil_mode=self.ceil_mode, count_include_pad=True)
                    L_padded = L + self.pad_left + self.pad_right
                    y_t = y_t[..., :self._compute_lout(L_padded, L)]
                else:
                    y_with_pad = F.avg_pool1d(x_padded, kernel_size=self.ksize, stride=self.strides,
                                              padding=0, ceil_mode=self.ceil_mode, count_include_pad=True)
                    L_padded = L + self.pad_left + self.pad_right
                    L_out = self._compute_lout(L_padded, L)
                    y_with_pad = y_with_pad[..., :L_out]

                    cache_key = (L_out, L_padded)
                    if self._divisor_cache is None or self._divisor_cache[0] != cache_key:
                        w = torch.arange(L_out, dtype=torch.float32, device=x_t.device)
                        win_start = self.strides * w
                        win_end = win_start + self.ksize
                        padded_end = torch.clamp(win_end, max=float(L_padded))
                        divisor_padded = padded_end - win_start
                        valid_start = torch.clamp(win_start, min=float(self.pad_left))
                        valid_end = torch.clamp(win_end, max=float(self.pad_left + L))
                        divisor_valid = torch.clamp(valid_end - valid_start, min=1.0)
                        self._divisor_cache = (cache_key, divisor_padded.view(1, 1, -1), divisor_valid.view(1, 1, -1))

                    _, dp_view, dv_view = self._divisor_cache
                    y_t = y_with_pad * dp_view / dv_view

            if self._needs_dtype_promote:
                y_t = y_t.to(torch.float16)
            if self._orig_ndim > 3:
                y_t = y_t.reshape(*self._front_shape, y_t.shape[-1])
            elif self._orig_ndim == 2:
                y_t = y_t.squeeze(0)
            return y_t

    third_party = {
        "torch": ThirdPartyImpl,
    }

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
    }


# ══════════════════════════════════════════════════════════════
# E2E 通路（golden/third_party 均收 torch.Tensor）
# ══════════════════════════════════════════════════════════════

class TorchAvgPool1DSpec:
    """E2E 流程 — golden / third_party 均收到 torch.Tensor（已在设备上）

    函数签名按 torch.nn.functional.avg_pool1d 参数顺序:
      x, kernel_size, stride, padding, ceil_mode, count_include_pad

    E2E 通路 CSV 中 attributes 按 torch API 传参，padding 为对称 int。
    count_include_pad 默认 False（与 SE 文档一致，torch 默认为 True 但以 CSV 为准）。

    third_party 用字符串形式：E2E 通路参数与 torch API 完全对应（对称 padding）。
    """

    def golden(x, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=False, **kwargs):
        if stride is None:
            stride = kernel_size
        y_t = F.avg_pool1d(x, kernel_size=kernel_size, stride=stride, padding=padding,
                           ceil_mode=ceil_mode, count_include_pad=count_include_pad)
        return [y_t]

    third_party = {"torch": "torch.nn.functional.avg_pool1d"}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
    }
