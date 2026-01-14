# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.common_types import _size_3_t
from torch.nn.parameter import Parameter
from torch.nn.modules.utils import _triple
import torch_npu
import custom_ops_lib

__all__ = ['Conv3dCustom']


class Conv3dCustom(nn.Module):

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: _size_3_t,
                 stride: _size_3_t = 1,
                 padding: _size_3_t = 0,
                 dilation: _size_3_t = 1,
                 groups: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros',
                 device=None,
                 dtype=None) -> None:
        if groups != 1:
            raise ValueError('The groups must be equal to 1 for {}'.format(self.__class__.__name__))
        super(Conv3dCustom, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self.dilation = _triple(dilation)
        self.groups = groups

        self.weight = \
            Parameter(torch.empty((self.out_channels, self.in_channels, *self.kernel_size), dtype=torch.float32), False)
        if bias:
            self.bias = Parameter(torch.empty(self.out_channels, dtype=torch.float32), False)
        else:
            self.register_parameter('bias', None)

    def forward(self, conv3d_custom_input: Tensor) -> Tensor:
        return custom_ops_lib.conv3d_custom(conv3d_custom_input, self.weight, self.stride, self.padding, self.dilation,
                                            self.out_channels, self.bias, torch.npu.conv.allow_hf32)
