import random
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.configs.results_config import TaskResult
# 自定义get_format时需导入AclFormat库文件
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat

@register("execute_aclnnAdaptiveMaxPool2dBackward")
class AclnnAdaptiveMaxPool2dGradApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        output = None
        if self.device == 'cpu':
            dtype = input_data.kwargs['self'].dtype
            m = torch.nn.AdaptiveMaxPool2d(input_data.kwargs['output_size'], True)
            output , indices = m(input_data.kwargs['self'].to(torch.float32))
            gradout = torch.ops.aten.adaptive_max_pool2d_backward(output, input_data.kwargs['self'].to(torch.float32), indices)
            return gradout.to(dtype)
        return output

    def init_by_input_data(self, input_data: InputDataset, with_output: bool = False):
        if self.device == 'pyaclnn':
            m = torch.nn.AdaptiveMaxPool2d(input_data.kwargs['output_size'], True)
            originself = input_data.kwargs['self']
            origindtype = input_data.kwargs['self'].dtype
            output , indices = m(input_data.kwargs['self'].cpu().to(torch.float32))
            input_data.kwargs['indices'] = indices.to(torch.int32).npu()
            input_data.kwargs['gradOutput'] = output.to(origindtype).npu()
            input_data.kwargs['self'] = originself
            input_data.kwargs.pop('output_size')

    def get_format(self, input_data: InputDataset, index=None, name=None):
        """
        :param input_data: 参数列表
        :param index: 参数位置
        :param name: 参数名字
        :return:
        format at this index or name
        """
        if len(input_data.kwargs["self"].shape) == 3:
            return AclFormat.ACL_FORMAT_NCL
        return AclFormat.ACL_FORMAT_ND