# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset

@register("function_quantize")
class FunctionQuantizeApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionQuantizeApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def init_by_input_data(self, input_data: InputDataset):
        zero_points = input_data.kwargs["zeroPoints"].cpu()

        for node in self.task_result.nodes.nodes:
            if node.backend == 'gpu':
                dtype = input_data.kwargs["dtype"]
                zero_points_dtype = zero_points.dtype
                iinfo = torch.iinfo(dtype)
                if zero_points_dtype in [torch.float32, torch.bfloat16]:
                    zero_points_info = torch.finfo(zero_points_dtype)
                else:
                    zero_points_info = torch.iinfo(zero_points_dtype)
                min_value = max(iinfo.min, zero_points_info.min)
                max_value = min(iinfo.max, zero_points_info.max)

                zero_points = torch.clamp(zero_points, min_value, max_value)
                break
        if self.device == "pyaclnn":
            input_data.kwargs["zeroPoints"] = zero_points.npu()
        elif self.device == "gpu":
            input_data.kwargs["zeroPoints"] = zero_points.cuda()
        elif self.device == "cpu":
            input_data.kwargs["zeroPoints"] = zero_points.cpu()

    def __call__(self, input_data: InputDataset, with_output: bool = False):

        x_value = input_data.kwargs["x"]
        x_dim = len(x_value.shape)
        axis = input_data.kwargs["axis"]
        scales = input_data.kwargs["scales"]
        zero_points = input_data.kwargs["zeroPoints"]
        dtype = input_data.kwargs["dtype"]

        # print("参数获取完了")
        output = None

        # print("执行标杆")
        if self.device == 'cpu' or self.device == 'gpu':
            x_value = x_value.to(torch.float32)
            scales = scales.to(torch.float32)
            # print("转置完了")
            if axis < 0:
                axis = axis + x_dim
            # print("更新axis")
            dtype_map = {
                torch.int8: torch.qint8,
                torch.int32: torch.qint32,
                torch.uint8: torch.quint8
            }
            dtype = dtype_map.get(dtype)
            # print("开始处理scales和0点")
            if len(scales.shape) == 1 and scales.shape[0] == 1:
                repeat_num = x_value.shape[axis]
                if repeat_num != 1:
                    scales = scales.repeat(repeat_num)
                    zero_points = zero_points.repeat(repeat_num)
            # print("标杆函数执行")
            output = torch.quantize_per_channel(x_value, scales, zero_points, axis, dtype).int_repr()
        return output

from atk.configs.results_config import AccuracyConfig
from atk.tasks.post_process import ACCURACY_REGISTRY
from atk.tasks.post_process.base_compare import BaseAccuracyCompare

@ACCURACY_REGISTRY.register("standard_quantize")
class SingleBenchmarkAccuracyCompare(BaseAccuracyCompare):
    @staticmethod
    def compute_quantize_accuracy(local_output, remote_output, data_file):
        '''
        量化计算：int8输出，绝对误差小于等于1
        '''

        diff_value = torch.subtract(local_output.to(torch.int64), remote_output)
        diff_abs = torch.abs(diff_value)

        flat_diff_abs = diff_abs.view(-1)
        max_diff, max_diff_idx = torch.max(flat_diff_abs, dim=0)
        result = torch.all(diff_abs <= 1)

        acc_result = AccuracyConfig(
            result=result.item(),
            filename=data_file,
            max_diff=max_diff.item(),
            max_diff_idx=max_diff_idx.item(),
        )
        return acc_result

    def compute_accuracy_result(self, local_output, remote_output, data_file):
        acc_ret = self.compute_quantize_accuracy(local_output, remote_output, data_file)
        return acc_ret