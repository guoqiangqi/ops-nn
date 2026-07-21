import torch
import random
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
torch.use_deterministic_algorithms(True)

@register("executor_index_copy")
class FunctionIndexCopyApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionIndexCopyApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.change_flag = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["selfRef"]
        dim = input_data.kwargs["dim"]
        index = input_data.kwargs["index"].to(x.device)
        source = input_data.kwargs["source"]

        if index.dtype != torch.int64:
            index = index.long() 
        output = torch.index_copy(x, dim, index, source)
        return output
    
    def init_by_input_data(self, input_data: InputDataset):
        # 1. 保存 torch 和 random 的原始随机状态
        torch_rng_state = torch.get_rng_state()
        python_rng_state = random.getstate()
        # 2. 从配置中获取一个确定性的种子
        seed = self.task_result.case_config.id
        # 3. 为 torch 和 random 设置种子
        torch.manual_seed(seed)
        random.seed(seed)
        x_indices = input_data.kwargs["index"]
        # 如果accumulate为False 需要确保index里没有重复元素才能进行精度比对
        # 因此精度比对的用例必须满足 index.numel() <= numels
        generated_indices = (
            # torch.randperm(numels)[: index.numel()]
            torch.randperm(x_indices.numel())
            .reshape(x_indices.shape)
            .to(x_indices.dtype)
        )
        x_indices.copy_(generated_indices)
        # 4. 恢复 torch 和 random 的原始随机状态
        torch.set_rng_state(torch_rng_state)
        random.setstate(python_rng_state)
        # 5. 更新 input_data.args
        input_data.kwargs["index"] = x_indices