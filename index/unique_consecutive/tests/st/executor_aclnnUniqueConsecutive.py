import torch
import torch_npu
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("execute_aclnn_unique_consecutive")
class FunctionAclnnUniqueConsecutiveApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        tensor0_t = input_data.kwargs['self']
        return_invers = input_data.kwargs['returnInverse']
        return_counts = input_data.kwargs['returnCounts']
        dim = input_data.kwargs['dim']

        tensor0_dtype = tensor0_t.dtype
        if tensor0_dtype in [torch.uint16, torch.uint32, torch.uint64, torch.complex128, torch.complex64]:
            tensor0_t = tensor0_t.to(torch.float32)
        output = torch.unique_consecutive(tensor0_t, dim=dim, return_inverse=return_invers, return_counts=return_counts)
        if type(output) != tuple:
            if tensor0_dtype in [torch.uint16, torch.uint32, torch.uint64, torch.complex128, torch.complex64]:
                output = output.to(tensor0_dtype).contiguous()
                return output.contiguous()
            else:
                return output.contiguous()
        else:
            output_list = []
            for i in range(len(output)):
                output_list.append(output[i].contiguous())
            output = tuple(output_list)
            if tensor0_dtype in [torch.uint16, torch.uint32, torch.uint64, torch.complex128, torch.complex64]:
                return output[0].to(tensor0_dtype), *output[1:]
            return output


@register("pyaclnn_uniqueconsecutive_api")
class FunctionPyaclnnUniqueConsecutiveApi(AclnnBaseApi):

    def init_by_input_data(self, input_data: InputDataset):
        return_invers = input_data.kwargs['returnInverse']
        return_counts = input_data.kwargs['returnCounts']
        input_args, output_packages = super().init_by_input_data(input_data)
        tensor = torch.tensor([100.0], dtype=torch.int64, device='npu')
        tensor2 = torch.tensor([101.0], dtype=torch.int64, device='npu')
        acl_tensor = self.backend.torch_tensor_to_acl(tensor)
        acl_tensor2 = self.backend.torch_tensor_to_acl(tensor2)
        if not return_invers:
            if not return_counts:
                input_args.append(acl_tensor)
                input_args.append(acl_tensor2)
            else:
                input_args.insert(-1, acl_tensor)
        elif return_invers:
            if not return_counts:
                input_args.append(acl_tensor)
        return input_args, output_packages