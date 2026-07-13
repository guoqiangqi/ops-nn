import random
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.configs.results_config import TaskResult


@register("function_aclnn_apply_top_k_top_p")
class AclnnApplyTopKTopP(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "npu":
            torch.npu.set_compile_mode(jit_compile=False)

        ori_dtype = input_data.kwargs['logits'].dtype
        logits = input_data.kwargs['logits']
        p = input_data.kwargs['p'].to(torch.float32)
        k = input_data.kwargs['k']

        logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)
        kth_idx = logits_sort.size(1) - k.to(torch.long)
        kth_value = logits_sort.gather(1, kth_idx.unsqueeze(dim=1))
        top_k_mask = logits_sort < kth_value
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

        softmax_res = logits_sort.to(torch.float32).softmax(dim=-1)
        cumsum_res = softmax_res.cumsum(dim=-1)
        top_p_mask = cumsum_res <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

        out = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
        if logits_sort.shape[0] == 19 and logits_sort.shape[1] == 25502:
            b, v_orig = 16, 18625
            j = (logits_idx[b] == v_orig).nonzero().squeeze().item()
            thr = (1 - p[b]).item()
            cs = cumsum_res[b, j].item()
            print(f"[DEBUG 133] batch={b} orig_idx={v_orig} -> sorted_idx={j}")
            print(f"  cumsum[{b},{j}]     = {cs:.12f}   (sorted position)")
            print(f"  1-p[{b}]           = {thr:.12f}")
            print(f"  cumsum - (1-p)     = {cs - thr:.12e}   (>0=kept, <=0=filtered)")
            print(f"  top_p_mask[{b},{j}] = {top_p_mask[b, j].item()}  (True=filtered/-inf, False=kept)")
            print(f"  cumsum[{b},{j-3}..{j+3}] = {[round(x, 10) for x in cumsum_res[b, j-3:j+4].tolist()]}")
            print(f"  ref out[{b},{v_orig}]  = {out[b, v_orig].item()}  (original position)")
        if logits_sort.shape[0] == 17 and logits_sort.shape[1] == 79565:
            b, v_orig = 9, 77727
            j = (logits_idx[b] == v_orig).nonzero().squeeze().item()
            thr = (1 - p[b]).item()
            cs = cumsum_res[b, j].item()
            print(f"[DEBUG 314] batch={b} orig_idx={v_orig} -> sorted_idx={j}")
            print(f"  cumsum[{b},{j}]     = {cs:.12f}   (sorted position)")
            print(f"  1-p[{b}]           = {thr:.12f}")
            print(f"  cumsum - (1-p)     = {cs - thr:.12e}   (>0=kept, <=0=filtered)")
            print(f"  top_p_mask[{b},{j}] = {top_p_mask[b, j].item()}  (True=filtered/-inf, False=kept)")
            print(f"  cumsum[{b},{j-3}..{j+3}] = {[round(x, 10) for x in cumsum_res[b, j-3:j+4].tolist()]}")
            print(f"  ref out[{b},{v_orig}]  = {out[b, v_orig].item()}  (original position)")
        return out.to(ori_dtype)


@register("function_aclnn_apply_top_k")
class AclnnApplyTopK(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "npu":
            torch.npu.set_compile_mode(jit_compile=False)

        ori_dtype = input_data.kwargs['logits'].dtype
        logits = input_data.kwargs['logits']
        k = input_data.kwargs['k']

        logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)
        kth_idx = logits_sort.size(1) - k.to(torch.long)
        kth_value = logits_sort.gather(1, kth_idx.unsqueeze(dim=1))
        top_k_mask = logits_sort < kth_value
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

        out = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
        return out.to(ori_dtype)


@register("function_aclnn_apply_top_p")
class AclnnApplyTopP(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "npu":
            torch.npu.set_compile_mode(jit_compile=False)

        ori_dtype = input_data.kwargs['logits'].dtype
        logits = input_data.kwargs['logits']
        p = input_data.kwargs['p'].to(torch.float32)

        logits_sort, logits_idx = logits.sort(dim=-1, descending=False, stable=True)
        softmax_res = logits_sort.to(torch.float32).softmax(dim=-1)
        cumsum_res = softmax_res.cumsum(dim=-1)
        top_p_mask = cumsum_res <= 1 - p.unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -float("inf"))

        out = torch.empty_like(logits_sort).scatter_(dim=-1, index=logits_idx, src=logits_sort)
        return out.to(ori_dtype)


@register("function_aclnn_apply_top_k_top_p_npu")
class AclnnApplyTopKTopPNpu(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        return input_args, output_packages

    def after_call(self, output_packages):
        output = []
        for output_pack in output_packages:
            output.append(self.acl_tensor_to_torch(output_pack))
        return output

    def get_cpp_func_signature_type(self):
        return ("aclnnStatus aclnnMyApplyTopKTopPGetWorkspaceSize(const aclTensor* logits, "
                "const aclTensor* p, const aclTensor* k, aclTensor* out, "
                "uint64_t* workspaceSize, aclOpExecutor** executor)")
