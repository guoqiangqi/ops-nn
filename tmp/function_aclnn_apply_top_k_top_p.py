import random
import torch
import torch_npu
import sys

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult, AccuracyConfig
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.post_process.base_compare import BaseAccuracyCompare
from atk.tasks.post_process import ACCURACY_REGISTRY

def _log(msg):
    print(f"[DBG] {msg}", flush=True)


@register("function_aclnn_apply_top_k_top_p")
class AclnnApplyTopKTopP(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        _log(f"CPU ref __call__ start, device={self.device}")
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
        _log(f"CPU ref __call__ done, shape={out.shape}")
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
        _log("pyaclnn init_by_input_data start")
        input_args, output_packages = super().init_by_input_data(input_data)
        _log(f"pyaclnn init_by_input_data done, args={len(input_args)}, packages={len(output_packages)}")
        return input_args, output_packages

    def after_call(self, output_packages):
        _log(f"pyaclnn after_call start, packages={len(output_packages)}")
        output = []
        for output_pack in output_packages:
            output.append(self.acl_tensor_to_torch(output_pack))
        _log(f"pyaclnn after_call done, outputs={len(output)}")
        return output

    def get_cpp_func_signature_type(self):
        return ("aclnnStatus aclnnApplyTopKTopPGetWorkspaceSize(const aclTensor* logits, "
                "const aclTensor* p, const aclTensor* k, aclTensor* out, "
                "uint64_t* workspaceSize, aclOpExecutor** executor)")


@register("function_aclnn_apply_top_k_top_p_opplugin")
class AclnnApplyTopKTopPOpPlugin(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        _log("opplugin init_by_input_data start")
        input_args, output_packages = super().init_by_input_data(input_data)
        _log("opplugin super().init done, calling torch_npu.npu_top_k_top_p")
        logits = input_data.kwargs['logits'].npu()
        p = input_data.kwargs['p'].npu()
        k = input_data.kwargs['k'].npu()
        self._opplugin_result = torch_npu.npu_top_k_top_p(logits, p, k).cpu()
        _log("opplugin npu_top_k_top_p done, synchronizing")
        torch.npu.synchronize()
        _log("opplugin init_by_input_data done")
        return input_args, output_packages

    def after_call(self, output_packages):
        _log(f"opplugin after_call, returning cached result")
        return [self._opplugin_result]

    def get_cpp_func_signature_type(self):
        return ("aclnnStatus aclnnApplyTopKTopPGetWorkspaceSize(const aclTensor* logits, "
                "const aclTensor* p, const aclTensor* k, aclTensor* out, "
                "uint64_t* workspaceSize, aclOpExecutor** executor)")


@register("function_aclnn_apply_top_k_opplugin")
class AclnnApplyTopKOpPlugin(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        _log("opplugin top-k init_by_input_data start")
        input_args, output_packages = super().init_by_input_data(input_data)
        logits = input_data.kwargs['logits'].npu()
        k = input_data.kwargs['k'].npu()
        self._opplugin_result = torch_npu.npu_top_k_top_p(logits, None, k).cpu()
        torch.npu.synchronize()
        _log("opplugin top-k init_by_input_data done")
        return input_args, output_packages

    def after_call(self, output_packages):
        return [self._opplugin_result]

    def get_cpp_func_signature_type(self):
        return ("aclnnStatus aclnnApplyTopKTopPGetWorkspaceSize(const aclTensor* logits, "
                "const aclTensor* p, const aclTensor* k, aclTensor* out, "
                "uint64_t* workspaceSize, aclOpExecutor** executor)")


@register("function_aclnn_apply_top_p_opplugin")
class AclnnApplyTopPOpPlugin(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        _log("opplugin top-p init_by_input_data start")
        input_args, output_packages = super().init_by_input_data(input_data)
        logits = input_data.kwargs['logits'].npu()
        p = input_data.kwargs['p'].npu()
        self._opplugin_result = torch_npu.npu_top_k_top_p(logits, p, None).cpu()
        torch.npu.synchronize()
        _log("opplugin top-p init_by_input_data done")
        return input_args, output_packages

    def after_call(self, output_packages):
        return [self._opplugin_result]

    def get_cpp_func_signature_type(self):
        return ("aclnnStatus aclnnApplyTopKTopPGetWorkspaceSize(const aclTensor* logits, "
                "const aclTensor* p, const aclTensor* k, aclTensor* out, "
                "uint64_t* workspaceSize, aclOpExecutor** executor)")


@ACCURACY_REGISTRY.register("symmetric_diff_benchmark")
class SymmetricDiffBenchmarkCompare(BaseAccuracyCompare):

    def compute_accuracy_result(self, local_output: torch.Tensor, remote_output: torch.Tensor, data_file):
        _log(f"acc compare start, local={local_output.shape}, remote={remote_output.shape}")
        local = local_output.float()
        remote = remote_output.float()

        if local.dim() >= 2:
            local_2d = local.reshape(local.shape[0], -1)
            remote_2d = remote.reshape(remote.shape[0], -1)
        else:
            batch, vocab = 1, local.numel()
            for getter in [
                lambda: self.task_result.case_config.inputs[0].shape,
                lambda: self.task_result.case_config["inputs"][0]["shape"],
                lambda: self.case_config.inputs[0].shape,
                lambda: self.task_result.case_config.outputs[0].shape,
                lambda: self.task_result.case_config["outputs"][0]["shape"],
            ]:
                try:
                    s = getter()
                    batch, vocab = int(s[0]), int(s[1])
                    break
                except Exception:
                    continue
            print(f"[symmetric_diff] shape fallback: batch={batch} vocab={vocab} numel={local.numel()}")
            local_2d = local.reshape(batch, vocab)
            remote_2d = remote.reshape(batch, vocab)

        local_filtered = torch.isinf(local_2d)
        remote_filtered = torch.isinf(remote_2d)

        sym_diff = local_filtered != remote_filtered
        sym_diff_per_batch = sym_diff.sum(dim=-1)
        max_sym_diff = int(sym_diff_per_batch.max().item())
        total_sym_diff = int(sym_diff_per_batch.sum().item())

        common_kept = ~local_filtered & ~remote_filtered
        if common_kept.any():
            local_vals = local_2d[common_kept]
            remote_vals = remote_2d[common_kept]
            abs_diff = (local_vals - remote_vals).abs()
            denom = remote_vals.abs().clamp(min=1e-10)
            re_ratio = abs_diff / denom
            max_re_ratio = float(re_ratio.max().item())
            avg_re_ratio = float(re_ratio.mean().item())
            rms_re_ratio = float((re_ratio ** 2).mean().sqrt().item())
        else:
            max_re_ratio = 0.0
            avg_re_ratio = 0.0
            rms_re_ratio = 0.0

        cond1 = (sym_diff_per_batch <= 1).all().item()
        cond2 = (max_re_ratio <= 5) and (avg_re_ratio <= 1.5) and (rms_re_ratio <= 1.5)

        if cond1 and cond2:
            return AccuracyConfig(
                result=True,
                error_info=f"PASS: max_sym_diff/batch={max_sym_diff}, total_sym_diff={total_sym_diff}, "
                           f"max_re={max_re_ratio:.2e}, avg_re={avg_re_ratio:.2e}, rms_re={rms_re_ratio:.2e}"
            )
        else:
            reasons = []
            if not cond1:
                bad = (sym_diff_per_batch > 1).nonzero().squeeze(-1).tolist()
                counts = sym_diff_per_batch[sym_diff_per_batch > 1].tolist()
                reasons.append(f"sym_diff>1 in batches {bad} (counts={counts})")
            if not cond2:
                reasons.append(f"re_ratio: max={max_re_ratio:.2e}(>5:{max_re_ratio>5}), "
                               f"avg={avg_re_ratio:.2e}(>1.5:{avg_re_ratio>1.5}), "
                               f"rms={rms_re_ratio:.2e}(>1.5:{rms_re_ratio>1.5})")
            return AccuracyConfig(
                result=False,
                error_info=f"FAIL: {'; '.join(reasons)}; max_sym_diff/batch={max_sym_diff}, total={total_sym_diff}"
            )
