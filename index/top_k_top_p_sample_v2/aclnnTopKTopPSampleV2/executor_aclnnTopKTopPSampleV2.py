# Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
import torch
import torch.nn.functional as F
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
import numpy as np


@register("function_aclnnTopKTopPSampleV2")
class aclnnTopKTopPSampleV2Executor(BaseApi):

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        logits = input_data.kwargs["logits"]
        top_k = input_data.kwargs["top_k"]
        top_p = input_data.kwargs["top_p"]
        q = input_data.kwargs.get("q", None)
        min_ps = input_data.kwargs.get("min_ps", None)
        eps = input_data.kwargs.get("eps", 1e-8)
        is_need_logits = input_data.kwargs.get("is_need_logits", False)
        top_k_guess = input_data.kwargs.get("top_k_guess", 32)
        ks_max = input_data.kwargs.get("ks_max", 1024)
        input_is_logits = input_data.kwargs.get("input_is_logits", True)
        is_need_sample_result = input_data.kwargs.get("is_need_sample_result", False)

        batch_size, vocab_size = logits.shape

        if input_is_logits:
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        else:
            probs = logits.float()

        top_k_np = top_k.cpu().numpy() if isinstance(top_k, torch.Tensor) else np.array([top_k])
        top_p_np = top_p.cpu().numpy() if isinstance(top_p, torch.Tensor) else np.array([top_p])

        sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)

        mask = torch.zeros_like(sorted_probs)
        for b in range(batch_size):
            k = int(top_k_np[b]) if len(top_k_np) > 1 else int(top_k_np[0])
            p = float(top_p_np[b]) if len(top_p_np) > 1 else float(top_p_np[0])

            if k > 0 and k <= vocab_size:
                mask[b, :k] = 1.0
            elif k <= 0:
                mask[b, :] = 1.0

            if p >= 0 and p < 1:
                cumsum = torch.cumsum(sorted_probs[b] * mask[b], dim=-1)
                top_p_mask = cumsum <= p + eps
                top_p_mask[0] = True
                mask[b] = mask[b] * top_p_mask.float()
            elif p <= 0:
                mask[b, :] = 0.0
                mask[b, 0] = 1.0

        if min_ps is not None:
            min_ps_np = min_ps.cpu().numpy() if isinstance(min_ps, torch.Tensor) else np.array([min_ps])
            for b in range(batch_size):
                min_p = float(min_ps_np[b]) if len(min_ps_np) > 1 else float(min_ps_np[b])
                if 0 < min_p < 1:
                    max_prob = torch.max(sorted_probs[b] * mask[b])
                    min_p_thd = max_prob * min_p
                    min_p_mask = (sorted_probs[b] >= min_p_thd)
                    mask[b] = mask[b] * min_p_mask.float()
                elif min_p >= 1:
                    mask[b, :] = 0.0
                    mask[b, 0] = 1.0

        masked_probs = sorted_probs * mask
        masked_probs = masked_probs / (masked_probs.sum(dim=-1, keepdim=True) + eps)

        if is_need_sample_result:
            logits_idx = sorted_indices
            logits_sort_masked = masked_probs
            return logits_idx, logits_sort_masked

        if q is not None:
            q_sorted = torch.gather(q, dim=-1, index=sorted_indices)
            q_sorted = q_sorted * mask
            probs_opt = masked_probs / (q_sorted + eps)
            probs_opt = probs_opt / (probs_opt.sum(dim=-1, keepdim=True) + eps)
            selected_pos = torch.argmax(probs_opt, dim=-1)
        else:
            selected_pos = torch.argmax(masked_probs, dim=-1)

        logits_select_idx = torch.gather(sorted_indices, dim=-1, index=selected_pos.unsqueeze(-1)).squeeze(-1)

        if is_need_logits:
            logits_top_kp_select = torch.gather(logits, dim=-1, index=sorted_indices) * mask
            return logits_select_idx, logits_top_kp_select

        return logits_select_idx

    def init_by_input_data(self, input_data: InputDataset):
        return