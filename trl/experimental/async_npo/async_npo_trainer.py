# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
import textwrap
import time

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from accelerate.utils import is_peft_model
from torch.distributed.fsdp import FSDPModule
from transformers import TrainerCallback
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from transformers.utils import is_peft_available

from ...models import prepare_fsdp
from ...trainer.async_grpo_trainer import (
    TREE_ATTENTION,
    AsyncGRPOTrainer,
    AsyncRolloutLoop,
    RolloutGroup,
    unpad_tree,
)
from ...trainer.utils import (
    add_fused_lm_head,
    create_model_from_path,
    disable_dropout_in_model,
    get_config_model_id,
    nanmax,
    use_adapter,
)
from ..utils import create_reference_model
from .async_npo_config import AsyncNPOConfig


if is_peft_available():
    from peft import LoraConfig


class AsyncNPORolloutLoop(AsyncRolloutLoop):
    """Rollout loop of [`experimental.async_npo.AsyncNPOTrainer`]. Subclass it to customize the rollouts."""

    def compute_advantages(self, group: RolloutGroup) -> np.ndarray:
        """
        Compute one advantage per rollout of a group: its reward minus the group's mean. Unlike GRPO's, it is not
        divided by the standard deviation, since its scale against the regularizer is part of the objective. A rollout
        with a NaN reward gets advantage `0` and is left out of the mean.

        Args:
            group ([`~trainer.async_grpo_trainer.RolloutGroup`]):
                The `num_generations` rollouts of one prompt, with their total rewards in `group.rewards`.

        Returns:
            `np.ndarray`: One advantage per rollout, in the order of `group.rewards`.
        """
        rewards = group.rewards
        scored_mask = ~np.isnan(rewards)
        advantages = np.zeros_like(rewards)
        if scored_mask.any():
            advantages[scored_mask] = rewards[scored_mask] - rewards[scored_mask].mean()
        return advantages


class _AnchorCallback(TrainerCallback):
    """Starts the anchor once the policy is loaded and wrapped, then moves it after every optimizer step."""

    def __init__(self, trainer: "AsyncNPOTrainer"):
        self._trainer = trainer

    def on_train_begin(self, _args, _state, _control, **_kwargs):
        self._trainer._init_anchor()

    def on_step_end(self, _args, _state, _control, **_kwargs):
        self._trainer._update_anchor()


class AsyncNPOTrainer(AsyncGRPOTrainer):
    """
    Trainer for Nesterov Policy Optimization (NPO), an off-policy method derived from policy mirror descent. The method
    was introduced in [Nesterov Policy Optimization](https://huggingface.co/papers/2612.41057).

    NPO regularizes the policy toward a moving anchor instead of correcting stale rollouts with importance ratios. The
    anchor combines a slow average of the policy's weights with a lookahead toward the current ones:

    ```
    slow   <- anchor_decay * slow + (1 - anchor_decay) * policy
    anchor <- anchor_lookahead * policy + (1 - anchor_lookahead) * slow
    ```

    The changes w.r.t. [`AsyncGRPOTrainer`] are the loss, the anchor, and the advantages, which are not divided by the
    standard deviation of the group. Everything else (generation, reward computation, weight syncing, batching) is
    inherited unchanged.

    The anchor is a frozen copy of the model, or with PEFT a frozen `"anchor"` adapter next to the trained one. With
    PEFT, the averages are those of the adapter's own weights.

    Example:

    ```python
    >>> from trl.experimental.async_npo import AsyncNPOTrainer
    >>> from trl.rewards import accuracy_reward
    >>> from datasets import load_dataset

    >>> dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

    >>> trainer = AsyncNPOTrainer(
    ...     model="Qwen/Qwen2.5-0.5B-Instruct",
    ...     reward_funcs=accuracy_reward,
    ...     train_dataset=dataset,
    ... )
    >>> trainer.train()
    ```

    Args:
        model (`str` or [`~transformers.PreTrainedModel`]):
            Model to be trained, see [`AsyncGRPOTrainer`].
        reward_funcs (`RewardFunc | list[RewardFunc]`, *optional*):
            Reward functions, see [`AsyncGRPOTrainer`].
        args ([`experimental.async_npo.AsyncNPOConfig`], *optional*):
            Configuration for this trainer. If `None`, a default configuration is used.
        kwargs:
            Other arguments of [`AsyncGRPOTrainer`].
    """

    loop_cls = AsyncNPORolloutLoop

    _tag_names = ["trl", "async-npo"]
    _name = "AsyncNPO"
    _paper = {
        "title": "Nesterov Policy Optimization",
        "id": "2612.41057",
        # docstyle-ignore
        "citation": textwrap.dedent("""\
            @article{zhao2026nesterov,
                title        = {{Nesterov Policy Optimization}},
                author       = {Zhao, Yuzhong and Jiang, Lingjie and Jia, Yilin and Wu, Xun and Cheng, Daixuan and Lv, Tengchao and Peng, Zhiliang and Huang, Shaohan and Dong, Li and Cui, Lei and Wei, Furu},
                year         = 2026,
                eprint       = {arXiv:2612.41057},
            }"""),
    }

    def __init__(self, model, reward_funcs=None, args=None, **kwargs):
        if args is None:
            model_name = model if isinstance(model, str) else get_config_model_id(model.config)
            model_name = model_name.split("/")[-1]
            args = AsyncNPOConfig(f"{model_name}-AsyncNPO")

        super().__init__(model, reward_funcs, args=args, **kwargs)

        # The loss compares the policy with an anchor close to it, so the noise of dropout would drown the difference
        disable_dropout_in_model(self.model)

        # Anchor
        if is_peft_model(self.model):
            self.ref_model = None
            anchor_config = self.model.peft_config[self._adapter_name]
            if isinstance(anchor_config, LoraConfig):
                # The weights are copied below, so skip the init: PiSSA and OLoRA would split the base weights again
                anchor_config = copy.copy(anchor_config)
                anchor_config.init_lora_weights = True
            self.model.add_adapter("anchor", anchor_config)
            disable_dropout_in_model(self.model)
        else:
            model_init_kwargs = dict(self.args.model_init_kwargs or {})  # copy to avoid mutating model_init_kwargs
            if isinstance(model, str) and "distributed_config" in model_init_kwargs:
                # Sharded at load, the policy can't be deep-copied, so load the anchor the same way
                model_init_kwargs.setdefault("trust_remote_code", self.args.trust_remote_code)
                model_init_kwargs.setdefault("dtype", self.args.dtype)
                self.ref_model = create_model_from_path(
                    model, device_map=None, attn_implementation=TREE_ATTENTION, **model_init_kwargs
                )
                add_fused_lm_head(self.ref_model, temperature=self.temperature, outputs=("log_probs", "entropy"))
                disable_dropout_in_model(self.ref_model)
                self.ref_model.requires_grad_(False)
                self.ref_model.eval()
            else:
                # The copy scores tokens with its own weights through the fused LM head, but only through it: without
                # `fused_lm_head=True` it would run the forward of the policy, which the head closes over
                self.ref_model = create_reference_model(self.model)
            if self.is_fsdp_enabled:
                self.ref_model = prepare_fsdp(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        # Slow average of the trained weights by parameter name, in fp32
        self._slow_weights: dict[str, torch.Tensor] = {}
        self._resume_from_checkpoint = None
        self.add_callback(_AnchorCallback(self))

    def _anchor_params(self) -> dict[str, tuple[torch.nn.Parameter, torch.nn.Parameter]]:
        """The `(policy, anchor)` parameters of each trained weight, by name in the policy."""
        policy = self.accelerator.unwrap_model(self.model)
        trained = {name: param for name, param in policy.named_parameters() if param.requires_grad}
        if self.ref_model is not None:
            anchor = self.accelerator.unwrap_model(self.ref_model)
            # FSDP2 leaves the last modules gathered after a forward without backward: writing to them would be lost
            for module in anchor.modules():
                if isinstance(module, FSDPModule):
                    module.reshard()
            return {name: (param, anchor.get_parameter(name)) for name, param in trained.items()}
        params = {}
        for name, param in trained.items():
            # The adapter name is a component of the parameter name, in the middle (`lora_B.default.weight`) or last
            # (`lora_embedding_B.default`)
            parts = name.split(".")
            if self._adapter_name in parts:
                anchor_name = ".".join("anchor" if part == self._adapter_name else part for part in parts)
                params[name] = (param, policy.get_parameter(anchor_name))
        return params

    @torch.no_grad()
    def _init_anchor(self):
        """Start the slow average from the policy, or from the checkpoint training resumes from."""
        params = self._anchor_params()
        self._slow_weights = {name: param.detach().float().clone() for name, (param, _) in params.items()}
        if self._resume_from_checkpoint is not None:
            dcp.load(
                self._slow_weights, checkpoint_id=os.path.join(self._resume_from_checkpoint, "anchor_slow_weights")
            )
        self._write_anchor(params)

    @torch.no_grad()
    def _update_anchor(self):
        params = self._anchor_params()
        for name, (param, _) in params.items():
            slow = self._slow_weights[name]
            slow.add_(param.float() - slow, alpha=1 - self.args.anchor_decay)
        self._write_anchor(params)

    def _write_anchor(self, params: dict[str, tuple[torch.nn.Parameter, torch.nn.Parameter]]):
        # Written as `slow + lookahead * (policy - slow)`, the anchor is exactly the policy as long as `slow` is
        for name, (param, anchor_param) in params.items():
            slow = self._slow_weights[name]
            anchor_param.copy_(slow + self.args.anchor_lookahead * (param.float() - slow))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        mask_bool = inputs["attention_mask"].bool()
        selected = inputs["token_index"] >= 0
        input_ids = inputs["input_ids"][mask_bool].unsqueeze(0)
        position_ids = inputs["position_ids"][mask_bool].unsqueeze(0)
        shift_labels = inputs["shift_labels"][mask_bool].unsqueeze(0)
        token_index = inputs["token_index"][selected]
        old_log_probs = inputs["old_log_probs"][selected]
        advantages = inputs["advantages"][selected]
        counts = inputs["sampling_mask_counts"][mask_bool]
        width = int(counts.max())
        sampling_mask = None
        if width:
            candidates = inputs["sampling_mask"][inputs["sampling_mask"] >= 0]
            row = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
            col = torch.arange(len(candidates), device=counts.device) - torch.repeat_interleave(
                counts.cumsum(0) - counts, counts
            )
            sampling_mask = candidates.new_full((len(counts), width), -1)
            sampling_mask[row, col] = candidates
            sampling_mask = sampling_mask.unsqueeze(0)
        sampler_ids = inputs["sampler_ids"][mask_bool].unsqueeze(0)

        forward_start = time.time()
        model_kwargs = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "shift_labels": shift_labels,
            "support_ids": sampling_mask,
            "score_ids": sampler_ids,
            "fused_lm_head": True,
            # A cache would prepend its states to the tree's convolutions
            "use_cache": False,
            **unpad_tree(inputs),
        }
        # The anchor only moves after an optimizer step, so every micro-batch of a step is scored by the same one.
        # Autocast is explicit because `prepare_fsdp` doesn't wrap the forward in it, unlike the policy's.
        with torch.no_grad(), self.accelerator.autocast():
            if self.ref_model is None:
                with use_adapter(self.accelerator.unwrap_model(model), "anchor"):
                    anchor_outputs = model(**model_kwargs)
            else:
                anchor_outputs = self.ref_model(**model_kwargs)
        # MoE models: request router logits so the forward returns the load-balancing loss
        router_kwargs = {"output_router_logits": True} if self.aux_loss_enabled else {}
        outputs = model(**model_kwargs, **router_kwargs)
        log_probs = outputs.log_probs.flatten()[token_index]
        entropy = outputs.entropy.flatten()[token_index]
        self._last_forward_time_s = time.time() - forward_start

        # NPO objective: -A * h + Var(d) / 2, with d the log-ratio of the policy to the anchor, h its value at the
        # sampled token minus its mean, and the mean and variance taken under the sampler. They are computed over the
        # sampler's top tokens plus one bucket holding the rest of the vocabulary.
        q = inputs["sampler_log_probs"][mask_bool][token_index].exp()
        q_tail = (1 - q.sum(-1)).clamp(min=0.0)
        in_head = q > 0
        score_log_probs = outputs.score_log_probs[0][token_index]
        anchor_score_log_probs = anchor_outputs.score_log_probs[0][token_index]
        # Below the resolution of 1 - sum, the tail mass is rounding noise
        eps = torch.finfo(torch.float32).eps
        tail = (1 - (score_log_probs.exp() * in_head).sum(-1)).clamp(min=eps)
        anchor_tail = (1 - (anchor_score_log_probs.exp() * in_head).sum(-1)).clamp(min=eps)

        log_ratio = log_probs - anchor_outputs.log_probs.flatten()[token_index]
        head_log_ratio = (score_log_probs - anchor_score_log_probs) * in_head
        tail_log_ratio = tail.log() - anchor_tail.log()
        mean = (q * head_log_ratio).sum(-1) + q_tail * tail_log_ratio
        centered_log_ratio = log_ratio - mean
        variance = (q * (head_log_ratio - mean.unsqueeze(-1)) ** 2).sum(-1) + q_tail * (tail_log_ratio - mean) ** 2
        per_token_loss = -advantages * centered_log_ratio + variance / 2

        # `num_items_in_batch` counts the trained tokens of the whole accumulation window across processes (a direct
        # call on one micro-batch is its own window), and DDP/FSDP averages gradients across processes, so every token
        # of the step weighs 1/num_items_in_batch
        if num_items_in_batch is None:
            num_items_in_batch = inputs["global_n_tokens"][0]
        normalizer = num_items_in_batch.clamp(min=1.0) / self.accelerator.num_processes
        loss = per_token_loss.sum() / normalizer

        # The policy loss above is scaled for gradient accumulation (HF auto-scaling is off here), so scale aux too
        if self.aux_loss_enabled:
            aux_loss = outputs.aux_loss
            loss = loss + self.router_aux_loss_coef * aux_loss / self.current_gradient_accumulation_steps

        with torch.no_grad():
            logp_diff = (log_probs - old_log_probs).abs()
            # Batch all-reduce: [logp_diff_sum, entropy_sum, sampler_mass_sum, centered_log_ratio_sum, variance_sum,
            # count]
            stats = torch.stack(
                [
                    logp_diff.sum(),
                    entropy.sum(),
                    q.sum(),
                    centered_log_ratio.abs().sum(),
                    variance.sum(),
                    torch.full_like(variance.sum(), float(log_probs.numel())),
                ]
            )
            stats = self.accelerator.reduce(stats, reduction="sum")
            means = (stats[:-1] / stats[-1]).tolist()
            for key, value in zip(
                [
                    "sampling/sampling_logp_difference/mean",
                    "entropy",
                    "sampling/sampler_mass",
                    "anchor/centered_log_ratio_abs",
                    "anchor/log_ratio_variance",
                ],
                means,
                strict=True,
            ):
                self._metrics["train"][key].append(value)
            logp_diff_max = self.accelerator.gather(logp_diff.max())
            self._metrics["train"]["sampling/sampling_logp_difference/max"].append(nanmax(logp_diff_max).item())

            if self.aux_loss_enabled:
                gathered_aux = self.accelerator.reduce(aux_loss.detach().to(torch.float32), reduction="sum")
                self._metrics["train"]["aux_loss"].append((gathered_aux / self.accelerator.num_processes).item())

        # Per-step accounting, accumulated across the micro-batches of one optimizer step and flushed in
        # `training_step`. The counts are batch-wide (the collator broadcasts one value per rank), so they are read off
        # rank-local inputs without a collective. Sample rewards and packing metrics are NOT gathered here — rank 0
        # already logged them in the collator.
        n_forward_tokens = float(inputs["global_n_forward_tokens"][0])
        mean_seq_len = float(inputs["mean_seq_len"][0])
        self._step_forward_tokens += n_forward_tokens
        self._step_trained_tokens += float(inputs["global_n_tokens"][0])
        self._step_seq_len_weighted += mean_seq_len * n_forward_tokens
        self._step_samples += n_forward_tokens / mean_seq_len
        self._step_forward_s += self._last_forward_time_s
        return loss

    def _save_checkpoint(self, model, trial):
        # The anchor itself is a function of the policy and the slow average. Every process writes its own shards.
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"
        checkpoint_dir = os.path.join(self._get_output_dir(trial=trial), checkpoint_folder)
        dcp.save(self._slow_weights, checkpoint_id=os.path.join(checkpoint_dir, "anchor_slow_weights"))
        super()._save_checkpoint(model, trial)

    def _inner_training_loop(self, *args, **kwargs):
        # `on_train_begin` runs once the policy's weights are loaded, but isn't told which checkpoint they come from
        self._resume_from_checkpoint = kwargs.get("resume_from_checkpoint")
        return super()._inner_training_loop(*args, **kwargs)
